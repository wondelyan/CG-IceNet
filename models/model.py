"""model.py """
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Encoder import CMGLoRABlock
from models.Pixel_Decoder import PixelDecoder
from models.Mask_Decoder import MaskTransformerDecoder

class ModalityStem(nn.Module):
    def __init__(self, in_ch, out_ch=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, out_ch, 1),
        )
    def forward(self, x): return self.net(x)

class MultiScaleConverter(nn.Module):
    def __init__(self, in_dim=768, out_dim=256):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, out_dim, 1) for _ in range(4)])
        self.up_4x = nn.Sequential(
            nn.ConvTranspose2d(out_dim, out_dim, 2, stride=2),
            nn.GroupNorm(32, out_dim), nn.GELU(),
            nn.ConvTranspose2d(out_dim, out_dim, 2, stride=2),
        )
        self.up_2x   = nn.ConvTranspose2d(out_dim, out_dim, 2, stride=2)
        self.down_2x = nn.Conv2d(out_dim, out_dim, 3, stride=2, padding=1)

    def forward(self, feats):
        f1, f2, f3, f4 = feats
        F1 = self.up_4x  (self.proj[0](f1))   # 128×128
        F2 = self.up_2x  (self.proj[1](f2))   #  64×64
        F3 =              self.proj[2](f3)    #  32×32
        F4 = self.down_2x(self.proj[3](f4))   #  16×16
        return [F1, F2, F3, F4]

class SeaIceModel(nn.Module):
    def __init__(self,
                 sar_channels=3, era5_channels=3,
                 img_size=512, patch_size=16,
                 embed_dim=768, depth=12, num_heads=12, cg_LoRA_r=8,
                 decoder_dim=256, num_queries=2, num_decoder_layers=6,
                 intermediate_layers=(3, 6, 9, 12)):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size  = img_size // patch_size            # 32
        self.num_patches = self.grid_size ** 2              # 1024
        self.embed_dim = embed_dim
        self.depth = depth
        self.intermediate_layers = intermediate_layers

        # Stems & PatchEmbed (PatchEmbed 共享)
        self.sar_stem  = ModalityStem(sar_channels,  3)
        self.era5_stem = ModalityStem(era5_channels, 3)
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

        # Embeddings
        self.pos_embed     = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.modality_sar  = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.modality_era5 = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.scale_era5    = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # blocks
        self.blocks = nn.ModuleList([
            CMGLoRABlock(embed_dim, num_heads, 4.0, cg_LoRA_r) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

        # Decoder
        self.ms_converter  = MultiScaleConverter(embed_dim, decoder_dim)
        self.pixel_decoder = PixelDecoder(decoder_dim)
        self.amsr_prompt = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),   nn.GroupNorm(8, 64),   nn.GELU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.GELU(),
            nn.Conv2d(128, decoder_dim, 1))
        self.mask_decoder = MaskTransformerDecoder(
            num_queries=num_queries, dim=decoder_dim,
            num_heads=8, num_layers=num_decoder_layers)

        self._init_weights()

    @torch.no_grad()
    def load_pretrained(self, path, verbose=True):
        raw = torch.load(path, map_location='cpu')
        if 'model' in raw:
            raw = raw['model']
        elif 'state_dict' in raw:
            raw = raw['state_dict']

        new_sd = {}

        for k, v in raw.items():
            if k.startswith('model.'):
                k = k[len('model.'):]
            if k == 'patch_embed.proj.weight':
                new_sd['patch_embed.weight'] = v
            elif k == 'patch_embed.proj.bias':
                new_sd['patch_embed.bias'] = v
            elif k == 'pos_embed':
                if v.shape[1] != self.num_patches:
                    v = v[:, 1:, :] 
                src_len = v.shape[1]
                src_hw  = int(round(src_len ** 0.5))
                if src_hw * src_hw != src_len:
                    raise ValueError("please check the checkpoint")

                if src_hw != self.grid_size:
                    if verbose:
                        print(f"  [pos_embed] interpolate {src_hw}×{src_hw} → "
                              f"{self.grid_size}×{self.grid_size}")
                    v = (v.reshape(1, src_hw, src_hw, self.embed_dim)
                          .permute(0, 3, 1, 2))                    # (1,C,H,W)
                    v = F.interpolate(v,
                                      size=(self.grid_size, self.grid_size),
                                      mode='bicubic', align_corners=False)
                    v = v.permute(0, 2, 3, 1).reshape(
                            1, self.grid_size * self.grid_size, self.embed_dim)

                new_sd['pos_embed'] = v

            # ── blocks ────────────────────────────────────────────
            elif k.startswith('blocks.'):
                parts = k.split('.')          
                idx   = parts[1]             
                tail  = '.'.join(parts[2:])   
                if tail.startswith('norm1.') or tail.startswith('norm2.'):
                    new_sd[f'blocks.{idx}.{tail}'] = v
                elif tail == 'attn.qkv.weight':
                    q, k_, v_ = v.chunk(3, dim=0)
                    new_sd[f'blocks.{idx}.attn.q_proj.weight'] = q
                    new_sd[f'blocks.{idx}.attn.k_proj.weight'] = k_
                    new_sd[f'blocks.{idx}.attn.v_proj.weight'] = v_
                elif tail == 'attn.qkv.bias':
                    q, k_, v_ = v.chunk(3, dim=0)
                    new_sd[f'blocks.{idx}.attn.q_proj.bias'] = q
                    new_sd[f'blocks.{idx}.attn.k_proj.bias'] = k_
                    new_sd[f'blocks.{idx}.attn.v_proj.bias'] = v_
                elif tail == 'attn.proj.weight':
                    new_sd[f'blocks.{idx}.attn.out_proj.weight'] = v
                elif tail == 'attn.proj.bias':
                    new_sd[f'blocks.{idx}.attn.out_proj.bias'] = v
                elif tail == 'mlp.fc1.weight':
                    new_sd[f'blocks.{idx}.mlp.0.weight'] = v
                elif tail == 'mlp.fc1.bias':
                    new_sd[f'blocks.{idx}.mlp.0.bias'] = v
                elif tail == 'mlp.fc2.weight':
                    new_sd[f'blocks.{idx}.mlp.2.weight'] = v
                elif tail == 'mlp.fc2.bias':
                    new_sd[f'blocks.{idx}.mlp.2.bias'] = v
            elif k in ('norm.weight', 'norm.bias'):
                new_sd[k] = v


        msg = self.load_state_dict(new_sd, strict=False)

        if verbose:
            loaded   = len(new_sd)
            missing  = msg.missing_keys
            unexpect = msg.unexpected_keys
            def _cnt(keys, *subs):
                return sum(any(s in k for s in subs) for k in keys)

            print(f"\n{'='*55}")
            print(f"[load_pretrained] MAE ViT-B  →  {path}")
            print(f" successfully load : {loaded}")
            print(f"  missing keys : {len(missing)}")
            print(f"    ├─ CrossGateLoRA  : "
                  f"{_cnt(missing, 'cg_lora_q', 'cg_lora_v', 'A_sar', 'A_era5', '.B.', 'cq', 'ck', 'cv')}")
            print(f"    ├─ stems         : {_cnt(missing, 'sar_stem', 'era5_stem')}")
            print(f"    ├─ modality_emb  : {_cnt(missing, 'modality_', 'scale_era5')}")
            print(f"    └─ decoder       : "
                  f"{_cnt(missing, 'ms_converter','pixel_decoder','mask_decoder','amsr_prompt')}")
            if unexpect:
                print(f"  unexpected keys  : {len(unexpect)}")
            print(f"{'='*55}\n")

        return msg

    def freeze_backbone(self, mode='backbone', verbose=True):
        for p in self.parameters():
            p.requires_grad = True
        if mode == 'none':
            self._print_freeze_stats(mode, verbose)
            return
        for p in self.patch_embed.parameters():
            p.requires_grad = False
        self.pos_embed.requires_grad = False

        for blk in self.blocks:
            for name, p in blk.named_parameters():
                if 'cg_lora_q' in name or 'cg_lora_v' in name:
                    p.requires_grad = True
                    continue
                if mode == 'backbone':
                    if any(s in name for s in
                           ['q_proj', 'k_proj', 'v_proj', 'out_proj', 'mlp.']):
                        p.requires_grad = False
                elif mode == 'attn_only':
                    if any(s in name for s in
                           ['q_proj', 'k_proj', 'v_proj', 'out_proj']):
                        p.requires_grad = False
                elif mode == 'all':
                    p.requires_grad = False  
        if mode == 'all':
            for p in self.norm.parameters():
                p.requires_grad = False
        
        if verbose:
            total     = sum(p.numel() for p in self.parameters())
            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            print(f"[freeze_backbone] mode={mode},  "
                  f"trainable param: {trainable/1e6:.2f}M / {total/1e6:.2f}M")

    def _init_weights(self):
        for p in [self.pos_embed, self.modality_sar, self.modality_era5, self.scale_era5]:
            nn.init.trunc_normal_(p, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, sar, era5, amsr2):
        B = sar.shape[0]

        # Stems & PatchEmbed
        sar_rgb  = self.sar_stem (sar)
        era5_rgb = self.era5_stem(era5)
        sar_tok  = self.patch_embed(sar_rgb ).flatten(2).transpose(1, 2)
        era5_tok = self.patch_embed(era5_rgb).flatten(2).transpose(1, 2)

        sar_tok  = sar_tok  + self.pos_embed + self.modality_sar
        era5_tok = era5_tok + self.pos_embed + self.modality_era5 + self.scale_era5
        x = torch.cat([sar_tok, era5_tok], dim=1)                  # (B, 2048, 768)

        # AMSR2 SIC -> token gate
        amsr_tok = F.interpolate(amsr2, size=(self.grid_size, self.grid_size),
                                 mode='bilinear', align_corners=False)
        amsr_gate = (1.0 - amsr_tok).flatten(2).transpose(1, 2)    # (B, 1024, 1)

        # ViT-CrossGateLoRA
        feats = []
        for i, blk in enumerate(self.blocks):
            x = blk(x, amsr_gate, self.num_patches)
            if (i + 1) in self.intermediate_layers:
                f = x[:, :self.num_patches, :].transpose(1, 2).reshape(
                    B, self.embed_dim, self.grid_size, self.grid_size)
                feats.append(f)

        # Multi-scale & Pixel decoder
        ms_feats = self.ms_converter(feats)
        P1, P2, P3, P4 = self.pixel_decoder(ms_feats)

        # AMSR2 SIC -> mask_features
        amsr_feat = self.amsr_prompt(
            F.interpolate(amsr2, size=P1.shape[-2:], mode='bilinear', align_corners=False))
        mask_features = P1 + amsr_feat

        # Mask transformer decoder
        masks_list = self.mask_decoder([P2, P3, P4], mask_features)

        outputs = []
        for masks in masks_list:
            ice = masks[:, 0:1, :, :]                              # (B,1,128,128)
            ice = F.interpolate(ice, size=(self.img_size, self.img_size),
                                mode='bilinear', align_corners=False)
            outputs.append(ice)
        return outputs                                             # list of (B,1,512,512)
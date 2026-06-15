"""Mask_Decoder.py """
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedCrossAttention(nn.Module):
    def __init__(self, dim=256, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, query, kv, attn_mask=None):
        B, Nq, C = query.shape
        Nkv = kv.shape[1]
        q = self.q(query).view(B, Nq,  self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(kv   ).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(kv   ).view(B, Nkv, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Nq, C)
        return self.out(out)

class MaskTransformerDecoder(nn.Module):
    def __init__(self, num_queries=2, dim=256, num_heads=8, num_layers=6, mlp_ratio=4.0):
        super().__init__()
        self.num_queries = num_queries
        self.num_layers  = num_layers
        self.num_heads   = num_heads

        self.query_embed = nn.Embedding(num_queries, dim)
        self.query_pos   = nn.Embedding(num_queries, dim)
        self.level_embed = nn.Embedding(3, dim)

        self.cross_attn = nn.ModuleList([MaskedCrossAttention(dim, num_heads) for _ in range(num_layers)])
        self.self_attn  = nn.ModuleList([nn.MultiheadAttention(dim, num_heads, batch_first=True) for _ in range(num_layers)])
        self.ffn = nn.ModuleList([nn.Sequential(
            nn.Linear(dim, int(dim*mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim*mlp_ratio), dim)) for _ in range(num_layers)])
        self.norm1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norm2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.norm3 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.mask_mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(),
            nn.Linear(dim, dim), nn.GELU(),
            nn.Linear(dim, dim))

    def predict_mask(self, query, mask_features):
        q = self.mask_mlp(query)                                   # (B, N_q, C)
        return torch.einsum('bnc,bchw->bnhw', q, mask_features)

    def build_attn_mask(self, mask_pred, target_size):
        m = F.interpolate(mask_pred, size=target_size, mode='bilinear', align_corners=False)
        m = (m.sigmoid().flatten(2) < 0.5).bool()                  # (B, N_q, HW)
        m[(m.sum(-1) == m.shape[-1])] = False
        m = m.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        return torch.zeros_like(m, dtype=torch.float).masked_fill(m, float('-inf'))

    def forward(self, multi_scale_feats, mask_features):
        B = mask_features.shape[0]
        scale_kv, scale_sizes = [], []
        for i, feat in enumerate(multi_scale_feats):
            H, W = feat.shape[-2:]
            scale_sizes.append((H, W))
            f = feat.flatten(2).transpose(1, 2) + self.level_embed.weight[i]
            scale_kv.append(f)

        query     = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        query_pos = self.query_pos.weight.unsqueeze(0).expand(B, -1, -1)

        outputs = []
        mask_pred = self.predict_mask(query, mask_features)     

        for l in range(self.num_layers):
            level = l % 3
            kv, kv_size = scale_kv[level], scale_sizes[level]
            attn_mask = self.build_attn_mask(mask_pred, kv_size)

            # cross-attn
            query = self.norm1[l](query + self.cross_attn[l](query + query_pos, kv, attn_mask))
            # self-attn
            sa_out, _ = self.self_attn[l](query, query, query)
            query = self.norm2[l](query + sa_out)
            # ffn
            query = self.norm3[l](query + self.ffn[l](query))

            mask_pred = self.predict_mask(query, mask_features)
            outputs.append(mask_pred)

        return outputs  # list of (B, N_q, H, W)
"""Encoder.py """
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.CrossGateLoRA import CrossGateLoRA

class CrossGateLoRA_Attention(nn.Module):
    def __init__(self, dim=768, num_heads=12, r=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj   = nn.Linear(dim, dim)
        self.k_proj   = nn.Linear(dim, dim)
        self.v_proj   = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.cg_lora_q = CrossGateLoRA(dim, r)
        self.cg_lora_v = CrossGateLoRA(dim, r)

    def forward(self, x, amsr_gate, n_sar):
        B, N, C = x.shape
        delta_q = self.cg_lora_q(x, amsr_gate, n_sar)
        delta_v = self.cg_lora_v(x, amsr_gate, n_sar)

        q = self.q_proj(x) + delta_q
        k = self.k_proj(x)
        v = self.v_proj(x) + delta_v

        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)

class CMGLoRABlock(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_ratio=4.0, r=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = CrossGateLoRA_Attention(dim, num_heads, r)
        self.norm2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x, amsr_gate, n_sar):
        x = x + self.attn(self.norm1(x), amsr_gate, n_sar)
        x = x + self.mlp(self.norm2(x))
        return x
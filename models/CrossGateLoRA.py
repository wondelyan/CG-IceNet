"""CrossGateLoRA"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossGateLoRA(nn.Module):
    def __init__(self, dim=768, r=8):
        super().__init__()
        self.r = r
        self.A_sar  = nn.Linear(dim, r, bias=False)
        self.A_era5 = nn.Linear(dim, r, bias=False)
        self.B      = nn.Linear(r, dim, bias=False)
        # cross-attn projections (low-rank, single head)
        self.cq = nn.Linear(r, r, bias=False)
        self.ck = nn.Linear(r, r, bias=False)
        self.cv = nn.Linear(r, r, bias=False)
        self.scale = r ** -0.5

        nn.init.kaiming_uniform_(self.A_sar.weight,  a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.A_era5.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)           
        nn.init.eye_(self.cq.weight)
        nn.init.eye_(self.ck.weight)
        nn.init.eye_(self.cv.weight)

    def forward(self, x, amsr_gate, n_sar):
        x_sar, x_era5 = x[:, :n_sar, :], x[:, n_sar:, :]
        z_sar  = self.A_sar(x_sar)        # (B, n_sar, r)
        z_era5 = self.A_era5(x_era5)      # (B, n_sar, r)

        q = self.cq(z_sar)
        k = self.ck(z_era5)
        v = self.cv(z_era5)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        cross = attn @ v                  # (B, n_sar, r)

        z_sar_enh = z_sar + amsr_gate * cross   # AMSR2 gating

        delta_sar  = self.B(z_sar_enh)
        delta_era5 = self.B(z_era5)
        return torch.cat([delta_sar, delta_era5], dim=1)
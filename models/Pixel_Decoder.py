"""Pixel_Decoder.py """
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PixelDecoder(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.smooth = nn.ModuleList([nn.Conv2d(dim, dim, 3, padding=1) for _ in range(4)])

    def forward(self, feats):
        F1, F2, F3, F4 = feats
        P4 = self.smooth[3](F4)
        P3 = self.smooth[2](F3 + F.interpolate(P4, size=F3.shape[-2:], mode='bilinear', align_corners=False))
        P2 = self.smooth[1](F2 + F.interpolate(P3, size=F2.shape[-2:], mode='bilinear', align_corners=False))
        P1 = self.smooth[0](F1 + F.interpolate(P2, size=F1.shape[-2:], mode='bilinear', align_corners=False))
        return P1, P2, P3, P4
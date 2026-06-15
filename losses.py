"""loss.py """
import torch
import torch.nn as nn
import torch.nn.functional as F

def _masked_mean(x, mask, eps=1e-6):
    return (x * mask).sum() / (mask.sum() + eps)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.5):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha
    def forward(self, logits, targets, valid_mask):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p   = torch.sigmoid(logits)
        pt  = p * targets + (1 - p) * (1 - targets)
        w   = self.alpha * (1 - pt).pow(self.gamma)
        return _masked_mean(w * bce, valid_mask)

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    def forward(self, logits, targets, valid_mask):
        p = torch.sigmoid(logits) * valid_mask
        t = targets * valid_mask
        p = p.flatten(1); t = t.flatten(1)
        inter = (p * t).sum(1)
        union = p.sum(1) + t.sum(1)
        return 1 - ((2 * inter + self.smooth) / (union + self.smooth)).mean()



class BoundaryLoss(nn.Module):
    def __init__(self, boundary_weight=5.0, band_width=9):
        super().__init__()
        self.bw = boundary_weight
        assert band_width % 2 == 1, "band_width must be odd number."
        self.bwidth = band_width

        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                          dtype=torch.float).view(1, 1, 3, 3)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                          dtype=torch.float).view(1, 1, 3, 3)
        self.register_buffer('sx', sx)
        self.register_buffer('sy', sy)

    def forward(self, logits, targets, valid_mask):
        pad = self.bwidth // 2
        vmask_erode = -F.max_pool2d(-valid_mask, kernel_size=self.bwidth, 
                                    stride=1, padding=pad)
        
        t = targets * vmask_erode  
        
        gx = F.conv2d(t, self.sx, padding=1)
        gy = F.conv2d(t, self.sy, padding=1)
        edge = (gx.abs() + gy.abs()).clamp_max(1.0)
        band = F.max_pool2d(edge, self.bwidth, stride=1, padding=pad)
        band = F.avg_pool2d(band, self.bwidth, stride=1, padding=pad)
        band = band / (band.amax(dim=(-1, -2), keepdim=True) + 1e-6)

        w = 1.0 + self.bw * band
        
        m_erode = -F.max_pool2d(-valid_mask, kernel_size=3, stride=1, padding=1)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        return _masked_mean(w * bce, m_erode)

class PhysicalConsistencyLoss(nn.Module):
    def __init__(self, pool=16):
        super().__init__()
        self.pool = pool
    def forward(self, logits, amsr2, valid_mask):
        p = torch.sigmoid(logits)
        # mask-weighted avg pool
        p_sum = F.avg_pool2d(p     * valid_mask, self.pool) * (self.pool ** 2)
        a_sum = F.avg_pool2d(amsr2 * valid_mask, self.pool) * (self.pool ** 2)
        m_sum = F.avg_pool2d(valid_mask,         self.pool) * (self.pool ** 2)
        win_mask = (m_sum > 0).float()
        p_mean = p_sum / (m_sum + 1e-6)
        a_mean = a_sum / (m_sum + 1e-6)
        diff   = (p_mean - a_mean) ** 2
        return (diff * win_mask).sum() / (win_mask.sum() + 1e-6)

class SeaIceLoss(nn.Module):
    def __init__(self, w_focal=0.4, w_dice=0.4, w_boundary=0.2, w_cons=0.05,
                 ds_weights=None):
        super().__init__()
        self.focal    = FocalLoss()
        self.dice     = DiceLoss()
        self.boundary = BoundaryLoss()
        self.cons     = PhysicalConsistencyLoss()
        self.w_f, self.w_d, self.w_b, self.w_c = w_focal, w_dice, w_boundary, w_cons
        self.ds_weights = ds_weights

    def _seg_loss(self, logits, targets, valid_mask):
        lf = self.focal   (logits, targets, valid_mask)
        ld = self.dice    (logits, targets, valid_mask)
        lb = self.boundary(logits, targets, valid_mask)
        return (self.w_f * lf + self.w_d * ld + self.w_b * lb,
                {'focal': lf.item(), 'dice': ld.item(), 'boundary': lb.item()})

    def forward(self, outputs, targets, amsr2, valid_mask):
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        L = len(outputs)
        ds_w = self.ds_weights or ([0.1 * (i + 1) / L for i in range(L - 1)] + [1.0])
        total = 0.0
        agg = {'focal': 0.0, 'dice': 0.0, 'boundary': 0.0}
        for w, logits in zip(ds_w, outputs):
            l, d = self._seg_loss(logits, targets, valid_mask)
            total = total + w * l
            for k in agg: agg[k] += w * d[k]

        lc = self.cons(outputs[-1], amsr2, valid_mask)
        total = total + self.w_c * lc
        agg['consistency'] = lc.item()
        return total, agg

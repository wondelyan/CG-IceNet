"""utils.py"""
import os
import torch

class AverageMeter:
    def __init__(self): self.reset()
    def reset(self):    self.val = self.sum = self.count = self.avg = 0.0
    def update(self, val, n=1):
        self.val = val; self.sum += val * n; self.count += n
        self.avg = self.sum / max(self.count, 1)

class MetricTracker:
    def __init__(self, threshold=0.5):
        self.threshold = threshold; self.reset()
    def reset(self):
        self.tp = self.tn = self.fp = self.fn = 0
    @torch.no_grad()
    def update(self, logits, targets, valid_mask):
        pred = (torch.sigmoid(logits) > self.threshold).float()
        m = valid_mask.bool()
        pred = pred[m]; t = targets[m]
        self.tp += int(((pred == 1) & (t == 1)).sum().item())
        self.tn += int(((pred == 0) & (t == 0)).sum().item())
        self.fp += int(((pred == 1) & (t == 0)).sum().item())
        self.fn += int(((pred == 0) & (t == 1)).sum().item())

    def compute(self):
        eps = 1e-6
        
        iou_ice   = self.tp / (self.tp + self.fp + self.fn + eps)
        iou_water = self.tn / (self.tn + self.fp + self.fn + eps)
        miou = 0.5 * (iou_ice + iou_water)
        
        precision_ice = self.tp / (self.tp + self.fp + eps)
        recall_ice    = self.tp / (self.tp + self.fn + eps)
        f1_ice        = 2 * precision_ice * recall_ice / (precision_ice + recall_ice + eps)
        
        precision_water = self.tn / (self.tn + self.fn + eps)
        recall_water    = self.tn / (self.tn + self.fp + eps)
        f1_water        = 2 * precision_water * recall_water / (precision_water + recall_water + eps)
        
        m_precision = 0.5 * (precision_ice + precision_water)
        m_recall    = 0.5 * (recall_ice    + recall_water)
        m_f1        = 0.5 * (f1_ice        + f1_water)
        
        oa = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)
        
        return {
            'mIoU':      miou,
            'IoU_ice':   iou_ice,
            'IoU_water': iou_water,
            'mPrecision': m_precision,
            'mRecall':    m_recall,
            'mF1':        m_f1,
            'OA': oa,
        }

def save_checkpoint(state, save_dir, filename='best.pth'):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(state, os.path.join(save_dir, filename))

def load_checkpoint(path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    start_epoch = ckpt.get('epoch', 0)
    best_miou   = ckpt.get('best_miou', 0.0)
    if optimizer is not None and 'optimizer' in ckpt: optimizer.load_state_dict(ckpt['optimizer'])
    if scheduler is not None and 'scheduler' in ckpt: scheduler.load_state_dict(ckpt['scheduler'])
    return start_epoch, best_miou
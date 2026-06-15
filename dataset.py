"""dataset.py"""
import os
import json
import numpy as np
import torch
import rasterio
from torch.utils.data import Dataset, DataLoader

def read_tif(path):
    with rasterio.open(path) as src:
        return src.read().astype(np.float32)

class SeaIceDataset(Dataset):
    IGNORE_INDEX = 255

    def __init__(self, data_root, split='train', stats=None,
                 patch_size=512, augment=True):
        super().__init__()
        self.root  = data_root
        self.split = split
        self.aug   = augment and (split == 'train')
        self.patch_size = patch_size
        self.stats = stats

        split_file = os.path.join(data_root, f'{split}.txt')
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"{split_file} does not exist, please check data folder.")
        with open(split_file) as f:
            self.ids = [l.strip() for l in f if l.strip()]
        if not self.ids:
            raise RuntimeError(f"{split_file} is empty")

    def __len__(self): return len(self.ids)

    # Data augmentation
    def _augment(self, *tensors):
        if torch.rand(1).item() < 0.5:
            tensors = tuple(torch.flip(t, dims=[-1]) for t in tensors)
        if torch.rand(1).item() < 0.5:
            tensors = tuple(torch.flip(t, dims=[-2]) for t in tensors)
        k = int(torch.randint(0, 4, (1,)).item())
        if k > 0:
            tensors = tuple(torch.rot90(t, k=k, dims=[-2, -1]) for t in tensors)
        return tensors

    def _crop(self, tensors, random_crop):
        _, H, W = tensors[0].shape
        ps = self.patch_size
        if H == ps and W == ps: return tensors
        if random_crop:
            top  = int(torch.randint(0, H - ps + 1, (1,)).item())
            left = int(torch.randint(0, W - ps + 1, (1,)).item())
        else:
            top, left = (H - ps) // 2, (W - ps) // 2
        return tuple(t[:, top:top+ps, left:left+ps] for t in tensors)

    def _normalize(self, x, key):
        if self.stats is None or key not in self.stats:
            mean = x.mean(dim=(-1, -2), keepdim=True)
            std  = x.std (dim=(-1, -2), keepdim=True) + 1e-6
            return (x - mean) / std
        s = self.stats[key]
        m = torch.tensor(s['mean'], dtype=x.dtype).view(-1, 1, 1)
        d = torch.tensor(s['std' ], dtype=x.dtype).view(-1, 1, 1) + 1e-6
        return (x - m) / d

    def __getitem__(self, idx):
        fid = self.ids[idx]
        sar   = torch.from_numpy(read_tif(os.path.join(self.root, 'SAR'  , f'{fid}.tif')))
        era5  = torch.from_numpy(read_tif(os.path.join(self.root, 'ERA5' , f'{fid}.tif')))
        amsr2 = torch.from_numpy(read_tif(os.path.join(self.root, 'AMSR2', f'{fid}.tif')))
        label = torch.from_numpy(read_tif(os.path.join(self.root, 'Label', f'{fid}.tif')))

        nan_any = (torch.isnan(sar  ).any(dim=0, keepdim=True) |
                   torch.isnan(era5 ).any(dim=0, keepdim=True) |
                   torch.isnan(amsr2).any(dim=0, keepdim=True))
        invalid_lbl = (label == self.IGNORE_INDEX)
        valid_mask  = (~nan_any & ~invalid_lbl).float()              # (1,H,W)

        sar   = torch.nan_to_num(sar,   0.0)
        era5  = torch.nan_to_num(era5,  0.0)
        amsr2 = torch.nan_to_num(amsr2, 0.0).clamp(0, 1)
        label = torch.where(invalid_lbl, torch.zeros_like(label), label)
        label = (label > 0.5).float()

        sar, era5, amsr2, label, valid_mask = self._crop(
            (sar, era5, amsr2, label, valid_mask), random_crop=self.aug)

        if self.aug:
            sar, era5, amsr2, label, valid_mask = self._augment(
                sar, era5, amsr2, label, valid_mask)

        sar  = self._normalize(sar,  'sar' )
        era5 = self._normalize(era5, 'era5')

        return {
            'sar': sar, 'era5': era5, 'amsr2': amsr2,
            'label': label, 'valid_mask': valid_mask, 'file_id': fid,
        }

def build_dataloaders(data_root, stats_file=None, patch_size=512,
                      batch_size=4, num_workers=4):
    stats = None
    if stats_file is not None and os.path.exists(stats_file):
        with open(stats_file) as f: stats = json.load(f)
        print(f"[Dataset]: {stats_file}")
    else:
        print("[Dataset] does not provide stats.json, use per-sample z-score")

    def _worker(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed)
        import random; random.seed(seed)

    train_ds = SeaIceDataset(data_root, 'train', stats, patch_size, augment=True)
    val_ds   = SeaIceDataset(data_root, 'val'  , stats, patch_size, augment=False)
    test_ds  = SeaIceDataset(data_root, 'test' , stats, patch_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              drop_last=True, worker_init_fn=_worker)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=1, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"[Dataset] train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return train_loader, val_loader, test_loader
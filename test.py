"""test.py"""
import os
import argparse
import numpy as np
import torch
from tqdm import tqdm

from dataset import build_dataloaders
from models.model import SeaIceModel
from utils   import MetricTracker, load_checkpoint

import rasterio
from rasterio.transform import from_origin

def save_tif(arr, path, ref_path=None):
    H, W = arr.shape
    if ref_path is not None and os.path.exists(ref_path):
        with rasterio.open(ref_path) as ref:
            profile = ref.profile.copy()
        profile.update(count=1, dtype='float32', nodata=np.nan)
    else:
        profile = dict(driver='GTiff', height=H, width=W,
                       count=1, dtype='float32',
                       transform=from_origin(0, 0, 1, 1), nodata=np.nan)
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(arr.astype(np.float32), 1)

def get_args():
    p = argparse.ArgumentParser("Sea Ice Testing")
    p.add_argument("--data_root",        type=str, default="./data")
    p.add_argument("--stats_file",       type=str, default="./data/stats.json")
    p.add_argument("--checkpoint",       type=str, required=True)
    p.add_argument("--save_dir",         type=str, default="./predictions")
    p.add_argument("--save_predictions", action="store_true")
    p.add_argument("--batch_size",       type=int, default=1)
    p.add_argument("--num_workers",      type=int, default=4)
    p.add_argument("--patch_size",       type=int, default=512)
    p.add_argument("--sar_channels",       type=int, default=3)
    p.add_argument("--era5_channels",      type=int, default=3)
    p.add_argument("--embed_dim",          type=int, default=768)
    p.add_argument("--depth",              type=int, default=12)
    p.add_argument("--num_heads",          type=int, default=12)
    p.add_argument("--cg_LoRA_r",             type=int, default=4)
    p.add_argument("--decoder_dim",        type=int, default=256)
    p.add_argument("--num_queries",        type=int, default=2)
    p.add_argument("--num_decoder_layers", type=int, default=6)
    p.add_argument("--gpu", type=str, default="0")
    return p.parse_args()

@torch.no_grad()
def test(model, loader, device, data_root= None, save_dir=None, save_preds=False):
    model.eval()
    metric = MetricTracker()
    if save_preds: os.makedirs(save_dir, exist_ok=True)

    pbar = tqdm(loader, desc="[Test]", ncols=140)
    for batch in pbar:
        sar   = batch['sar']       .to(device)
        era5  = batch['era5']      .to(device)
        amsr2 = batch['amsr2']     .to(device)
        label = batch['label']     .to(device)
        vmask = batch['valid_mask'].to(device)

        outputs = model(sar, era5, amsr2)
        pred_logits = outputs[-1]
        metric.update(pred_logits, label, vmask)

        if save_preds:
            prob = torch.sigmoid(pred_logits).cpu().numpy()         # (B,1,H,W)
            vm   = vmask.cpu().numpy()
            for b in range(prob.shape[0]):
                fid = batch['file_id'][b]
                p_out = prob[b, 0].copy()
                p_out[vm[b, 0] == 0] = np.nan
                ref = os.path.join(data_root, 'Label', f'{fid}.tif')
                save_tif(p_out, os.path.join(save_dir, f"{fid}_pred.tif"), ref_path=ref)

        m_now = metric.compute()
        pbar.set_postfix({'mIoU': f"{m_now['mIoU']:.4f}", 'mF1': f"{m_now['mF1']:.4f}"})

    return metric.compute()

def main():
    args = get_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    _, _, test_loader = build_dataloaders(
        data_root=args.data_root, stats_file=args.stats_file,
        patch_size=args.patch_size, batch_size=args.batch_size,
        num_workers=args.num_workers)

    model = SeaIceModel(
        sar_channels=args.sar_channels, era5_channels=args.era5_channels,
        img_size=args.patch_size,
        embed_dim=args.embed_dim, depth=args.depth, num_heads=args.num_heads,
        cg_LoRA_r=args.cg_LoRA_r, decoder_dim=args.decoder_dim,
        num_queries=args.num_queries, num_decoder_layers=args.num_decoder_layers,
    ).to(device)

    load_checkpoint(args.checkpoint, model)
    print(f"Load checkpoint: {args.checkpoint}")

    metrics = test(model, test_loader, device, args.data_root, args.save_dir, args.save_predictions)

    for k, v in metrics.items(): print(f"  {k:15s}: {v:.4f}")
    print("=" * 60)

    import json

    os.makedirs(args.save_dir, exist_ok=True)
    result_path = os.path.join(args.save_dir, "test_metrics.json")
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f,
                indent=2, ensure_ascii=False)
    print(f"metrics are saved to: {result_path}")

if __name__ == "__main__":
    main()
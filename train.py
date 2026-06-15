"""train.py"""
import os
import math
import argparse
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import build_dataloaders
from models.model   import SeaIceModel
from losses import SeaIceLoss
from utils import MetricTracker, AverageMeter, save_checkpoint, load_checkpoint

def get_args():
    p = argparse.ArgumentParser("Sea Ice Multi-Modal Training")
    p.add_argument("--data_root",   type=str, default="./data")
    p.add_argument("--stats_file",  type=str, default="./data/stats.json")
    p.add_argument("--save_dir",    type=str, default="./checkpoints")
    p.add_argument("--log_dir",     type=str, default="./logs")
    p.add_argument("--resume",      type=str, default=None)
    p.add_argument("--pretrained",    type=str,  default="./pretrained/mae_pretrain_vit_base.pth",
                   help="MAE pretrained path")
    p.add_argument("--freeze_mode",   type=str,  default='backbone',
                   choices=['none', 'backbone', 'attn_only', 'all'])

    p.add_argument("--patch_size",  type=int, default=512)
    p.add_argument("--batch_size",  type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--sar_channels",       type=int, default=3)  
    p.add_argument("--era5_channels",      type=int, default=3)   

    p.add_argument("--embed_dim",          type=int, default=768)
    p.add_argument("--depth",              type=int, default=12)
    p.add_argument("--num_heads",          type=int, default=12)
    p.add_argument("--cg_LoRA_r",             type=int, default=4)
    p.add_argument("--decoder_dim",        type=int, default=256)
    p.add_argument("--num_queries",        type=int, default=2)
    p.add_argument("--num_decoder_layers", type=int, default=6)

    p.add_argument("--epochs",        type=int,   default=100)
    p.add_argument("--lr",            type=float, default=1e-4)
    p.add_argument("--min_lr",        type=float, default=1e-5)
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int,   default=10)
    p.add_argument("--grad_clip",     type=float, default=5.0)

    p.add_argument("--w_focal",    type=float, default=0.4)
    p.add_argument("--w_dice",     type=float, default=0.4)
    p.add_argument("--w_boundary", type=float, default=0.2)
    p.add_argument("--w_cons",     type=float, default=0.05)

    p.add_argument("--gpu", type=str, default="3")
    return p.parse_args()

def train_one_epoch(model, loader, criterion, optimizer, device, writer, epoch, grad_clip):
    model.train()
    loss_meter = AverageMeter(); metric = MetricTracker()
    pbar = tqdm(loader, desc=f"[Train] Epoch {epoch+1}", ncols=140, leave=True, unit="batch")

    for batch in pbar:
        sar    = batch['sar']       .to(device, non_blocking=True)
        era5   = batch['era5']      .to(device, non_blocking=True)
        amsr2  = batch['amsr2']     .to(device, non_blocking=True)
        label  = batch['label']     .to(device, non_blocking=True)
        vmask  = batch['valid_mask'].to(device, non_blocking=True)

        if vmask.sum() == 0:       
            continue

        optimizer.zero_grad()
        outputs = model(sar, era5, amsr2)
        loss, d = criterion(outputs, label, amsr2, vmask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        loss_meter.update(loss.item(), sar.size(0))
        metric.update(outputs[-1].detach(), label, vmask)

        pbar.set_postfix({
            'loss':  f"{loss_meter.avg:.4f}",
            'focal': f"{d['focal']:.3f}", 'dice': f"{d['dice']:.3f}",
            'bd':    f"{d['boundary']:.3f}", 'cons': f"{d['consistency']:.3f}",
        })

    m = metric.compute()
    writer.add_scalar("Train/Loss", loss_meter.avg, epoch)
    writer.add_scalar("Train/mIoU", m['mIoU'], epoch)
    writer.add_scalar("Train/mF1",   m['mF1'],   epoch)
    return loss_meter.avg, m

@torch.no_grad()
def validate(model, loader, criterion, device, writer, epoch):
    model.eval()
    loss_meter = AverageMeter(); metric = MetricTracker()
    pbar = tqdm(loader, desc=f"[Val] Epoch {epoch+1}", ncols=140, leave=True, unit="batch")

    for batch in pbar:
        sar   = batch['sar']       .to(device, non_blocking=True)
        era5  = batch['era5']      .to(device, non_blocking=True)
        amsr2 = batch['amsr2']     .to(device, non_blocking=True)
        label = batch['label']     .to(device, non_blocking=True)
        vmask = batch['valid_mask'].to(device, non_blocking=True)

        if vmask.sum() == 0: continue

        outputs = model(sar, era5, amsr2)
        loss, _ = criterion(outputs, label, amsr2, vmask)
        loss_meter.update(loss.item(), sar.size(0))
        metric.update(outputs[-1], label, vmask)
        pbar.set_postfix({'loss': f"{loss_meter.avg:.4f}"})

    m = metric.compute()
    pbar.set_postfix({
        'loss': f"{loss_meter.avg:.4f}", 'mIoU': f"{m['mIoU']:.4f}",
        'mF1': f"{m['mF1']:.4f}", 'IoU_ice': f"{m['IoU_ice']:.4f}",
        'IoU_water': f"{m['IoU_water']:.4f}",
    })
    writer.add_scalar("Val/Loss",      loss_meter.avg, epoch)
    writer.add_scalar("Val/mIoU",      m['mIoU'],      epoch)
    writer.add_scalar("Val/mF1",        m['mF1'],        epoch)
    writer.add_scalar("Val/IoU_ice",   m['IoU_ice'],   epoch)
    writer.add_scalar("Val/IoU_water", m['IoU_water'], epoch)
    return loss_meter.avg, m

def main():
    args = get_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_loader, val_loader, _ = build_dataloaders(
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
    print(f"Param.: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    if args.pretrained:
        model.load_pretrained(args.pretrained)

    # 2. Freeze Backbone
    model.freeze_backbone(mode=args.freeze_mode)

    criterion = SeaIceLoss(
        w_focal=args.w_focal, w_dice=args.w_dice,
        w_boundary=args.w_boundary, w_cons=args.w_cons).to(device)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        cos = 0.5 * (1 + math.cos(progress * math.pi))
        return args.min_lr / args.lr + (1 - args.min_lr / args.lr) * cos
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_epoch, best_miou = 0, 0.0
    if args.resume:
        start_epoch, best_miou = load_checkpoint(args.resume, model, optimizer, scheduler)
        print(f"Recover epoch={start_epoch}, best_miou={best_miou:.4f}")

    writer = SummaryWriter(log_dir=args.log_dir)

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*70}")
        print(f"Epoch [{epoch+1}/{args.epochs}]  LR={optimizer.param_groups[0]['lr']:.2e}")

        train_one_epoch(model, train_loader, criterion, optimizer,
                        device, writer, epoch, grad_clip=args.grad_clip)
        _, val_metrics = validate(model, val_loader, criterion, device, writer, epoch)
        scheduler.step()

        if val_metrics['mIoU'] > best_miou:
            best_miou = val_metrics['mIoU']
            save_checkpoint({
                'epoch': epoch + 1, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_miou': best_miou, 'val_metrics': val_metrics,
                'args': vars(args),
            }, args.save_dir, 'best.pth')
            print(f" Save the best (mIoU={best_miou:.4f})")
        else:
            print(f"  No improvement, the best mIoU={best_miou:.4f}")

        if (epoch + 1) % 10 == 0:
            save_checkpoint({'epoch': epoch + 1, 'model': model.state_dict()},
                            args.save_dir, f'epoch_{epoch+1}.pth')

    writer.close()
    print(f"\nThe train process is over, the best mIoU = {best_miou:.4f}")

if __name__ == "__main__":
    main()
"""
Fine-tuning script for DeepPhys.
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import time
import yaml
from tqdm import tqdm

# Adjust import according to your project layout
from deepphys.DeepPhys_model import DeepPhys
from training.dataset import UBFCClipDataset

def load_checkpoint(model, path, device):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt
    try:
        model.load_state_dict(state, strict=True)
    except Exception:
        model.load_state_dict(state, strict=False)

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    running_loss = 0.0
    for xb, yb in tqdm(loader, desc="Train", leave=False):
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        if scaler:
            with torch.cuda.amp.autocast():
                preds = model(xb)
                loss = criterion(preds, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * xb.size(0)
    return running_loss / len(loader.dataset)

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    abs_err = 0.0
    for xb, yb in tqdm(loader, desc="Val", leave=False):
        xb = xb.to(device)
        yb = yb.to(device)
        preds = model(xb)
        loss = criterion(preds, yb)
        running_loss += loss.item() * xb.size(0)
        abs_err += torch.sum(torch.abs(preds - yb)).item()
    mse = running_loss / len(loader.dataset)
    mae = abs_err / len(loader.dataset)
    return mse, mae

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clips_dir', type=str, required=True, help='Folder with clip_*.npy and bvp_*.npy')
    parser.add_argument('--checkpoint', type=str, default=None, help='Pretrained checkpoint (.pth)')
    parser.add_argument('--out_dir', type=str, default='results/finetune', help='Output folder for checkpoints/logs')
    parser.add_argument('--img_size', type=int, default=36, choices=[36,72,96], help='Image size used by model')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--window_len', type=int, default=2, help='Temporal window length in frames (>=2)')
    parser.add_argument('--val_split', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_amp', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataset & Dataloader
    ds = UBFCClipDataset(args.clips_dir, window_len=args.window_len, stride=1)
    # quick split
    val_n = max(1, int(len(ds) * args.val_split))
    train_n = len(ds) - val_n
    train_ds, val_ds = torch.utils.data.random_split(ds, [train_n, val_n])
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # Model
    model = DeepPhys(in_channels=3, img_size=args.img_size)  # model expects 6-channel input in forward split
    model = model.to(device)

    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, device)
        print(f"Loaded checkpoint {args.checkpoint}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    best_val = float('inf')
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler if args.use_amp else None)
        val_mse, val_mae = validate(model, val_loader, criterion, device)
        scheduler.step(val_mse)

        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{args.epochs} - train_loss: {train_loss:.6f} val_mse: {val_mse:.6f} val_mae: {val_mae:.6f} time: {elapsed:.1f}s")

        # Save best
        if val_mse < best_val:
            best_val = val_mse
            torch.save({'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict()},
                       os.path.join(args.out_dir, 'best.pth'))
            print("Saved best checkpoint.")

        # periodic
        torch.save({'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict()},
                   os.path.join(args.out_dir, f'epoch_{epoch}.pth'))

    print("Training finished.")

if __name__ == "__main__":
    main()

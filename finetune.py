"""
Fine-tune ChangeFormer (LEVIR-CD pretrained) on the Pakistan dataset.

Usage:
    python finetune.py \
        --data_root /content/dataset \
        --checkpoint /content/ChangeFormer/checkpoints/ChangeFormer/best_ckpt.pt \
        --output_dir /content/finetuned \
        --epochs 25 \
        --lr 5e-5

Two-stage training:
  Stage 1 (epochs 1–5):  Frozen encoder, decoder-only, LR=1e-4
  Stage 2 (epochs 6–25): Full network, LR=5e-5, cosine annealing
"""

import os
import sys
import argparse
import random
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

import cv2
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score

# ─────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",   default="/content/dataset")
    p.add_argument("--checkpoint",  default="/content/ChangeFormer/checkpoints/ChangeFormer/best_ckpt.pt")
    p.add_argument("--changeformer_dir", default="/content/ChangeFormer")
    p.add_argument("--output_dir",  default="/content/finetuned")
    p.add_argument("--epochs",      type=int,   default=25)
    p.add_argument("--lr",          type=float, default=5e-5)
    p.add_argument("--lr_stage1",   type=float, default=1e-4)
    p.add_argument("--stage1_epochs", type=int, default=5)
    p.add_argument("--batch_size",  type=int,   default=8)
    p.add_argument("--patch_size",  type=int,   default=256)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--no_augment",  action="store_true")
    return p.parse_args()


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ChangeDataset(Dataset):
    def __init__(self, root, split="train", patch_size=256, augment=True):
        self.root       = root
        self.split      = split
        self.patch_size = patch_size
        self.augment    = augment and (split == "train")

        list_file = Path(root) / "list" / f"{split}.txt"
        with open(list_file) as f:
            self.names = [l.strip() for l in f if l.strip()]

    def __len__(self):
        return len(self.names)

    def _load(self, path):
        img = np.array(Image.open(path).convert("RGB"))
        return img.astype(np.float32)

    def _normalize(self, img):
        img = img / 255.0
        img = (img - MEAN) / STD
        return img.astype(np.float32)

    def _augment(self, A, B, L):
        # Random horizontal flip
        if random.random() > 0.5:
            A = np.fliplr(A).copy()
            B = np.fliplr(B).copy()
            L = np.fliplr(L).copy()

        # Random vertical flip
        if random.random() > 0.5:
            A = np.flipud(A).copy()
            B = np.flipud(B).copy()
            L = np.flipud(L).copy()

        # Random 90° rotation
        k = random.choice([0, 1, 2, 3])
        if k > 0:
            A = np.rot90(A, k).copy()
            B = np.rot90(B, k).copy()
            L = np.rot90(L, k).copy()

        # Color jitter (only on images, not label)
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            A = np.clip(A * factor, 0, 255)
            B = np.clip(B * factor, 0, 255)

        return A, B, L

    def __getitem__(self, idx):
        name = self.names[idx]
        base = Path(self.root) / self.split

        A = self._load(base / "A" / f"{name}.png")
        B = self._load(base / "B" / f"{name}.png")
        L = np.array(Image.open(base / "label" / f"{name}.png"))

        # Ensure patch size
        h, w = A.shape[:2]
        if h != self.patch_size or w != self.patch_size:
            A = cv2.resize(A, (self.patch_size, self.patch_size))
            B = cv2.resize(B, (self.patch_size, self.patch_size))
            L = cv2.resize(L, (self.patch_size, self.patch_size), interpolation=cv2.INTER_NEAREST)

        # Augment before normalizing
        if self.augment:
            A, B, L = self._augment(A, B, L)

        # Label: ensure 0 or 1 (NOT 255)
        L = (L > 0).astype(np.int64)

        # Normalize images
        A = self._normalize(A)
        B = self._normalize(B)

        # HWC → CHW
        A = torch.from_numpy(A.transpose(2, 0, 1))
        B = torch.from_numpy(B.transpose(2, 0, 1))
        L = torch.from_numpy(L)

        return A, B, L


# ─────────────────────────────────────────────
# Loss: CE + Dice
# ─────────────────────────────────────────────

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)[:, 1]
        tgt   = targets.float()

        intersection = (probs * tgt).sum()
        union        = probs.sum() + tgt.sum()

        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice


class CombinedLoss(nn.Module):
    def __init__(self, ce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.ce    = nn.CrossEntropyLoss()
        self.dice  = DiceLoss()
        self.ce_w  = ce_weight
        self.dice_w = dice_weight

    def forward(self, logits, targets):
        ce_loss   = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.ce_w * ce_loss + self.dice_w * dice_loss


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def compute_metrics(preds_list, labels_list):
    preds  = np.concatenate(preds_list).ravel()
    labels = np.concatenate(labels_list).ravel()

    f1   = f1_score(labels, preds, zero_division=0)
    prec = precision_score(labels, preds, zero_division=0)
    rec  = recall_score(labels, preds, zero_division=0)
    iou  = f1 / (2 - f1 + 1e-8)

    return {"f1": f1, "precision": prec, "recall": rec, "iou": iou}


# ─────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────

def train_epoch(net, loader, optimizer, criterion, device, epoch_num):
    net.train()
    total_loss = 0
    preds_all, labels_all = [], []

    for i, (A, B, L) in enumerate(loader):
        A, B, L = A.to(device), B.to(device), L.to(device)

        optimizer.zero_grad()

        outputs = net(A, B)

        # ChangeFormer returns list of predictions (deep supervision)
        # Compute loss on all of them, weight final one highest
        loss = 0
        weights = [0.1, 0.1, 0.2, 0.2, 0.4]  # for 5 outputs

        if isinstance(outputs, (list, tuple)):
            for w, out in zip(weights[-len(outputs):], outputs):
                loss += w * criterion(out, L)
        else:
            loss = criterion(outputs, L)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        # Predictions from final output
        final = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
        pred = torch.argmax(final, dim=1).cpu().numpy()
        preds_all.append(pred)
        labels_all.append(L.cpu().numpy())

        if (i + 1) % 10 == 0:
            print(f"  Batch {i+1}/{len(loader)}  loss={loss.item():.4f}")

    metrics = compute_metrics(preds_all, labels_all)
    return total_loss / len(loader), metrics


@torch.no_grad()
def val_epoch(net, loader, criterion, device):
    net.eval()
    total_loss = 0
    preds_all, labels_all = [], []

    for A, B, L in loader:
        A, B, L = A.to(device), B.to(device), L.to(device)

        outputs = net(A, B)
        final   = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs

        loss = criterion(final, L)
        total_loss += loss.item()

        pred = torch.argmax(final, dim=1).cpu().numpy()
        preds_all.append(pred)
        labels_all.append(L.cpu().numpy())

    metrics = compute_metrics(preds_all, labels_all)
    return total_loss / len(loader), metrics


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    args = get_args()

    # Seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ChangeFormer import
    sys.path.insert(0, args.changeformer_dir)
    from models.networks import define_G
    from argparse import Namespace

    net_args = Namespace(
        net_G='base_transformer_pos_s4_dd8',
        gpu_ids=[0] if device == "cuda" else []
    )
    net = define_G(args=net_args, gpu_ids=net_args.gpu_ids)

    # Load LEVIR-CD pretrained weights
    if os.path.exists(args.checkpoint):
        print(f"Loading pretrained weights from {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state = ckpt.get('model_G_state_dict', ckpt.get('state_dict', ckpt))
        net.load_state_dict(state, strict=False)
        print("Loaded pretrained weights.")
    else:
        print("No checkpoint found — training from scratch.")

    net.to(device)

    # Datasets
    train_ds = ChangeDataset(args.data_root, "train", args.patch_size, augment=not args.no_augment)
    val_ds   = ChangeDataset(args.data_root, "val",   args.patch_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")

    criterion = CombinedLoss(ce_weight=0.5, dice_weight=0.5)

    os.makedirs(args.output_dir, exist_ok=True)

    best_f1  = 0.0
    log_rows = []

    # ─────────────────────────────────────────
    # STAGE 1: Frozen encoder
    # ─────────────────────────────────────────

    print("\n── Stage 1: Frozen encoder ──")

    # Freeze backbone (MiT encoder)
    for name, param in net.named_parameters():
        if "backbone" in name or "encoder" in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, net.parameters()),
        lr=args.lr_stage1,
        weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.stage1_epochs)

    for epoch in range(1, args.stage1_epochs + 1):
        print(f"\n[Stage1] Epoch {epoch}/{args.stage1_epochs}")
        tr_loss, tr_m = train_epoch(net, train_loader, optimizer, criterion, device, epoch)
        vl_loss, vl_m = val_epoch(net, val_loader, criterion, device)
        scheduler.step()

        print(f"  Train: loss={tr_loss:.4f} F1={tr_m['f1']:.4f} IoU={tr_m['iou']:.4f}")
        print(f"  Val:   loss={vl_loss:.4f} F1={vl_m['f1']:.4f} IoU={vl_m['iou']:.4f} Prec={vl_m['precision']:.4f} Rec={vl_m['recall']:.4f}")

        log_rows.append({"stage": 1, "epoch": epoch, "tr_loss": tr_loss, **{f"tr_{k}": v for k,v in tr_m.items()}, "vl_loss": vl_loss, **{f"vl_{k}": v for k,v in vl_m.items()}})

        if vl_m["f1"] > best_f1:
            best_f1 = vl_m["f1"]
            torch.save({"model_G_state_dict": net.state_dict(), "epoch": epoch, "f1": best_f1},
                       os.path.join(args.output_dir, "best_ckpt.pt"))
            print(f"  ✓ New best F1: {best_f1:.4f}")

    # ─────────────────────────────────────────
    # STAGE 2: Full network
    # ─────────────────────────────────────────

    print("\n── Stage 2: Full network ──")

    for param in net.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,}")

    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )
    stage2_epochs = args.epochs - args.stage1_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=stage2_epochs)

    for epoch in range(1, stage2_epochs + 1):
        print(f"\n[Stage2] Epoch {epoch}/{stage2_epochs}")
        tr_loss, tr_m = train_epoch(net, train_loader, optimizer, criterion, device, epoch)
        vl_loss, vl_m = val_epoch(net, val_loader, criterion, device)
        scheduler.step()

        print(f"  Train: loss={tr_loss:.4f} F1={tr_m['f1']:.4f} IoU={tr_m['iou']:.4f}")
        print(f"  Val:   loss={vl_loss:.4f} F1={vl_m['f1']:.4f} IoU={vl_m['iou']:.4f} Prec={vl_m['precision']:.4f} Rec={vl_m['recall']:.4f}")

        log_rows.append({"stage": 2, "epoch": epoch, "tr_loss": tr_loss, **{f"tr_{k}": v for k,v in tr_m.items()}, "vl_loss": vl_loss, **{f"vl_{k}": v for k,v in vl_m.items()}})

        if vl_m["f1"] > best_f1:
            best_f1 = vl_m["f1"]
            torch.save({"model_G_state_dict": net.state_dict(), "epoch": epoch, "f1": best_f1},
                       os.path.join(args.output_dir, "best_ckpt.pt"))
            print(f"  ✓ New best F1: {best_f1:.4f}")

        # Save latest
        torch.save({"model_G_state_dict": net.state_dict(), "epoch": epoch},
                   os.path.join(args.output_dir, "last_ckpt.pt"))

    # ─────────────────────────────────────────
    # Save training log
    # ─────────────────────────────────────────

    import pandas as pd
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(os.path.join(args.output_dir, "training_log.csv"), index=False)

    print(f"\n✓ Training complete. Best val F1: {best_f1:.4f}")
    print(f"  Checkpoint: {args.output_dir}/best_ckpt.pt")


if __name__ == "__main__":
    main()

"""
Prepare training patches from Pakistan GeoTIFF data.
Fixed version of the notebook — corrects label values, balances classes,
reads pixel size from metadata.

Usage:
    python prepare_dataset.py \
        --data_dir /content/drive/MyDrive/PakistanZones \
        --output_dir /content/dataset \
        --patch_size 256 \
        --stride 128 \
        --val_split 0.1
"""

import os
import argparse
import random
import numpy as np
import rasterio
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    default="/content/drive/MyDrive/PakistanZones")
    p.add_argument("--output_dir",  default="/content/dataset")
    p.add_argument("--patch_size",  type=int,   default=256)
    p.add_argument("--stride",      type=int,   default=128)
    p.add_argument("--val_split",   type=float, default=0.1)
    p.add_argument("--min_change",  type=float, default=0.001, help="Minimum change ratio to keep a patch")
    p.add_argument("--balance",     action="store_true", default=True, help="Balance changed/unchanged patches")
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


# ─────────────────────────────────────────────
# Regions (update paths as needed)
# ─────────────────────────────────────────────

REGIONS = [
    {
        "name":   "lahore",
        "before": "dha_lahore_before_2016.tif",
        "after":  "dha_lahore_after_2024.tif",
        "label":  "dha_lahore_change_map.tif",
    },
    {
        "name":   "orangi",
        "before": "orangi_before_2016.tif",
        "after":  "orangi_after_2024.tif",
        "label":  "orangi_change_map.tif",
    },
    {
        "name":   "karachi",
        "before": "karachi_port_before_2016_fixed.tif",
        "after":  "karachi_port_after_2024_fixed.tif",
        "label":  "karachi_change_map.tif",
    },
]


# ─────────────────────────────────────────────
# Image processing
# ─────────────────────────────────────────────

def normalize_img(img: np.ndarray) -> np.ndarray:
    """Percentile stretch per band. Returns uint8."""
    img = img.astype(np.float32)
    out = np.zeros_like(img)

    for c in range(img.shape[2]):
        band = img[:, :, c]
        p2, p98 = np.percentile(band, (2, 98))
        band = np.clip(band, p2, p98)
        band = (band - p2) / (p98 - p2 + 1e-6)
        out[:, :, c] = (band * 255).astype(np.uint8)

    return out.astype(np.uint8)


def load_tiff_rgb(path: str) -> tuple:
    """
    Load GeoTIFF as RGB uint8 array.
    Returns (image, pixel_size_m).
    Reads actual pixel size from metadata.
    """
    with rasterio.open(path) as src:
        img = src.read()

        # Get ground sampling distance
        # src.res returns (x_res, y_res) in CRS units
        # For UTM (meters): directly in meters
        # For geographic (degrees): approximate via latitude
        crs = src.crs
        res_x, res_y = src.res

        if crs and crs.is_geographic:
            # Approximate: 1 degree ≈ 111 km at equator
            # For Pakistan (lat ~30): 1 deg lon ≈ 96 km
            pixel_size_m = res_x * 111_000  # rough approximation
        else:
            pixel_size_m = abs(res_x)  # already in meters

    img = np.transpose(img[:3], (1, 2, 0))  # CHW → HWC, take first 3 bands
    img = normalize_img(img)

    return img, pixel_size_m


# ─────────────────────────────────────────────
# Patch extraction
# ─────────────────────────────────────────────

def extract_patches(before, after, label, patch_size, stride, prefix, min_change_ratio):
    """
    Extract all valid patches from a region.
    Returns list of (name, A_patch, B_patch, L_patch, has_change)
    """
    H, W = label.shape
    patches = []
    count   = 0

    ys = range(0, H - patch_size + 1, stride)
    xs = range(0, W - patch_size + 1, stride)

    for y in tqdm(ys, desc=f"  {prefix}"):
        for x in xs:
            A = before[y:y+patch_size, x:x+patch_size]
            B = after [y:y+patch_size, x:x+patch_size]
            L = label [y:y+patch_size, x:x+patch_size]

            # Skip near-black patches (cloud/nodata)
            if np.mean(A) < 5 or np.mean(B) < 5:
                continue

            # ─────────────────────────────────
            # CRITICAL FIX: Label as 0 or 1
            # NOT * 255 — ChangeFormer expects class indices 0/1
            # ─────────────────────────────────
            L_binary = (L > 0).astype(np.uint8)  # values: 0 or 1

            change_ratio = np.mean(L_binary)
            has_change   = change_ratio >= min_change_ratio

            name = f"{prefix}_patch_{count}.png"
            patches.append((name, A, B, L_binary, has_change))
            count += 1

    return patches


# ─────────────────────────────────────────────
# Save split
# ─────────────────────────────────────────────

def save_patches(patches, output_dir, split):
    """Save patches to disk. Labels saved as 0/1 grayscale PNGs."""
    names = []

    for name, A, B, L, _ in tqdm(patches, desc=f"Saving {split}"):
        stem = name.replace(".png", "")

        Image.fromarray(A).save(f"{output_dir}/{split}/A/{stem}.png")
        Image.fromarray(B).save(f"{output_dir}/{split}/B/{stem}.png")

        # ── Save label as 0/1 PNG ──────────────
        # IMPORTANT: PIL saves 0 and 1 — ChangeFormer reads these directly as class indices
        # Do NOT multiply by 255 here
        Image.fromarray(L, mode="L").save(f"{output_dir}/{split}/label/{stem}.png")

        names.append(stem)

    # Write list file (no extension)
    with open(f"{output_dir}/list/{split}.txt", "w") as f:
        for n in names:
            f.write(n + "\n")

    return names


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    args = get_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    data_dir   = args.data_dir
    output_dir = args.output_dir

    # Create directories
    for split in ["train", "val"]:
        for folder in ["A", "B", "label"]:
            os.makedirs(f"{output_dir}/{split}/{folder}", exist_ok=True)
    os.makedirs(f"{output_dir}/list", exist_ok=True)

    all_changed   = []
    all_unchanged = []
    pixel_sizes   = []

    # ── Process each region ──────────────────

    for region in REGIONS:
        before_path = os.path.join(data_dir, region["before"])
        after_path  = os.path.join(data_dir, region["after"])
        label_path  = os.path.join(data_dir, region["label"])

        if not all(os.path.exists(p) for p in [before_path, after_path, label_path]):
            print(f"[SKIP] {region['name']} — files not found")
            continue

        print(f"\nProcessing: {region['name']}")

        before, px = load_tiff_rgb(before_path)
        after,  _  = load_tiff_rgb(after_path)
        pixel_sizes.append(px)

        print(f"  Pixel size: {px:.1f}m  |  Image: {before.shape[:2]}")

        with rasterio.open(label_path) as src:
            label = src.read(1)

        patches = extract_patches(
            before, after, label,
            args.patch_size, args.stride,
            region["name"],
            args.min_change
        )

        changed   = [p for p in patches if p[4]]
        unchanged = [p for p in patches if not p[4]]

        print(f"  Changed: {len(changed)}  |  Unchanged: {len(unchanged)}")

        all_changed.extend(changed)
        all_unchanged.extend(unchanged)

    print(f"\nTotal changed patches:   {len(all_changed)}")
    print(f"Total unchanged patches: {len(all_unchanged)}")

    # ── Balance ──────────────────────────────

    if args.balance and len(all_unchanged) > len(all_changed):
        # Sample equal number of unchanged patches
        sampled_unchanged = random.sample(all_unchanged, len(all_changed))
        print(f"Balanced: keeping {len(sampled_unchanged)} unchanged patches")
    else:
        sampled_unchanged = all_unchanged

    all_patches = all_changed + sampled_unchanged
    random.shuffle(all_patches)

    print(f"Total patches for training: {len(all_patches)}")

    # ── Train/val split ──────────────────────

    train_patches, val_patches = train_test_split(
        all_patches,
        test_size=args.val_split,
        random_state=args.seed
    )

    print(f"\nTrain: {len(train_patches)}")
    print(f"Val:   {len(val_patches)}")

    # ── Save ─────────────────────────────────

    save_patches(train_patches, output_dir, "train")
    save_patches(val_patches,   output_dir, "val")

    # Copy val as test too
    save_patches(val_patches, output_dir, "val")

    # ── Summary ──────────────────────────────

    if pixel_sizes:
        avg_px = np.mean(pixel_sizes)
        print(f"\nAverage pixel size across regions: {avg_px:.1f}m")
        print(f"Note: Use this value in the app's 'Pixel Size' setting")

    print(f"\n✓ Dataset saved to: {output_dir}")
    print(f"  list/train.txt: {len(train_patches)} entries")
    print(f"  list/val.txt:   {len(val_patches)} entries")


if __name__ == "__main__":
    main()

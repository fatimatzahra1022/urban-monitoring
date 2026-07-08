
import os
import sys
import numpy as np
import cv2
from pathlib import Path
import streamlit as st

import torch
import torch.nn.functional as F


from pathlib import Path

CHANGEFORMER_DIR = str(
    Path(__file__).resolve().parent.parent / "ChangeFormer"
)

MODEL_AVAILABLE = False

try:
    sys.path.append(CHANGEFORMER_DIR)
    from models.networks import define_G
    from argparse import Namespace
    MODEL_AVAILABLE = True
    print("ChangeFormer imported successfully")
except Exception as e:
    print("ChangeFormer import failed:", e)


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

PATCH_SIZE = 256
STRIDE     = 128   # Overlapping for smooth predictions
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# ImageNet-style mean/std (ChangeFormer uses these)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────

def load_model(checkpoint_path: str):
    """
    Load ChangeFormer from checkpoint.
    Returns None if checkpoint or ChangeFormer not available.
    """
    if not MODEL_AVAILABLE:
        return None

    if not os.path.exists(checkpoint_path):
        return None

    try:
        args = Namespace(
            net_G='base_transformer_pos_s4_dd8',
            gpu_ids=[0] if DEVICE == "cuda" else []
        )

        net = define_G(args=args, gpu_ids=args.gpu_ids)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

        # Handle different checkpoint formats
        state_dict = checkpoint.get(
            'model_G_state_dict',
            checkpoint.get('state_dict', checkpoint)
        )

        net.load_state_dict(state_dict, strict=False)
        net.to(DEVICE)
        net.eval()

        return net

    except Exception as e:
        import traceback
        st.error(f"MODEL LOAD ERROR: {e}")
        traceback.print_exc()
        raise


# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────

def normalize_image(img: np.ndarray) -> np.ndarray:
    """
    Percentile stretch then ImageNet normalize.
    Input:  H x W x 3, uint8 or float, RGB
    Output: H x W x 3, float32, normalized
    """
    img = img.astype(np.float32)

    # Percentile stretch per channel
    for c in range(3):
        p2, p98 = np.percentile(img[:, :, c], (2, 98))
        img[:, :, c] = np.clip(img[:, :, c], p2, p98)
        img[:, :, c] = (img[:, :, c] - p2) / (p98 - p2 + 1e-6)

    # ImageNet normalize
    img = (img - MEAN) / STD

    return img.astype(np.float32)


def to_tensor(patch: np.ndarray) -> torch.Tensor:
    """H x W x C → 1 x C x H x W tensor."""
    t = torch.from_numpy(patch.transpose(2, 0, 1))
    return t.unsqueeze(0).to(DEVICE)


# ─────────────────────────────────────────────
# Resize helper
# ─────────────────────────────────────────────

def resize_to_match(img1: np.ndarray, img2: np.ndarray):
    """Resize img2 to match img1 dimensions if they differ."""
    if img1.shape[:2] != img2.shape[:2]:
        h, w = img1.shape[:2]
        img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_LINEAR)
    return img1, img2


# ─────────────────────────────────────────────
# Sliding window prediction (with overlap averaging)
# ─────────────────────────────────────────────

def sliding_window_predict(net, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """
    Run ChangeFormer over full image using overlapping patches.
    Returns probability map (float32, 0–1).
    """
    H, W, _ = before.shape

    prob_map  = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    ys = list(range(0, H - PATCH_SIZE, STRIDE))
    xs = list(range(0, W - PATCH_SIZE, STRIDE))

    # Include last patch if image > PATCH_SIZE
    if H >= PATCH_SIZE and (H - PATCH_SIZE) % STRIDE != 0:
        ys.append(H - PATCH_SIZE)
    if W >= PATCH_SIZE and (W - PATCH_SIZE) % STRIDE != 0:
        xs.append(W - PATCH_SIZE)

    for y in ys:
        for x in xs:
            A = before[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            B = after [y:y+PATCH_SIZE, x:x+PATCH_SIZE]

            A_t = to_tensor(A)
            B_t = to_tensor(B)

            with torch.no_grad():
                preds = net(A_t, B_t)

                # ChangeFormer returns list of predictions; use last (finest)
                logits = preds[-1]

                # Softmax → probability of "changed" class (class 1)
                prob = F.softmax(logits, dim=1)[:, 1, :, :]
                prob = prob.squeeze().cpu().numpy()

            prob_map [y:y+PATCH_SIZE, x:x+PATCH_SIZE] += prob
            count_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1.0

    # Average overlapping regions
    count_map = np.maximum(count_map, 1)
    prob_map  = prob_map / count_map

    return prob_map


# ─────────────────────────────────────────────
# Demo / fallback prediction
# ─────────────────────────────────────────────

def demo_predict(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """
    Fallback when no model is available.
    Uses pixel-difference heuristic to simulate a change map.
    Not suitable for real analysis — clearly labeled as demo.
    """
    b = before.astype(np.float32) / 255.0
    a = after.astype(np.float32) / 255.0

    diff = np.abs(a - b).mean(axis=2)

    # Smooth
    from scipy.ndimage import gaussian_filter
    diff = gaussian_filter(diff, sigma=3)

    # Normalize to [0, 1]
    diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)

    return diff.astype(np.float32)


# ─────────────────────────────────────────────
# Postprocessing
# ─────────────────────────────────────────────

def postprocess(prob_map: np.ndarray, threshold: float, min_patch_size: int) -> np.ndarray:
    """
    Threshold probability map → binary mask.
    Remove small isolated blobs.
    Returns uint8 binary mask (0 or 1).
    """
    binary = (prob_map > threshold).astype(np.uint8)

    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Remove small components
    from scipy.ndimage import label as scipy_label
    labeled, n = scipy_label(binary)

    for i in range(1, n + 1):
        if np.sum(labeled == i) < min_patch_size:
            binary[labeled == i] = 0

    return binary.astype(np.uint8)


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def predict_change_map(
    model,
    before: np.ndarray,
    after: np.ndarray,
    threshold: float = 0.5,
    min_patch_size: int = 100,
) -> np.ndarray:
    """
    Full prediction pipeline.
    Returns binary change mask (0=unchanged, 1=changed), uint8.
    """

    # Align sizes
    before, after = resize_to_match(before, after)

    H, W = before.shape[:2]

    # If smaller than one patch, pad
    if H < PATCH_SIZE or W < PATCH_SIZE:
        pad_h = max(0, PATCH_SIZE - H)
        pad_w = max(0, PATCH_SIZE - W)
        before = np.pad(before, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        after  = np.pad(after,  ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

    # Normalize
    before_n = normalize_image(before)
    after_n  = normalize_image(after)

    # Predict
    if model is not None:
        prob_map = sliding_window_predict(model, before_n, after_n)
    else:
        prob_map = demo_predict(before, after)

    # Crop back if padded
    prob_map = prob_map[:H, :W]

    # Postprocess
    change_mask = postprocess(prob_map, threshold, min_patch_size)

    return change_mask

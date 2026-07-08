---
title: Urban Expansion Monitoring System
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

# 🛰️ Urban Expansion Monitoring System

Change detection dashboard powered by **ChangeFormer** (LEVIR-CD pretrained, Pakistan fine-tuned).
Upload before/after satellite imagery → get change maps, area statistics, growth direction, hotspot density, and a downloadable PDF report.

---

## Project Structure

```
urban_expansion_system/
├── app.py                  ← Streamlit dashboard (run this)
├── finetune.py             ← Two-stage fine-tuning script
├── prepare_dataset.py      ← Dataset preparation (fixed from notebook)
├── requirements.txt
├── model/
│   └── inference.py        ← ChangeFormer loading + sliding-window prediction
└── utils/
    ├── analysis.py         ← Statistics, direction, hotspot, components
    └── report.py           ← PDF report generator
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Clone ChangeFormer

```bash
git clone https://github.com/wgcban/ChangeFormer.git
export CHANGEFORMER_DIR=/path/to/ChangeFormer
```

### 3. Get pretrained weights (LEVIR-CD)

Download from the ChangeFormer repo or HuggingFace:
```bash
# Option A: from ChangeFormer repo releases
gdown --id 1IIzB4PHKQ2MN_qSqVg4BDNO-mFYHLVG4 -O checkpoints/levir_pretrained.pt

# Option B: use your already-trained checkpoint
cp /content/ChangeFormer/checkpoints/ChangeFormer/best_ckpt.pt checkpoints/
```

---

## Step 1: Prepare Dataset

Fixes the label bug from the notebook (labels as 0/1, not 255), balances classes, reads pixel size from GeoTIFF metadata.

```bash
python prepare_dataset.py \
    --data_dir /content/drive/MyDrive/PakistanZones \
    --output_dir /content/dataset \
    --patch_size 256 \
    --stride 128 \
    --val_split 0.1 \
    --balance
```

---

## Step 2: Fine-tune

Two-stage training: frozen encoder first (5 epochs), then full network (20 epochs). Uses CE + Dice loss.

```bash
python finetune.py \
    --data_root /content/dataset \
    --checkpoint checkpoints/levir_pretrained.pt \
    --changeformer_dir /path/to/ChangeFormer \
    --output_dir checkpoints/pakistan_finetuned \
    --epochs 25 \
    --batch_size 8
```

Training log saved to `checkpoints/pakistan_finetuned/training_log.csv`.
Best checkpoint by val F1 saved as `best_ckpt.pt`.

**Expected performance (val F1):**
- After stage 1: ~0.55–0.65
- After stage 2: ~0.70–0.80 (depending on dataset size)

---

## Step 3: Run the Dashboard

```bash
streamlit run app.py
```

Set the checkpoint path in the sidebar to your fine-tuned weights.

**Demo mode:** If no checkpoint is available, the app runs with a pixel-difference fallback so you can test the UI with any images.

---

## Dashboard Features

| Feature | Description |
|---|---|
| Change Map | Binary overlay on after-image |
| Hotspot Density | Gaussian-smoothed concentration map |
| Growth Direction | 8-direction polar chart |
| Statistics | Area (km²), rate, clusters |
| Confidence Threshold | Adjustable per-session |
| PDF Report | Full report with all maps + tables |
| CSV Export | Machine-readable stats |
| Change Map PNG | Raw binary mask download |

---

## Key Fixes from Notebook

| Issue | Fix Applied |
|---|---|
| Labels saved as 255 | `(L > 0).astype(np.uint8)` — values 0 or 1 |
| Inference STRIDE=256 (no overlap) | STRIDE=128 + overlap averaging |
| All patches biased toward change | Balanced 1:1 changed:unchanged |
| Pixel size hardcoded as 10m | Read from `rasterio src.res` |
| No size alignment check | `resize_to_match()` before inference |
| `list.txt` with `.png` extension | Written without extension |

---

## Notes

- **Pixel Size:** Sentinel-2 = 10m. Landsat = 30m. Always verify from your GeoTIFF CRS.
- **CHANGEFORMER_DIR** env variable: set this so the app can find the ChangeFormer source.
- For large images (>5000px): inference may be slow on CPU. Use GPU (Colab T4 works well).
- The demo mode uses pixel difference, not the neural network — clearly labeled in the sidebar.

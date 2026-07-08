"""
Spatial analysis utilities for urban expansion monitoring.
All functions operate on binary change masks (0/1 uint8 arrays).
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, label as scipy_label


# ─────────────────────────────────────────────
# Basic statistics
# ─────────────────────────────────────────────

def compute_statistics(change_map: np.ndarray, pixel_size_m: float) -> dict:
    """
    Compute area statistics from a binary change map.

    Args:
        change_map:   H x W uint8, values 0 or 1
        pixel_size_m: ground sampling distance in metres

    Returns:
        dict with area measurements
    """
    pixel_area_m2  = pixel_size_m ** 2
    pixel_area_km2 = pixel_area_m2 / 1_000_000

    total_px     = change_map.size
    changed_px   = int(np.sum(change_map > 0))
    unchanged_px = total_px - changed_px

    changed_area_km2   = changed_px   * pixel_area_km2
    unchanged_area_km2 = unchanged_px * pixel_area_km2
    total_area_km2     = total_px     * pixel_area_km2

    change_pct = (changed_px / total_px) * 100

    return {
        "total_px":           total_px,
        "changed_px":         changed_px,
        "unchanged_px":       unchanged_px,
        "total_area_km2":     round(total_area_km2, 4),
        "changed_area_km2":   round(changed_area_km2, 4),
        "unchanged_area_km2": round(unchanged_area_km2, 4),
        "change_pct":         round(change_pct, 3),
        "pixel_size_m":       pixel_size_m,
        "pixel_area_m2":      pixel_area_m2,
    }


# ─────────────────────────────────────────────
# Growth direction  (FIXED: removed ghost "N " key,
#  directions now sum to 100 %)
# ─────────────────────────────────────────────

def compute_growth_direction(change_map: np.ndarray) -> dict:
    """
    Compute directional distribution of urban change.
    Divides the image into 8 compass sectors and returns
    what percentage of changed pixels fall in each.

    Returns:
        dict  direction_label → % of total change pixels
              (values sum to 100.0)
    """
    H, W = change_map.shape
    cy, cx = H / 2.0, W / 2.0

    ys = np.arange(H)
    xs = np.arange(W)
    XX, YY = np.meshgrid(xs, ys)

    dy = YY - cy
    dx = XX - cx

    # bearing: 0 = North, clockwise
    bearing = (np.degrees(np.arctan2(dx, -dy))) % 360

    # 8 sectors — N handled with wrap-around
    sector_ranges = {
        "NE": (22.5,   67.5),
        "E":  (67.5,  112.5),
        "SE": (112.5, 157.5),
        "S":  (157.5, 202.5),
        "SW": (202.5, 247.5),
        "W":  (247.5, 292.5),
        "NW": (292.5, 337.5),
    }

    changed_mask  = change_map > 0
    total_changed = int(changed_mask.sum())

    if total_changed == 0:
        return {d: 0.0 for d in ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]}

    result = {}

    # North: 337.5–360 OR 0–22.5
    n_mask     = ((bearing >= 337.5) | (bearing < 22.5)) & changed_mask
    result["N"] = float(n_mask.sum() / total_changed * 100)

    for label, (lo, hi) in sector_ranges.items():
        mask            = (bearing >= lo) & (bearing < hi) & changed_mask
        result[label]   = float(mask.sum() / total_changed * 100)

    # Force exact 100 % (floating-point rounding)
    total = sum(result.values())
    if total > 0:
        result = {k: round(v / total * 100, 2) for k, v in result.items()}

    return result


# ─────────────────────────────────────────────
# Hotspot density
# ─────────────────────────────────────────────

def compute_hotspot_density(
    change_map: np.ndarray,
    sigma: int = 25,
) -> np.ndarray:
    """
    Gaussian-kernel density map of change pixels.
    Returns float32 array normalised to [0, 1].
    """
    binary  = (change_map > 0).astype(np.float32)
    density = gaussian_filter(binary, sigma=sigma)
    max_val = density.max()
    if max_val > 0:
        density = density / max_val
    return density.astype(np.float32)


# ─────────────────────────────────────────────
# Connected components  (FIXED: pixel_size_m now used)
# ─────────────────────────────────────────────

def compute_connected_components(
    change_map: np.ndarray,
    min_size_px: int = 100,
    pixel_size_m: float = 10.0,
) -> dict:
    """
    Label and measure connected clusters of change.
    Returns stats about the cluster size distribution.
    """
    binary        = (change_map > 0).astype(np.uint8)
    labeled, n    = scipy_label(binary)
    pixel_area_km2 = (pixel_size_m ** 2) / 1_000_000

    sizes = [
        int(np.sum(labeled == i))
        for i in range(1, n + 1)
        if int(np.sum(labeled == i)) >= min_size_px
    ]

    if not sizes:
        return {
            "n_clusters":   0,
            "total_px":     0,
            "max_size_px":  0,
            "avg_size_px":  0,
            "max_size_km2": 0.0,
            "avg_size_km2": 0.0,
        }

    return {
        "n_clusters":   len(sizes),
        "total_px":     sum(sizes),
        "max_size_px":  max(sizes),
        "avg_size_px":  float(np.mean(sizes)),
        "max_size_km2": round(max(sizes)             * pixel_area_km2, 5),
        "avg_size_km2": round(float(np.mean(sizes))  * pixel_area_km2, 5),
    }


# ─────────────────────────────────────────────
# NDVI from multispectral bands
# ─────────────────────────────────────────────

def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Compute NDVI from red and NIR float32 bands.
    Returns float32 array in [-1, 1].
    """
    ndvi = (nir - red) / (nir + red + 1e-6)
    return ndvi.astype(np.float32)


# ─────────────────────────────────────────────
# Land source classification  (FIXED: no category overlap)
# ─────────────────────────────────────────────

def classify_land_source(
    ndvi: np.ndarray,
    change_mask: np.ndarray,
    pixel_size_m: float = 10.0,
) -> dict:
    """
    Classify changed pixels into land-cover types using NDVI.

    Thresholds (mutually exclusive, exhaustive):
        Dense vegetation / cropland  : NDVI > 0.30
        Sparse vegetation / grassland: 0.10 < NDVI <= 0.30
        Bare soil / built-up land    : NDVI <= 0.10

    Args:
        ndvi:        H x W float32 NDVI map
        change_mask: H x W binary (0/1) change map
        pixel_size_m: metres per pixel

    Returns:
        dict with area and percentage per land type
    """
    pixel_area_km2 = (pixel_size_m ** 2) / 1_000_000
    changed        = change_mask > 0

    # Mutually exclusive — no pixel counted twice
    agriculture = changed & (ndvi > 0.30)
    vegetation  = changed & (ndvi > 0.10) & (ndvi <= 0.30)
    bare_built  = changed & (ndvi <= 0.10)

    counts = {
        "Agricultural / Dense Vegetation": int(agriculture.sum()),
        "Sparse Vegetation / Grassland":   int(vegetation.sum()),
        "Bare Soil / Built-up":            int(bare_built.sum()),
    }

    total = sum(counts.values()) or 1   # avoid div-by-zero

    return {
        label: {
            "pixels":   px,
            "area_km2": round(px * pixel_area_km2, 4),
            "pct":      round(px / total * 100, 2),
        }
        for label, px in counts.items()
    }


# ─────────────────────────────────────────────
# District ranking  (NEW: auto-update from results)
# ─────────────────────────────────────────────

def update_district_ranking(
    district: str,
    area_km2: float,
    ranking_path: str = "district_ranking.csv",
) -> "pd.DataFrame":
    """
    Upsert a district's growth figure in the ranking CSV.

    If the district already exists the entry is updated with the
    new area only if it is larger (keeps the peak observed value).
    If it doesn't exist it is appended.

    Args:
        district:     name of the district / region label
        area_km2:     changed area from current analysis run
        ranking_path: path to the CSV file

    Returns:
        Updated DataFrame (already saved to disk).
    """
    import pandas as pd
    import os

    if os.path.exists(ranking_path):
        df = pd.read_csv(ranking_path)
        # normalise column names
        df.columns = [c.strip() for c in df.columns]
        if "District" not in df.columns or "Growth_km2" not in df.columns:
            df = pd.DataFrame(columns=["District", "Growth_km2"])
    else:
        df = pd.DataFrame(columns=["District", "Growth_km2"])

    if district in df["District"].values:
        existing = float(df.loc[df["District"] == district, "Growth_km2"].iloc[0])
        df.loc[df["District"] == district, "Growth_km2"] = max(existing, area_km2)
    else:
        new_row = pd.DataFrame({"District": [district], "Growth_km2": [area_km2]})
        df = pd.concat([df, new_row], ignore_index=True)

    df = df.sort_values("Growth_km2", ascending=False).reset_index(drop=True)
    df["Rank"] = range(1, len(df) + 1)
    df.to_csv(ranking_path, index=False)
    return df


# ─────────────────────────────────────────────
# Infer district name from filename
# ─────────────────────────────────────────────

def infer_district(filename: str) -> str:
    """
    Best-effort district name from a TIF filename.
    Falls back to the cleaned filename stem.

    Examples:
        dha_lahore_after_2024.tif  → "DHA Lahore"
        orangi_before_2016.tif     → "Orangi"
        karachi_port_after.tif     → "Karachi Port"
    """
    import re
    stem = re.sub(r'(?i)(before|after|_\d{4}|\.tif.*)', '', filename)
    stem = stem.strip('_- ').replace('_', ' ').replace('-', ' ')
    return ' '.join(w.capitalize() for w in stem.split())


# ─────────────────────────────────────────────
# Forecast helper  (FIXED: uses real timestamps)
# ─────────────────────────────────────────────

def build_forecast(history_df: "pd.DataFrame", n_future: int = 3) -> "pd.DataFrame":
    """
    Linear forecast of changed_area_km2 over time.

    Args:
        history_df: DataFrame with columns 'timestamp' (parseable)
                    and 'changed_area_km2'.
        n_future:   how many future steps to project.

    Returns:
        DataFrame with columns 'date', 'area_km2', 'type'
        ('observed' or 'forecast').
    """
    import pandas as pd

    df = history_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Use days-since-first as numeric x
    t0 = df["timestamp"].iloc[0]
    df["days"] = (df["timestamp"] - t0).dt.total_seconds() / 86400

    x = df["days"].values
    y = df["changed_area_km2"].values

    coeffs = np.polyfit(x, y, 1)

    # Estimate step = median interval between runs
    if len(x) > 1:
        step = float(np.median(np.diff(x)))
    else:
        step = 30.0   # fallback: 30 days

    # Build output
    records = []
    for i, row in df.iterrows():
        records.append({
            "date":     row["timestamp"],
            "area_km2": row["changed_area_km2"],
            "type":     "observed",
        })

    last_day  = x[-1]
    last_date = df["timestamp"].iloc[-1]
    for i in range(1, n_future + 1):
        future_day  = last_day  + step * i
        future_date = last_date + pd.Timedelta(days=step * i)
        records.append({
            "date":     future_date,
            "area_km2": float(np.polyval(coeffs, future_day)),
            "type":     "forecast",
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# NDBI proxy (no IR band → luminance-based)
# ─────────────────────────────────────────────

def compute_ndbi_proxy(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """
    Proxy for built-up change using luminance.
    Returns normalised float32 difference [0, 1].
    """
    lum_b = 0.299 * before[:, :, 0] + 0.587 * before[:, :, 1] + 0.114 * before[:, :, 2]
    lum_a = 0.299 * after[:, :, 0]  + 0.587 * after[:, :, 1]  + 0.114 * after[:, :, 2]
    diff  = lum_a.astype(np.float32) - lum_b.astype(np.float32)
    diff  = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)
    return diff.astype(np.float32)


# ─────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────

def overlay_change_on_image(
    image: np.ndarray,
    change_map: np.ndarray,
    color: tuple = (255, 60, 60),
    alpha: float = 0.55,
) -> np.ndarray:
    """
    Overlay the change mask on the after-image in red.
    Draws contour outlines for clarity.
    """
    img     = image.copy().astype(np.float32)
    mask    = change_map > 0
    overlay = img.copy()
    overlay[mask] = np.array(color, dtype=np.float32)

    result       = img.copy()
    result[mask] = (1 - alpha) * img[mask] + alpha * overlay[mask]

    contours, _ = cv2.findContours(
        change_map.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    result_u8 = np.clip(result, 0, 255).astype(np.uint8)
    cv2.drawContours(result_u8, contours, -1, color, 1)
    return result_u8


def create_before_after_comparison(
    before: np.ndarray,
    after: np.ndarray,
    change_map: np.ndarray,
) -> np.ndarray:
    """Side-by-side: Before | After | Change overlay."""
    H, W    = before.shape[:2]
    after_r = cv2.resize(after, (W, H))
    ovl     = overlay_change_on_image(after_r, change_map)
    div     = np.full((H, 3, 3), 40, dtype=np.uint8)
    return np.concatenate([before, div, after_r, div, ovl], axis=1)

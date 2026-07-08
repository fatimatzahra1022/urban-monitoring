import streamlit as st
import numpy as np
import cv2
import os
import sys
import io
import json
import glob
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

# ─────────────────────────────────────────────
# PATH
# ─────────────────────────────────────────────

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Urban Expansion Monitor",
    page_icon="🛰️",
    layout="wide",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.6rem; }
[data-testid="stMetricLabel"] { font-size: 0.8rem; color: #6b7280; }
.stTabs [data-baseweb="tab"] { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# IMAGE LOADERS  (bytes-based — no double-read)
# ─────────────────────────────────────────────

def load_rgb_from_bytes(file_bytes: bytes, filename: str) -> np.ndarray:
    """Load any supported image from bytes → RGB uint8."""
    import rasterio

    if filename.lower().endswith((".tif", ".tiff")):
        with rasterio.open(io.BytesIO(file_bytes)) as src:
            n_bands = src.count
            if n_bands >= 3:
                img = src.read([1, 2, 3]).astype(np.float32)
            else:
                band = src.read(1).astype(np.float32)
                img  = np.stack([band, band, band], axis=0)
        img = np.transpose(img, (1, 2, 0))
        out = np.zeros_like(img)
        for c in range(3):
            p2, p98 = np.percentile(img[:, :, c], (2, 98))
            out[:, :, c] = np.clip(
                (img[:, :, c] - p2) / (p98 - p2 + 1e-6), 0, 1
            )
        return (out * 255).astype(np.uint8)

    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_multispectral_bands(file_bytes: bytes) -> tuple:
    """
    Load R, G, B, NIR bands from a multispectral TIF.
    Returns (red, green, blue, nir) float32 arrays,
    or (None, None, None, None) if < 4 bands.
    """
    import rasterio

    with rasterio.open(io.BytesIO(file_bytes)) as src:
        if src.count < 4:
            return None, None, None, None
        bands = src.read([1, 2, 3, 4]).astype(np.float32)

    return bands[0], bands[1], bands[2], bands[3]


# ─────────────────────────────────────────────
# IMPORTS FROM PROJECT MODULES
# ─────────────────────────────────────────────

from model.inference import load_model, predict_change_map, MODEL_AVAILABLE

from utils.analysis import (
    compute_statistics,
    compute_growth_direction,
    compute_hotspot_density,
    compute_connected_components,
    compute_ndvi,
    classify_land_source,
    update_district_ranking,
    infer_district,
    build_forecast,
    overlay_change_on_image,
)

from utils.report import generate_pdf_report, REPORTLAB_AVAILABLE

# ─────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────

st.title("🛰️ Urban Expansion Monitor")
st.markdown(
    "Detect urban growth between two satellite images using "
    "a fine-tuned **ChangeFormer** model."
)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

st.sidebar.header("Settings")

checkpoint_path = st.sidebar.text_input(
    "Model Checkpoint",
    value="checkpoints/best_ckpt.pt",
)

threshold = st.sidebar.slider(
    "Confidence Threshold", 0.10, 0.90, 0.50, 0.05,
    help="Lower = more change detected; higher = more conservative."
)

min_patch_size = st.sidebar.slider(
    "Minimum Cluster Size (px)", 10, 500, 100,
    help="Remove isolated blobs smaller than this many pixels."
)

pixel_size = st.sidebar.number_input(
    "Pixel Size (metres)", value=10.0, min_value=0.1,
    help="Ground sampling distance. Sentinel-2 = 10 m, Landsat = 30 m."
)

st.sidebar.divider()
st.sidebar.subheader("Region Label")
region_label = st.sidebar.text_input(
    "District / Area Name",
    value="",
    placeholder="e.g. DHA Lahore, Orangi …",
    help="Name saved to the district ranking after each run.",
)

year_before = st.sidebar.number_input("Before Year", value=2016, step=1)
year_after  = st.sidebar.number_input("After Year",  value=2024, step=1)

# ─────────────────────────────────────────────
# MODEL LOAD
# ─────────────────────────────────────────────

@st.cache_resource
def get_model(path: str):
    if not os.path.exists(path):
        return None
    return load_model(path)
model = get_model(checkpoint_path)

if model is None:
    st.sidebar.warning("No checkpoint found — running in demo mode.")
else:
    st.sidebar.success("Model loaded.")

# ─────────────────────────────────────────────
# FILE UPLOADS
# ─────────────────────────────────────────────

col1, col2 = st.columns(2)
with col1:
    before_file = st.file_uploader(
        "📷 Before Image", type=["png", "jpg", "jpeg", "tif", "tiff"]
    )
with col2:
    after_file = st.file_uploader(
        "📷 After Image",  type=["png", "jpg", "jpeg", "tif", "tiff"]
    )

run = st.button("Run Detection", type="primary", use_container_width=True)

# ─────────────────────────────────────────────
# MAIN PROCESSING
# ─────────────────────────────────────────────

if run:
    if before_file is None or after_file is None:
        st.error("Please upload both a Before and After image.")
        st.stop()

    # ── Read files ONCE into bytes ────────────────────────────────────
    before_bytes = before_file.read()
    after_bytes  = after_file.read()

    with st.spinner("Loading images…"):
        before = load_rgb_from_bytes(before_bytes, before_file.name)
        after  = load_rgb_from_bytes(after_bytes,  after_file.name)

    # ── Multispectral bands (NIR) — only if TIF with 4+ bands ─────────
    red = green = blue = nir = None
    red_after = green_after = blue_after = nir_after = None
    if before_file.name.lower().endswith((".tif", ".tiff")):
        red, green, blue, nir = load_multispectral_bands(before_bytes)

    if after_file.name.lower().endswith((".tif", ".tiff")):
        red_after, green_after, blue_after, nir_after = load_multispectral_bands(after_bytes)

    # ── Inference ─────────────────────────────────────────────────────
    with st.spinner("Running ChangeFormer inference…"):
        change_map = predict_change_map(
            model, before, after,
            threshold=threshold,
            min_patch_size=min_patch_size,
        )

    # ── Analysis ──────────────────────────────────────────────────────
    stats      = compute_statistics(change_map, pixel_size)
    directions = compute_growth_direction(change_map)
    hotspot    = compute_hotspot_density(change_map)
    components = compute_connected_components(
        change_map, min_patch_size, pixel_size_m=pixel_size
    )
    overlay = overlay_change_on_image(after, change_map)

    # ── Infer district label ───────────────────────────────────────────
    district = (
        region_label.strip()
        if region_label.strip()
        else infer_district(before_file.name)
    )

    # ── Save analysis record ───────────────────────────────────────────
    os.makedirs("results", exist_ok=True)
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rec = {
        "timestamp":       ts,
        "district":        district,
        "before_image":    before_file.name,
        "after_image":     after_file.name,
        "year_before":     int(year_before),
        "year_after":      int(year_after),
        "changed_area_km2": float(stats["changed_area_km2"]),
        "change_pct":       float(stats["change_pct"]),
        "n_clusters":       int(components["n_clusters"]),
        "pixel_size_m":     float(pixel_size),
        "primary_direction": max(directions, key=directions.get),
    }
    json_path = datetime.now().strftime("results/analysis_%Y%m%d_%H%M%S.json")
    with open(json_path, "w") as f:
        json.dump(rec, f, indent=4)

    # ── AUTO-UPDATE district ranking ───────────────────────────────────
    district_df = update_district_ranking(
        district,
        stats["changed_area_km2"],
        ranking_path="district_ranking.csv",
    )

    # ─────────────────────────────────────────────
    # KPI ROW
    # ─────────────────────────────────────────────

    st.success("Analysis complete.")
    st.divider()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Changed Area (km²)", f"{stats['changed_area_km2']:.3f}")
    k2.metric("Change %",           f"{stats['change_pct']:.2f}%")
    k3.metric("Growth Clusters",    components["n_clusters"])
    k4.metric("Primary Direction",  max(directions, key=directions.get))

    st.divider()

    # ─────────────────────────────────────────────
    # RISK BADGE
    # ─────────────────────────────────────────────

    pct = stats["change_pct"]
    if pct < 0.5:
        risk, risk_color = "LOW",      "🟢"
    elif pct < 2.0:
        risk, risk_color = "MODERATE", "🟡"
    elif pct < 5.0:
        risk, risk_color = "HIGH",     "🟠"
    else:
        risk, risk_color = "CRITICAL", "🔴"

    st.info(f"{risk_color} **Urban Expansion Risk Level: {risk}**  —  "
            f"{pct:.2f}% of scene changed between {year_before} and {year_after}.")

    # ─────────────────────────────────────────────
    # TABS
    # ─────────────────────────────────────────────

    tabs = st.tabs([
        "Overlay",
        "Change Map",
        "Hotspots",
        "Forecast",
        "Districts",
        "Land Source",
        "Direction",
        "Report",
    ])

    # ── Tab 1 : Overlay ───────────────────────────────────────────────
    with tabs[0]:
        st.image(overlay, caption="Urban Expansion Overlay (red = changed)", use_column_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.image(before, caption=f"Before ({year_before})", use_column_width=True)
        with c2:
            st.image(after,  caption=f"After ({year_after})",   use_column_width=True)

    # ── Tab 2 : Change Map ────────────────────────────────────────────
    with tabs[1]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        axes[0].imshow(change_map, cmap="gray")
        axes[0].set_title("Binary Change Map")
        axes[0].axis("off")

        # Probability map not stored separately — show as overlay
        axes[1].imshow(overlay)
        axes[1].set_title("Change Overlay")
        axes[1].axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            f"White pixels = changed  ·  "
            f"{stats['changed_px']:,} changed px out of {stats['total_px']:,} total  ·  "
            f"Total scene: {stats['total_area_km2']:.2f} km²"
        )

    # ── Tab 3 : Hotspots ─────────────────────────────────────────────
    with tabs[2]:
        st.subheader("Infrastructure Pressure Zones")

        hotspot_max   = hotspot.max()
        pressure_map  = np.zeros_like(hotspot, dtype=np.uint8)
        pressure_map[hotspot > hotspot_max * 0.30] = 1
        pressure_map[hotspot > hotspot_max * 0.60] = 2
        pressure_map[hotspot > hotspot_max * 0.80] = 3

        total_pressure = int(np.sum(pressure_map > 0))

        if total_pressure > 0:
            low_pct    = round(np.sum(pressure_map == 1) / total_pressure * 100, 1)
            medium_pct = round(np.sum(pressure_map == 2) / total_pressure * 100, 1)
            high_pct   = round(np.sum(pressure_map == 3) / total_pressure * 100, 1)
        else:
            low_pct = medium_pct = high_pct = 0.0

        pc1, pc2, pc3 = st.columns(3)
        pc1.metric("🟢 Low Pressure",    f"{low_pct}%")
        pc2.metric("🟡 Medium Pressure", f"{medium_pct}%")
        pc3.metric("🔴 High Pressure",   f"{high_pct}%")

        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        axes[0].imshow(hotspot, cmap="hot")
        axes[0].set_title("Hotspot Density")
        axes[0].axis("off")
        plt.colorbar(axes[0].images[0], ax=axes[0], fraction=0.03)

        im = axes[1].imshow(pressure_map, cmap="RdYlGn_r", vmin=0, vmax=3)
        axes[1].set_title("Pressure Zones (0=none 1=low 2=med 3=high)")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.03)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        high_count   = int(np.sum(pressure_map == 3))
        medium_count = int(np.sum(pressure_map == 2))
        if high_count > medium_count:
            st.warning(
                "High infrastructure pressure detected. Rapid urban expansion "
                "may require immediate planning intervention."
            )
        else:
            st.success("Infrastructure pressure is manageable.")

    # ── Tab 5 : Forecast ─────────────────────────────────────────────
    with tabs[3]:
        st.subheader("Urban Growth Forecast")
        files = sorted(glob.glob("results/*.json"))

        if len(files) >= 2:
            history = [json.load(open(fp)) for fp in files]
            hist_df = pd.DataFrame(history)

            forecast_df = build_forecast(hist_df, n_future=3)

            # Split for colouring
            obs  = forecast_df[forecast_df["type"] == "observed"]
            fcast= forecast_df[forecast_df["type"] == "forecast"]

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(obs["date"],   obs["area_km2"],   "o-",  label="Observed",  color="#00e5ff")
            ax.plot(fcast["date"], fcast["area_km2"], "s--", label="Forecast",  color="#ff4757")
            ax.axvline(obs["date"].iloc[-1], color="gray", linestyle=":", linewidth=1)
            ax.set_ylabel("Changed Area (km²)")
            ax.set_xlabel("Date")
            ax.set_title("Urban Expansion Trend & Forecast")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            projected = fcast["area_km2"].iloc[-1]
            st.success(
                f"Projected changed area after {len(fcast)} future intervals: "
                f"**{projected:.3f} km²**"
            )
            st.caption(
                "Forecast uses a linear trend fitted to observed run timestamps. "
                "Future interval spacing = median gap between past runs."
            )
        else:
            st.info("Run at least 2 analyses to generate a forecast.")

    # ── Tab 6 : District Intelligence ────────────────────────────────
    with tabs[4]:
        st.subheader("District Intelligence")
        st.caption(
            f"Current run registered as: **{district}** · "
            f"{stats['changed_area_km2']:.3f} km²  —  "
            "ranking auto-updated."
        )

        if os.path.exists("district_ranking.csv"):
            d_df = pd.read_csv("district_ranking.csv")
            d_df = d_df.sort_values("Growth_km2", ascending=False).reset_index(drop=True)
            d_df["Rank"] = range(1, len(d_df) + 1)

            st.dataframe(d_df, use_container_width=True)

            fig, ax = plt.subplots(figsize=(10, max(3, len(d_df) * 0.5)))
            ax.barh(d_df["District"][::-1], d_df["Growth_km2"][::-1], color="#00e5ff")
            ax.set_xlabel("Growth (km²)")
            ax.set_title("District Urban Expansion Ranking")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            top = d_df.iloc[0]
            st.success(
                f" Highest Growth District: **{top['District']}** "
                f"({top['Growth_km2']:.3f} km²)"
            )
            if len(d_df) > 1:
                gap = top["Growth_km2"] - d_df.iloc[1]["Growth_km2"]
                st.metric("Lead Over 2nd Place", f"{gap:.3f} km²")
        else:
            st.warning("district_ranking.csv not found.")

    # ── Tab 7 : Land Source Analysis ─────────────────────────────────
    with tabs[5]:
        st.subheader("Land Source Analysis")

        if nir is None or red is None:
            st.warning(
                "Land Source Analysis requires a **multispectral GeoTIFF** "
                "with at least 4 bands (R, G, B, NIR).  \n"
                "The uploaded before-image has fewer than 4 bands — "
                "upload a Sentinel-2 or similar multispectral TIF to use this tab."
            )
        else:
            ndvi_map = compute_ndvi(red, nir)
            land     = classify_land_source(ndvi_map, change_map, pixel_size)

            labels = list(land.keys())
            areas  = [land[l]["area_km2"]  for l in labels]
            pcts   = [land[l]["pct"]       for l in labels]

            # Metrics row
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric(labels[0], f"{areas[0]:.3f} km²", f"{pcts[0]:.1f}%")
            lc2.metric(labels[1], f"{areas[1]:.3f} km²", f"{pcts[1]:.1f}%")
            lc3.metric(labels[2], f"{areas[2]:.3f} km²", f"{pcts[2]:.1f}%")

            green_pct = pcts[0] + pcts[1]
            st.metric(
                "Green Land Converted to Urban",
                f"{green_pct:.1f}%",
                help="Sum of agricultural and vegetation categories."
            )

            land_df = pd.DataFrame({
                "Land Type": labels,
                "Area km²":  [round(a, 4) for a in areas],
                "Percent %": [round(p, 2) for p in pcts],
            })
            st.dataframe(land_df, use_container_width=True)

            # NDVI distribution chart
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            axes[0].bar(labels, areas, color=["#4ade80", "#86efac", "#f87171"])
            axes[0].set_ylabel("Area (km²)")
            axes[0].set_title("Changed Area by Land Type")
            axes[0].tick_params(axis="x", rotation=15)

            changed_ndvi = ndvi_map[change_map > 0]
            axes[1].hist(changed_ndvi, bins=50, color="#00e5ff", edgecolor="none")
            axes[1].axvline(0.10, color="orange", linestyle="--", label="0.10 threshold")
            axes[1].axvline(0.30, color="green",  linestyle="--", label="0.30 threshold")
            axes[1].set_xlabel("NDVI")
            axes[1].set_ylabel("Pixel count")
            axes[1].set_title("NDVI Distribution of Changed Pixels")
            axes[1].legend()

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # NDVI map
            fig2, ax2 = plt.subplots(figsize=(8, 8))
            im2 = ax2.imshow(ndvi_map, cmap="RdYlGn", vmin=-0.5, vmax=0.8)
            plt.colorbar(im2, ax=ax2, fraction=0.03, label="NDVI")
            ax2.set_title("NDVI Map (before image)")
            ax2.axis("off")
            st.pyplot(fig2)
            plt.close(fig2)

            dominant = max(land, key=lambda k: land[k]["area_km2"])
            st.success(
                f"Approximately **{land[dominant]['pct']:.1f}%** of detected urban expansion "
                f"occurred on **{dominant}** land."
            )

    # ── Tab 8 : Direction Analysis ────────────────────────────────────
    with tabs[6]:
        st.subheader("Growth Direction Analysis")

        sorted_dirs = sorted(directions.items(), key=lambda x: x[1], reverse=True)
        highest_dir, highest_val = sorted_dirs[0]
        second_dir,  second_val  = sorted_dirs[1]

        dc1, dc2 = st.columns(2)
        dc1.metric("Primary Growth Zone",   highest_dir, f"{highest_val:.1f}%")
        dc2.metric("Secondary Growth Zone", second_dir,  f"{second_val:.1f}%")

        # Polar / compass bar chart
        dir_order = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        vals      = [directions.get(d, 0.0) for d in dir_order]
        angles    = np.linspace(0, 2 * np.pi, len(dir_order), endpoint=False)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                                 subplot_kw={"polar": False})

        # Left: standard bar
        axes[0].bar(dir_order, vals, color="#00e5ff", edgecolor="#1f2937")
        axes[0].set_ylabel("% of Change Pixels")
        axes[0].set_title("Change Distribution by Compass Direction")
        for i, v in enumerate(vals):
            axes[0].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)

        # Right: polar compass
        fig_polar, ax_polar = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(5, 5))
        ax_polar.set_theta_zero_location("N")
        ax_polar.set_theta_direction(-1)
        width = 2 * np.pi / len(dir_order)
        bars  = ax_polar.bar(angles, vals, width=width * 0.85,
                             color="#00e5ff", alpha=0.85, edgecolor="#0a0e1a")
        ax_polar.set_xticks(angles)
        ax_polar.set_xticklabels(dir_order)
        ax_polar.set_title("Compass Rose", pad=15)

        axes[1].axis("off")   # placeholder so layout works
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.pyplot(fig_polar)
        plt.close(fig_polar)

        dir_df = pd.DataFrame({
            "Direction":     dir_order,
            "Change %":      [round(directions.get(d, 0.0), 2) for d in dir_order],
            "Area km²":      [
                round(directions.get(d, 0.0) / 100 * stats["changed_area_km2"], 4)
                for d in dir_order
            ],
        }).sort_values("Change %", ascending=False)
        st.dataframe(dir_df, use_container_width=True)

        # Planning recommendation
        st.subheader("Planning Recommendation")
        corridor_map = {
            frozenset(["N", "NE", "NW"]): (
                "northern",
                "Prioritise road, water, and utility expansion in northern districts."
            ),
            frozenset(["S", "SE", "SW"]): (
                "southern",
                "Focus transport and service capacity in southern districts."
            ),
            frozenset(["E", "NE", "SE"]): (
                "eastern",
                "Monitor residential and commercial expansion eastward."
            ),
            frozenset(["W", "NW", "SW"]): (
                "western",
                "Evaluate transportation and utility capacity in western sectors."
            ),
        }
        recommendation = None
        for dirs, (corridor, msg) in corridor_map.items():
            if highest_dir in dirs:
                recommendation = msg
                break
        if recommendation:
            st.success(
                f"Urban expansion is concentrated in the **{corridor} corridor**. "
                f"{recommendation}"
            )
        else:
            st.info(
                f"Growth is primarily directed **{highest_dir}** "
                f"({highest_val:.1f}% of change pixels)."
            )

    # ── Tab 9 : PDF Report ────────────────────────────────────────────
    with tabs[7]:
        st.subheader("Generate PDF Report")

        if not REPORTLAB_AVAILABLE:
            st.warning(
                "ReportLab is not installed. "
                "Run `pip install reportlab` and restart to enable PDF export."
            )
        else:
            rpt_author = st.text_input("Author / Organisation", value="Urban Expansion Monitor")

            if st.button("Generate Report"):
                with st.spinner("Building PDF…"):
                    pdf_bytes = generate_pdf_report(
                        region      = district,
                        year_before = int(year_before),
                        year_after  = int(year_after),
                        before_img  = before,
                        after_img   = after,
                        change_map  = change_map,
                        overlay_img = overlay,
                        hotspot_img = hotspot,
                        stats       = stats,
                        components  = components,
                        directions  = directions,
                        pixel_size  = pixel_size,
                        author      = rpt_author,
                    )

                st.download_button(
                    label     = "⬇Download PDF Report",
                    data      = pdf_bytes,
                    file_name = f"urban_expansion_{district.replace(' ', '_')}_{year_before}_{year_after}.pdf",
                    mime      = "application/pdf",
                )

    # ─────────────────────────────────────────────
    # RAW STATS EXPANDER
    # ─────────────────────────────────────────────

    with st.expander("Raw Statistics"):
        st.json({**stats, **{"components": components, "directions": directions}})


"""
PDF Report Generator for Urban Expansion Monitor.
Uses ReportLab to generate a professional analysis report.
"""

import io
import numpy as np
from datetime import datetime
from PIL import Image as PILImage
from reportlab.lib import colors

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        Image as RLImage, HRFlowable, PageBreak
    )
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ─────────────────────────────────────────────
# Color theme
# ─────────────────────────────────────────────

DARK_BG   = colors.HexColor("#0a0e1a")
SURFACE   = colors.HexColor("#111827")
ACCENT    = colors.HexColor("#00e5ff")
ACCENT2   = colors.HexColor("#ff4757")
TEXT      = colors.HexColor("#e2e8f0")
MUTED     = colors.HexColor("#6b7280")
BORDER    = colors.HexColor("#1f2937")
WHITE     = colors.white


# ─────────────────────────────────────────────
# Helpers: numpy → ReportLab image
# ─────────────────────────────────────────────

def np_to_rl_image(arr: np.ndarray, width_cm: float = 8.0) -> RLImage:
    """Convert numpy RGB array to ReportLab Image."""
    buf = io.BytesIO()
    pil = PILImage.fromarray(arr.astype(np.uint8))
    pil.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=width_cm * cm, height=width_cm * cm * arr.shape[0] / arr.shape[1])


def hotspot_to_rl_image(hotspot: np.ndarray, width_cm: float = 8.0) -> RLImage:
    """Render hotspot density map as ReportLab Image."""
    fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0a0e1a")
    ax.set_facecolor("#0a0e1a")
    ax.imshow(hotspot, cmap="hot", vmin=0, vmax=1)
    ax.axis("off")
    plt.tight_layout(pad=0)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#0a0e1a")
    plt.close(fig)
    buf.seek(0)

    return RLImage(buf, width=width_cm * cm, height=width_cm * cm)


# ─────────────────────────────────────────────
# Main report function
# ─────────────────────────────────────────────

def generate_pdf_report(
    region: str,
    year_before: int,
    year_after: int,
    before_img: np.ndarray,
    after_img: np.ndarray,
    change_map: np.ndarray,
    overlay_img: np.ndarray,
    hotspot_img: np.ndarray,
    stats: dict,
    components: dict,
    directions: dict,
    pixel_size: float,
    title: str = None,
    author: str = "Urban Expansion Monitor",
) -> bytes:
    """
    Generate a full PDF report.
    Returns PDF as bytes.
    """

    if not REPORTLAB_AVAILABLE:
        return _fallback_report(region, year_before, year_after, stats)

    buf = io.BytesIO()
    years = year_after - year_before

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2*cm,
        rightMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Normal"],
        fontSize=22,
        textColor=WHITE,
        fontName="Helvetica-Bold",
        spaceAfter=6,
        leading=26,
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=MUTED,
        fontName="Helvetica",
        spaceAfter=4,
        leading=14,
    )

    section_style = ParagraphStyle(
        "Section",
        parent=styles["Normal"],
        fontSize=8,
        textColor=ACCENT,
        fontName="Helvetica-Bold",
        spaceBefore=16,
        spaceAfter=6,
        leading=12,
        textTransform="uppercase",
        letterSpacing=2,
    )

    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9,
        textColor=TEXT,
        fontName="Helvetica",
        spaceAfter=4,
        leading=14,
    )

    metric_label_style = ParagraphStyle(
        "MetricLabel",
        parent=styles["Normal"],
        fontSize=7,
        textColor=MUTED,
        fontName="Helvetica",
        leading=10,
    )

    metric_value_style = ParagraphStyle(
        "MetricValue",
        parent=styles["Normal"],
        fontSize=16,
        textColor=ACCENT,
        fontName="Helvetica-Bold",
        leading=20,
    )

    story = []

    # ── Cover header ────────────────────────

    report_title = title or f"Urban Expansion Analysis · {region} · {year_before}–{year_after}"
    generated_on = datetime.now().strftime("%d %B %Y, %H:%M")

    # Header block with dark background
    header_data = [[
        Paragraph(f"🛰️ {report_title}", title_style),
    ]]
    header_table = Table(header_data, colWidths=[17*cm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), DARK_BG),
        ("TOPPADDING",    (0,0), (-1,-1), 20),
        ("BOTTOMPADDING", (0,0), (-1,-1), 16),
        ("LEFTPADDING",   (0,0), (-1,-1), 16),
        ("RIGHTPADDING",  (0,0), (-1,-1), 16),
        ("ROUNDEDCORNERS", [8]),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.3*cm))

    meta_data = [[
        Paragraph(f"Prepared by: {author}", subtitle_style),
        Paragraph(f"Generated: {generated_on}", subtitle_style),
        Paragraph(f"Analysis period: {year_before} → {year_after}", subtitle_style),
        Paragraph(f"Pixel resolution: {pixel_size}m", subtitle_style),
    ]]
    meta_table = Table(meta_data, colWidths=[17*cm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), SURFACE),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), 16),
        ("RIGHTPADDING",  (0,0), (-1,-1), 16),
        ("LINEBELOW", (0,0), (-1,-1), 1, ACCENT),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.5*cm))

    # ── KPI metrics row ──────────────────────

    story.append(Paragraph("KEY METRICS", section_style))

    dominant_dir = max(directions, key=directions.get)
    rate = stats['changed_area_km2'] / max(years, 1)

    kpi_data = [
        [
            Paragraph("Changed Area", metric_label_style),
            Paragraph("Annual Rate", metric_label_style),
            Paragraph("Growth Clusters", metric_label_style),
            Paragraph("Primary Direction", metric_label_style),
        ],
        [
            Paragraph(f"{stats['changed_area_km2']:.3f} km²", metric_value_style),
            Paragraph(f"{rate:.4f} km²/yr", metric_value_style),
            Paragraph(str(components['n_clusters']), metric_value_style),
            Paragraph(dominant_dir, metric_value_style),
        ],
        [
            Paragraph(f"{stats['change_pct']:.2f}% of scene", metric_label_style),
            Paragraph(f"over {years} years", metric_label_style),
            Paragraph(f"avg {components['avg_size_km2']:.4f} km² each", metric_label_style),
            Paragraph(f"{directions[dominant_dir]:.1f}% of change", metric_label_style),
        ],
    ]

    kpi_table = Table(kpi_data, colWidths=[4.25*cm]*4)
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), SURFACE),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
        ("LEFTPADDING",   (0,0), (-1,-1), 12),
        ("RIGHTPADDING",  (0,0), (-1,-1), 12),
        ("LINEAFTER",     (0,0), (2,-1), 0.5, BORDER),
        ("LINEBELOW",     (0,0), (-1,0), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [SURFACE]),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 0.5*cm))

    # ── Image maps ───────────────────────────

    story.append(Paragraph("CHANGE MAPS", section_style))

    # Resize images for the report
    h_target = 300
    def resize_for_report(img):
        h, w = img.shape[:2]
        scale = h_target / h
        return cv2.resize(img, (int(w * scale), h_target))

    import cv2

    before_r  = resize_for_report(before_img)
    after_r   = resize_for_report(after_img)
    overlay_r = resize_for_report(overlay_img)

    maps_data = [[
        np_to_rl_image(before_r,  width_cm=5.2),
        np_to_rl_image(after_r,   width_cm=5.2),
        np_to_rl_image(overlay_r, width_cm=5.2),
    ],[
        Paragraph(f"Before ({year_before})", subtitle_style),
        Paragraph(f"After ({year_after})",   subtitle_style),
        Paragraph("Change Overlay",           subtitle_style),
    ]]

    maps_table = Table(maps_data, colWidths=[5.5*cm, 5.5*cm, 5.5*cm])
    maps_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), SURFACE),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), 4),
        ("RIGHTPADDING",  (0,0), (-1,-1), 4),
    ]))
    story.append(maps_table)
    story.append(Spacer(1, 0.4*cm))

    # ── Hotspot map ──────────────────────────

    story.append(Paragraph("EXPANSION HOTSPOT DENSITY", section_style))

    hs_rl = hotspot_to_rl_image(hotspot_img, width_cm=14)
    hs_data = [[hs_rl]]
    hs_table = Table(hs_data, colWidths=[15*cm])
    hs_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), SURFACE),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(hs_table)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(
        "Brighter areas indicate higher spatial concentration of urban change. "
        "These zones represent frontlines of expansion where infrastructure pressure is highest.",
        body_style
    ))

    # ── Statistics table ─────────────────────

    story.append(Paragraph("DETAILED STATISTICS", section_style))

    stat_rows = [
        ["Metric", "Value"],
        ["Total Scene Area",        f"{stats['total_area_km2']:.2f} km²"],
        ["Changed Area",            f"{stats['changed_area_km2']:.4f} km²"],
        ["Unchanged Area",          f"{stats['unchanged_area_km2']:.2f} km²"],
        ["Change Percentage",       f"{stats['change_pct']:.2f}%"],
        ["Annual Expansion Rate",   f"{rate:.4f} km²/year"],
        ["Distinct Growth Clusters",str(components['n_clusters'])],
        ["Largest Cluster",         f"{components['max_size_km2']:.5f} km²"],
        ["Average Cluster Size",    f"{components['avg_size_km2']:.5f} km²"],
        ["Pixel Resolution",        f"{pixel_size}m × {pixel_size}m"],
        ["Primary Growth Direction",f"{dominant_dir} ({directions[dominant_dir]:.1f}%)"],
        ["Model",                   "ChangeFormer (LEVIR-CD pretrained, Pakistan fine-tuned)"],
    ]

    stat_table = Table(stat_rows, colWidths=[8*cm, 9*cm])
    stat_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), ACCENT),
        ("TEXTCOLOR",     (0,0), (-1,0), DARK_BG),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("BACKGROUND",    (0,1), (-1,-1), SURFACE),
        ("TEXTCOLOR",     (0,1), (-1,-1), TEXT),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [SURFACE, DARK_BG]),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 10),
        ("RIGHTPADDING",  (0,0), (-1,-1), 10),
        ("LINEBELOW",     (0,0), (-1,0), 1, ACCENT),
        ("GRID",          (0,1), (-1,-1), 0.3, BORDER),
    ]))
    story.append(stat_table)
    story.append(Spacer(1, 0.4*cm))

    # ── Direction table ──────────────────────

    story.append(Paragraph("GROWTH DIRECTION BREAKDOWN", section_style))

    sorted_dirs = sorted(directions.items(), key=lambda x: x[1], reverse=True)
    dir_rows = [["Direction", "% of Change", "Area (km²)"]]
    for d, pct in sorted_dirs:
        area = pct / 100 * stats['changed_area_km2']
        dir_rows.append([d, f"{pct:.1f}%", f"{area:.4f} km²"])

    dir_table = Table(dir_rows, colWidths=[5*cm, 5*cm, 7*cm])
    dir_table.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), ACCENT),
        ("TEXTCOLOR",     (0,0), (-1,0), DARK_BG),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("BACKGROUND",    (0,1), (-1,-1), SURFACE),
        ("TEXTCOLOR",     (0,1), (-1,-1), TEXT),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [SURFACE, DARK_BG]),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 10),
        ("RIGHTPADDING",  (0,0), (-1,-1), 10),
        ("GRID",          (0,1), (-1,-1), 0.3, BORDER),
        ("LINEBELOW",     (0,0), (-1,0), 1, ACCENT),
    ]))
    story.append(dir_table)
    story.append(Spacer(1, 0.5*cm))

    # ── Interpretation ───────────────────────

    story.append(Paragraph("INTERPRETATION & RECOMMENDATIONS", section_style))

    pct = stats['change_pct']
    if pct > 20:
        interp = (
            f"<b>HIGH EXPANSION RATE DETECTED.</b> {pct:.1f}% of the scene changed between "
            f"{year_before} and {year_after}. This rate indicates rapid, potentially unplanned "
            f"urbanization. Immediate infrastructure assessment is recommended — particularly "
            f"for water, sewage, roads, and electricity in the {dominant_dir} corridor where "
            f"{directions[dominant_dir]:.0f}% of growth is concentrated."
        )
    elif pct > 8:
        interp = (
            f"<b>MODERATE URBAN EXPANSION.</b> {pct:.1f}% change detected over {years} years "
            f"({rate:.4f} km²/year). Growth is significant and should be tracked. The primary "
            f"expansion direction is {dominant_dir}. Infrastructure capacity in this corridor "
            f"should be reviewed against the identified {components['n_clusters']} growth clusters."
        )
    else:
        interp = (
            f"<b>MEASURED GROWTH.</b> {pct:.1f}% change over {years} years is within typical "
            f"bounds for the region. Continued monitoring is recommended. The {dominant_dir} "
            f"direction shows the highest concentration of new development."
        )

    story.append(Paragraph(interp, body_style))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph(
        "This report was generated automatically using the Urban Expansion Monitor system. "
        "Change detection was performed using the ChangeFormer architecture pretrained on the "
        "LEVIR-CD dataset and fine-tuned on Pakistani urban satellite imagery (2016–2024). "
        "Results should be interpreted alongside ground truth verification for planning decisions.",
        subtitle_style
    ))

    # ── Build ────────────────────────────────

    doc.build(story)
    buf.seek(0)
    return buf.read()


def _fallback_report(region, year_before, year_after, stats) -> bytes:
    """Simple text fallback if ReportLab not available."""
    lines = [
        f"URBAN EXPANSION REPORT",
        f"Region: {region}",
        f"Period: {year_before} – {year_after}",
        f"Changed Area: {stats['changed_area_km2']:.3f} km²",
        f"Change %: {stats['change_pct']:.2f}%",
        f"Generated: {datetime.now().strftime('%d %B %Y')}",
    ]
    return "\n".join(lines).encode("utf-8")

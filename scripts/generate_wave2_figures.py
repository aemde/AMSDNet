#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI figures for AMSD-Net multi-cohort evaluation:
1. docs/ijies_v2_figures/fig1_amsdnet_m2_lite_architecture.png (English)
2. docs/ijies_v2_figures/fig1_amsdnet_m2_lite_architecture_id.png (Indonesian companion)
3. docs/ijies_v2_figures/fig2_four_datasets_generalization_barchart_en.png (English with SD error bars)
4. docs/four_datasets_generalization_barchart.png (Indonesian with SD error bars)
5. docs/ijies_v2_figures/fig_convergence_curves_4cohorts_id.png (100-epoch convergence curves from 60 history.csv)
6. docs/figure_qualitative_comparison_4cohorts.png (4-cohort qualitative RGB error maps + zoomed capillary detail)
7. docs/ijies_v2_figures/fig_protocol_training_inference_en.png & _id.png (Training & Evaluation protocol)
"""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / "docs" / "ijies_v2_figures"
ASSETS_DIR = FIG_DIR / "assets" / "qualitative_panels"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#EEF4FA", edgecolor="#1F4E78",
             title_color="#0F2C59", sub_color="#2C3E50", fontsize=9.5, sub_fontsize=8.0, lw=1.6):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_fontsize, color=sub_color, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#1F4E78", lw=1.6, style="-|>", ls="-", mscale=12, z=5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                        mutation_scale=mscale, shrinkA=0, shrinkB=0),
        zorder=z
    )


def _rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.2, ls="-", r=0.012, z=2):
    """Draws an exact-bounds rounded rectangle (zero extra FancyBboxPatch pad drift)."""
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(patch)
    return patch


def _poly_arrow(ax, pts, color="#1E293B", lw=1.5, ls="-", mscale=11, z=6):
    """Draws a crisp multi-segment orthogonal polyline ending with an arrowhead."""
    if len(pts) >= 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        if len(pts) > 2:
            ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round",
                    solid_joinstyle="round", zorder=z)
        x1, y1 = pts[-2]
        x2, y2 = pts[-1]
        draw_arrow(ax, x1, y1, x2, y2, color=color, lw=lw, ls=ls, mscale=mscale, z=z)


def _place_square_thumb(ax, img_arr, cx, cy, width_data, fig_aspect, border_color="#334155", lw=0.9, z=5):
    """Places a square image thumbnail with exact 1:1 visual aspect ratio on [0,1]x[0,1] axes."""
    h_data = width_data * fig_aspect
    x0, x1 = cx - width_data / 2, cx + width_data / 2
    y0, y1 = cy - h_data / 2, cy + h_data / 2
    ax.imshow(img_arr, extent=[x0, x1, y0, y1], aspect="auto", interpolation="bilinear", zorder=z)
    rect = Rectangle((x0, y0), width_data, h_data, fill=False, edgecolor=border_color, linewidth=lw, zorder=z + 1)
    ax.add_patch(rect)
    return x0, y0, width_data, h_data


def build_fig1_architecture(lang="en"):
    fig_w, fig_h = 12.2, 6.65
    fig_aspect = fig_w / fig_h
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    is_en = (lang == "en")
    out_path = FIG_DIR / ("fig1_amsdnet_m2_lite_architecture.png" if is_en else "fig1_amsdnet_m2_lite_architecture_id.png")

    # Load real anatomically matched DRIVE input & AMSD-Net prediction thumbnails
    drive_in = np.array(Image.open(ASSETS_DIR / "drive_input.png").convert("RGB"))
    drive_pred = np.array(Image.open(ASSETS_DIR / "drive_amsd_pred.png").convert("RGB"))

    # Palette (clean modern academic neutral + restrained semantic accents)
    C_INK = "#0F172A"
    C_SUB = "#334155"
    C_BORDER = "#475569"
    C_ENC = "#E2E8F0"
    C_BOT = "#CBD5E1"
    C_BAND = "#F1F5F9"
    C_FSF_FC = "#ECFDF5"
    C_FSF_EC = "#0F766E"
    C_GRM_FC = "#FFFBEB"
    C_GRM_EC = "#B45309"
    C_UP_FC = "#FFFFFF"
    C_TEAL = "#0F766E"
    C_AMBER = "#B45309"
    C_PURPLE = "#6D28D9"
    C_DASH = "#64748B"

    # 1. Top Title
    title_txt = (
        "AMSD-Net (AMSDNet.m2_lite(), Config M2 Lite — 10.62M Params / 40.51 MiB, No MHCA)"
        if is_en
        else "Arsitektur Kanonik AMSD-Net (AMSDNet.m2_lite(), M2 Lite — 10,62 Juta Parameter / 40,51 MiB)"
    )
    ax.text(0.5, 0.968, title_txt, ha="center", va="center", fontsize=12.2, fontweight="bold", color=C_INK)

    # 2. Column 1: Input & Multiscale Injection + Legend
    _rbox(ax, 0.008, 0.415, 0.146, 0.468, fc="#FFFFFF", ec=C_BORDER, lw=1.3, r=0.012, z=2)
    ax.text(0.081, 0.858, "Padded Fundus Input" if is_en else "Input Fundus (Pad)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.081, 0.826, "x (H × W × 3)", ha="center", va="center", fontsize=7.6, color=C_SUB, zorder=4)
    _place_square_thumb(ax, drive_in, cx=0.081, cy=0.706, width_data=0.106, fig_aspect=fig_aspect, border_color="#64748B", lw=0.9)
    inj_lbl = (
        "+ Multiscale Injection\n"
        "x → enc1, inj1, low1\n"
        "x2 (H/2) → inj2 (96)\n"
        "x4 (H/4) → inj3 (192)\n"
        "(Stage 4 b4: no inj)"
        if is_en else
        "+ Injeksi Multi-Skala\n"
        "x → enc1, inj1, low1\n"
        "x2 (H/2) → inj2 (96)\n"
        "x4 (H/4) → inj3 (192)\n"
        "(Tahap 4 b4: no inj)"
    )
    ax.text(0.081, 0.506, inj_lbl, ha="center", va="center", fontsize=6.7, color=C_INK, linespacing=1.35, zorder=4)

    # Legend card (bottom-left)
    _rbox(ax, 0.008, 0.155, 0.146, 0.235, fc="#F8FAFC", ec="#94A3B8", lw=1.1, r=0.010, z=2)
    ax.text(0.081, 0.368, "Legend" if is_en else "Legenda", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_INK, zorder=4)
    leg_items = [
        (0.328, C_INK, "-", "Forward data flow" if is_en else "Aliran data utama"),
        (0.283, C_TEAL, "-", "FSF cross-scale" if is_en else "Fusi lintas-skala"),
        (0.238, C_AMBER, "-", "Decoder guide (↑)" if is_en else "Guide dekoder (↑)"),
        (0.193, C_DASH, "--", "Deep sup. (train)" if is_en else "Deep sup. (latih)"),
    ]
    for ly, lc, lls, ltxt in leg_items:
        draw_arrow(ax, 0.016, ly, 0.044, ly, color=lc, lw=1.6, ls=lls, mscale=9, z=5)
        ax.text(0.050, ly, ltxt, ha="left", va="center", fontsize=6.6, color=C_INK, zorder=4)

    # 3. Column 2: ConvNeXt-Lite Encoder
    _rbox(ax, 0.180, 0.155, 0.144, 0.745, fc="#FFFFFF", ec=C_BORDER, lw=1.3, r=0.012, z=1)
    ax.text(0.252, 0.878, "Encoder", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.252, 0.848, "(ConvNeXt-Lite, 2.71M)" if is_en else "(ConvNeXt-Lite, 2,71M)",
            ha="center", va="center", fontsize=7.2, color=C_SUB, zorder=4)

    enc_y = [0.706, 0.528, 0.350, 0.172]
    enc_h = 0.116
    enc_boxes = [
        ("Stage 1 (d1)", "H × W | 96 ch\nenc1+skip+inj1 (d=1)", C_ENC),
        ("Stage 2 (d2)", "H/2 × W/2 | 192 ch\nConvNeXt+inj2 (d=1)", C_ENC),
        ("Stage 3 (d3)", "H/4 × W/4 | 384 ch\n2×ConvNeXt+inj3 (d=2)", C_ENC),
        ("Stage 4 (b4)", "H/8 × W/8 | 384 ch\nBottleneck (d=1, no inj)", C_BOT),
    ]
    for i, (et, es, efc) in enumerate(enc_boxes):
        _rbox(ax, 0.189, enc_y[i], 0.126, enc_h, fc=efc, ec=C_BORDER, lw=1.2, r=0.009, z=3)
        ax.text(0.252, enc_y[i] + enc_h * 0.74, et, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=C_INK, zorder=4)
        ax.text(0.252, enc_y[i] + enc_h * 0.32, es, ha="center", va="center",
                fontsize=6.5, color=C_SUB, linespacing=1.25, zorder=4)

    # Solid downward encoder arrows (2x2 Conv s=2)
    for i in range(3):
        draw_arrow(ax, 0.252, enc_y[i], 0.252, enc_y[i + 1] + enc_h, color=C_INK, lw=1.7, mscale=11, z=6)
        ax.text(0.258, (enc_y[i] + enc_y[i + 1] + enc_h) / 2, "s=2", ha="left", va="center",
                fontsize=6.3, color=C_SUB, fontweight="bold", zorder=6)

    # Input injection arrows (x -> Stage 1, x2 -> Stage 2, x4 -> Stage 3)
    draw_arrow(ax, 0.154, enc_y[0] + enc_h * 0.50, 0.189, enc_y[0] + enc_h * 0.50, color=C_INK, lw=1.5, mscale=10, z=6)
    ax.text(0.171, enc_y[0] + enc_h * 0.72, "x,\ninj1", ha="center", va="center", fontsize=6.1, color=C_INK, fontweight="bold", linespacing=1.05)
    draw_arrow(ax, 0.154, enc_y[1] + enc_h * 0.50, 0.189, enc_y[1] + enc_h * 0.50, color=C_INK, lw=1.5, mscale=10, z=6)
    ax.text(0.171, enc_y[1] + enc_h * 0.67, "x2", ha="center", va="center", fontsize=6.4, color=C_INK, fontweight="bold")
    _poly_arrow(ax, [(0.154, 0.436), (0.168, 0.436), (0.168, enc_y[2] + enc_h * 0.50), (0.189, enc_y[2] + enc_h * 0.50)],
                color=C_INK, lw=1.5, mscale=10, z=6)
    ax.text(0.168, enc_y[2] + enc_h * 0.88, "x4", ha="center", va="center", fontsize=6.4, color=C_INK, fontweight="bold")

    # 4. Column 3: Pure-CNN Multi-Scale Decoder (FSF-Lite + GRM-Lite + up_k ResConv)
    dec_x0, dec_w = 0.376, 0.428
    _rbox(ax, dec_x0, 0.155, dec_w, 0.745, fc="#FFFFFF", ec="#475569", lw=1.2, ls="--", r=0.012, z=1)
    # Place 2-line decoder title centered to the right of low1(x) drop (x=0.493), cleanly inside dashed border (x=0.804)
    dec_hdr_1 = "Pure-CNN Multi-Scale Decoder" if is_en else "Dekoder Multi-Skala Konvolusi Murni"
    dec_hdr_2 = "(FSF-Lite + GRM-Lite, No MHCA — 7.91M)" if is_en else "(FSF-Lite + GRM-Lite, Tanpa MHCA — 7,91M)"
    ax.text(0.652, 0.878, dec_hdr_1, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.652, 0.851, dec_hdr_2, ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=C_SUB, zorder=4)

    band_ys = [0.680, 0.460, 0.240]
    band_h = 0.148
    alpha_txt = "0.05" if is_en else "0,05"
    dec_specs = [
        ("D1 | Scale H", "3-Way FSF-Lite 1", "f1: 96 ch\n(d1, u2, low1)", "GRM-Lite 1", f"α = {alpha_txt}\nGuide: u2", "up1 ResConv", "u1: 48 ch\n(Scale H)"),
        ("D2 | Scale H/2", "3-Way FSF-Lite 2", "f2: 192 ch\n(d2, u3, d1)", "GRM-Lite 2", f"α = {alpha_txt}\nGuide: u3", "up2 ResConv", "u2: 96 ch\n(Scale H/2)"),
        ("D3 | Scale H/4", "3-Way FSF-Lite 3", "f3: 384 ch\n(d3, b4, d2)", "GRM-Lite 3", f"α = {alpha_txt}\nGuide: b4", "up3 ResConv", "u3: 192 ch\n(Scale H/4)"),
    ]

    fsf_x, fsf_w = 0.398, 0.122
    grm_x, grm_w = 0.546, 0.106
    up_x, up_w = 0.678, 0.112
    sub_h = 0.098

    for idx, (b_lbl, f_t, f_s, g_t, g_s, u_t, u_s) in enumerate(dec_specs):
        by = band_ys[idx]
        _rbox(ax, 0.388, by, 0.408, band_h, fc=C_BAND, ec="#94A3B8", lw=1.0, r=0.010, z=2)
        ax.text(0.398, by + band_h - 0.017, b_lbl, ha="left", va="center",
                fontsize=7.6, fontweight="bold", color=C_INK, zorder=4)
        sy = by + 0.013
        # FSF-Lite
        _rbox(ax, fsf_x, sy, fsf_w, sub_h, fc=C_FSF_FC, ec=C_FSF_EC, lw=1.3, r=0.008, z=3)
        ax.text(fsf_x + fsf_w / 2, sy + sub_h * 0.72, f_t, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#065F46", zorder=4)
        ax.text(fsf_x + fsf_w / 2, sy + sub_h * 0.28, f_s, ha="center", va="center",
                fontsize=6.7, color=C_SUB, linespacing=1.22, zorder=4)
        # GRM-Lite
        _rbox(ax, grm_x, sy, grm_w, sub_h, fc=C_GRM_FC, ec=C_GRM_EC, lw=1.3, r=0.008, z=3)
        ax.text(grm_x + grm_w / 2, sy + sub_h * 0.72, g_t, ha="center", va="center",
                fontsize=7.7, fontweight="bold", color="#92400E", zorder=4)
        ax.text(grm_x + grm_w / 2, sy + sub_h * 0.28, g_s, ha="center", va="center",
                fontsize=6.7, color=C_SUB, linespacing=1.22, zorder=4)
        # up_k ResConv
        _rbox(ax, up_x, sy, up_w, sub_h, fc=C_UP_FC, ec=C_BORDER, lw=1.3, r=0.008, z=3)
        ax.text(up_x + up_w / 2, sy + sub_h * 0.72, u_t, ha="center", va="center",
                fontsize=7.7, fontweight="bold", color=C_INK, zorder=4)
        ax.text(up_x + up_w / 2, sy + sub_h * 0.28, u_s, ha="center", va="center",
                fontsize=6.7, color=C_SUB, linespacing=1.22, zorder=4)
        # Internal stage forward arrows FSF -> GRM -> up_k
        cy = sy + sub_h / 2
        draw_arrow(ax, fsf_x + fsf_w, cy, grm_x, cy, color=C_INK, lw=1.5, mscale=10, z=6)
        draw_arrow(ax, grm_x + grm_w, cy, up_x, cy, color=C_INK, lw=1.5, mscale=10, z=6)

    # Top rail: Input x -> low1(48ch) -> top-right of FSF-Lite 1 (cleanly clears "D1 | Scale H" & Decoder header!)
    low_drop_x = fsf_x + fsf_w * 0.78
    _poly_arrow(ax, [(0.081, 0.883), (0.081, 0.916), (low_drop_x, 0.916), (low_drop_x, band_ys[0] + 0.013 + sub_h)],
                color=C_TEAL, lw=1.4, mscale=10, z=6)
    ax.text(0.252, 0.922, "low1(x): 3×3 Conv → 48ch", ha="center", va="bottom",
            fontsize=6.6, color=C_TEAL, fontweight="bold", zorder=6)

    # Encoder -> FSF horizontal skips (d1->FSF1, d2->FSF2, d3->FSF3)
    for idx, slbl in enumerate(["Skip d1", "Skip d2", "Skip d3"]):
        y_enc = enc_y[idx] + enc_h * 0.58
        y_fsf = band_ys[idx] + 0.013 + sub_h * 0.62
        _poly_arrow(ax, [(0.315, y_enc), (0.354, y_enc), (0.354, y_fsf), (fsf_x, y_fsf)],
                    color=C_INK, lw=1.5, mscale=10, z=6)
        ax.text(0.337, y_enc + 0.011, slbl, ha="center", va="bottom", fontsize=6.2, color=C_INK, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=7)

    # Encoder -> FSF cross-scale downward streams (d1 -> FSF2, d2 -> FSF3)
    draw_arrow(ax, 0.315, enc_y[0] + enc_h * 0.22, fsf_x, band_ys[1] + 0.013 + sub_h * 0.80,
               color=C_TEAL, lw=1.35, mscale=10, z=6)
    draw_arrow(ax, 0.315, enc_y[1] + enc_h * 0.22, fsf_x, band_ys[2] + 0.013 + sub_h * 0.80,
               color=C_TEAL, lw=1.35, mscale=10, z=6)

    # Bottleneck b4 -> bottom rail -> FSF-Lite 3 AND GRM-Lite 3 (Guide)
    b4_rail_y = 0.197
    ax.plot([0.315, grm_x + grm_w * 0.50], [b4_rail_y, b4_rail_y], color=C_PURPLE, lw=1.6, zorder=6)
    draw_arrow(ax, fsf_x + fsf_w * 0.50, b4_rail_y, fsf_x + fsf_w * 0.50, band_ys[2] + 0.013,
               color=C_PURPLE, lw=1.6, mscale=10, z=6)
    draw_arrow(ax, grm_x + grm_w * 0.50, b4_rail_y, grm_x + grm_w * 0.50, band_ys[2] + 0.013,
               color=C_PURPLE, lw=1.6, mscale=10, z=6)
    ax.text(0.350, b4_rail_y - 0.013, "b4 (H/8)", ha="center", va="top",
            fontsize=6.5, color=C_PURPLE, fontweight="bold")
    ax.text(0.530, b4_rail_y - 0.012, "b4 → FSF3 & Guide GRM3 (bilinear ↑)",
            ha="center", va="top", fontsize=6.4, color=C_PURPLE, fontweight="bold")

    # Decoder inter-band upward buses: up3 -> FSF2 & GRM2; up2 -> FSF1 & GRM1
    for lower_idx, upper_idx, ulbl in [(2, 1, "u3 (bilinear ↑)"), (1, 0, "u2 (bilinear ↑)")]:
        bus_y = (band_ys[lower_idx] + band_h + band_ys[upper_idx]) / 2.0
        ux_mid = up_x + up_w * 0.50
        y_start = band_ys[lower_idx] + 0.013 + sub_h
        y_end = band_ys[upper_idx] + 0.013
        ax.plot([ux_mid, ux_mid], [y_start, bus_y], color=C_AMBER, lw=1.6, zorder=6)
        ax.plot([fsf_x + fsf_w * 0.50, ux_mid], [bus_y, bus_y], color=C_AMBER, lw=1.6, zorder=6)
        draw_arrow(ax, fsf_x + fsf_w * 0.50, bus_y, fsf_x + fsf_w * 0.50, y_end, color=C_AMBER, lw=1.6, mscale=10, z=6)
        draw_arrow(ax, grm_x + grm_w * 0.50, bus_y, grm_x + grm_w * 0.50, y_end, color=C_AMBER, lw=1.6, mscale=10, z=6)
        ax.text(0.665, bus_y + 0.006, ulbl, ha="center", va="bottom",
                fontsize=6.3, color=C_AMBER, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=7)

    # 5. Column 4: Outputs (Primary Head + Auxiliary Deep Supervision Heads)
    out_x0, out_w = 0.830, 0.162
    _rbox(ax, out_x0, 0.155, out_w, 0.745, fc="#FFFFFF", ec=C_BORDER, lw=1.3, r=0.012, z=1)
    ax.text(out_x0 + out_w / 2, 0.878, "Outputs" if is_en else "Keluaran", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color=C_INK, zorder=4)

    # Primary head box (inference)
    _rbox(ax, 0.840, 0.558, 0.142, 0.296, fc="#F0FDF4", ec="#15803D", lw=1.3, r=0.010, z=2)
    ax.text(0.911, 0.832, "Primary Output (Infer.)" if is_en else "Output Utama (Uji)",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color="#14532D", zorder=4)
    _place_square_thumb(ax, drive_pred, cx=0.911, cy=0.716, width_data=0.098, fig_aspect=fig_aspect, border_color="#15803D", lw=1.0)
    ax.text(0.911, 0.593, "head1: 1×1 Conv (48→1)\nFinal mask, H×W (w=1.0)" if is_en else "head1: 1×1 Conv (48→1)\nMasker akhir, H×W (w=1,0)",
            ha="center", va="center", fontsize=6.5, color="#14532D", linespacing=1.24, zorder=4)

    # Auxiliary outputs box (training only)
    _rbox(ax, 0.840, 0.172, 0.142, 0.362, fc="#F8FAFC", ec="#64748B", lw=1.1, ls="--", r=0.010, z=2)
    ax.text(0.911, 0.511, "Auxiliary Outputs\n(Training Only)" if is_en else "Output Bantu\n(Pelatihan Saja)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_SUB, linespacing=1.18, zorder=4)
    # head2
    _rbox(ax, 0.849, 0.370, 0.124, 0.104, fc="#FFFFFF", ec="#64748B", lw=1.0, r=0.008, z=3)
    ax.text(0.911, 0.446, "head2 (Aux)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.911, 0.402, "Up H/2→H, 1×1\nw_ds = 0.4" if is_en else "Up H/2→H, 1×1\nw_ds = 0,4",
            ha="center", va="center", fontsize=6.6, color=C_SUB, linespacing=1.22, zorder=4)
    # head3
    _rbox(ax, 0.849, 0.244, 0.124, 0.104, fc="#FFFFFF", ec="#64748B", lw=1.0, r=0.008, z=3)
    ax.text(0.911, 0.320, "head3 (Aux)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.911, 0.276, "Up H/4→H, 1×1\nw_ds = 0.2" if is_en else "Up H/4→H, 1×1\nw_ds = 0,2",
            ha="center", va="center", fontsize=6.6, color=C_SUB, linespacing=1.22, zorder=4)
    ax.text(0.911, 0.205, "Loss: 0.5 BCE + 0.5 Dice\n(Omitted at inference)" if is_en else "Loss: 0,5 BCE + 0,5 Dice\n(Tidak dipakai saat uji)",
            ha="center", va="center", fontsize=6.3, color=C_SUB, linespacing=1.22, zorder=4)

    # Arrows Decoder -> Outputs
    y_u1 = band_ys[0] + 0.013 + sub_h * 0.50
    draw_arrow(ax, up_x + up_w, y_u1, 0.840, y_u1, color="#15803D", lw=1.8, mscale=11, z=6)
    y_u2 = band_ys[1] + 0.013 + sub_h * 0.50
    _poly_arrow(ax, [(up_x + up_w, y_u2), (0.818, y_u2), (0.818, 0.422), (0.849, 0.422)],
                color=C_DASH, lw=1.4, ls="--", mscale=10, z=6)
    y_u3 = band_ys[2] + 0.013 + sub_h * 0.50
    _poly_arrow(ax, [(up_x + up_w, y_u3), (0.818, y_u3), (0.818, 0.296), (0.849, 0.296)],
                color=C_DASH, lw=1.4, ls="--", mscale=10, z=6)

    # 6. Bottom 3 Concise Architectural & Ablation Pills (zero collision, zero overflow)
    pills = (
        [
            ("ConvNeXt-Lite Encoder (2.71M):",
             "7×7 DWConv, LayerNorm2d, depths [1,1,2,1], multiscale inj1–inj3 (Stages 1–3; Stage 4 b4 no inj)."),
            ("3-Way FSF-Lite & GRM-Lite (7.91M):",
             "FSF: 3× 1×1 Conv + bilinear align + 3×3 Conv.  GRM: Spatial gate + 3×3 DW-sep residual, Y = GELU(BN(B + 0.05·δ))."),
            ("M2 Lite & MHCA Ablation (10.62M):",
             "AMSDNet.m2_lite() (use_mhca=False; default=M3). Removing MHCA cuts T4 −87.2% (1,248→159.8 ms), DRIVE F1 0.8212 vs 0.8173 (p_t=0.0979, p_W=0.0840 ns)."),
        ]
        if is_en else
        [
            ("Encoder ConvNeXt-Lite (2,71M):",
             "DWConv 7×7, LayerNorm2d, depths [1,1,2,1], injeksi multi-skala inj1–inj3 (Tahap 1–3; Tahap 4 b4 tanpa injeksi)."),
            ("FSF-Lite 3-Arah & GRM-Lite (7,91M):",
             "FSF: 3× Conv 1×1 + bilinear + Conv 3×3.  GRM: Gerbang spasial + residu DW 3×3, Y = GELU(BN(B + 0,05·δ))."),
            ("M2 Lite & Ablasi MHCA (10,62M):",
             "AMSDNet.m2_lite() (use_mhca=False; default=M3). Hapus MHCA pangkas T4 −87,2% (1.248→159,8 ms), F1 DRIVE 0,8212 vs 0,8173 (p_t=0,0979, p_W=0,0840 ns)."),
        ]
    )
    pill_ys = [0.098, 0.056, 0.014]
    for (pt, pd), py in zip(pills, pill_ys):
        _rbox(ax, 0.008, py, 0.984, 0.036, fc="#F1F5F9", ec="#CBD5E1", lw=0.9, r=0.006, z=2)
        ax.text(0.018, py + 0.018, pt, ha="left", va="center",
                fontsize=6.9, fontweight="bold", color=C_INK, zorder=4)
        ax.text(0.268, py + 0.018, pd, ha="left", va="center",
                fontsize=6.6, color=C_SUB, zorder=4)

    plt.tight_layout(pad=0.12)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


def build_fig2_barchart(lang="en"):
    cohorts = ["STARE\n(n=5 seeds)", "CHASE_DB1\n(n=5 seeds)", "HRF\n(n=5 seeds)",
               "DRIVE\n(n=10 seeds)", "4-Cohort\nMacro Mean"]
    if lang == "id":
        cohorts = ["STARE\n(n=5 seed)", "CHASE_DB1\n(n=5 seed)", "HRF\n(n=5 seed)",
                   "DRIVE\n(n=10 seed)", "Rata-Rata Makro\n4 Dataset"]

    m2_means = [0.8357, 0.7992, 0.8003, 0.8212, 0.8141]
    m2_sds   = [0.0023, 0.0019, 0.0026, 0.0014, 0.0]

    fsg_means = [0.8336, 0.7963, 0.7990, 0.8237, 0.8132]
    fsg_sds   = [0.0034, 0.0016, 0.0008, 0.0022, 0.0]

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=300)
    x = np.arange(len(cohorts))
    width = 0.35

    lbl_m2 = "AMSD-Net (M2 Lite, 10.62M Params — Proposed)" if lang == "en" else "AMSD-Net (M2 Lite, 10,62M Parameter — Usulan)"
    lbl_fsg = "FSG-Net Benchmark (16.85M Params, FP32)" if lang == "en" else "FSG-Net Benchmark (16,85M Parameter, FP32)"

    rects1 = ax.bar(x - width / 2, m2_means, width, yerr=m2_sds, capsize=4,
                    label=lbl_m2, color="#1F618D", edgecolor="#0B2545", linewidth=1.0,
                    error_kw=dict(ecolor="#0B2545", lw=1.3, capthick=1.2))
    rects2 = ax.bar(x + width / 2, fsg_means, width, yerr=fsg_sds, capsize=4,
                    label=lbl_fsg, color="#E67E22", edgecolor="#7E5109", linewidth=1.0,
                    error_kw=dict(ecolor="#7E5109", lw=1.3, capthick=1.2))

    # Also plot M3 ablation point on DRIVE
    m3_x = x[3] - width / 2
    ax.errorbar([m3_x], [0.8173], yerr=[0.0060], fmt="D", color="#C0392B", markersize=6.5,
                capsize=4, elinewidth=1.2,
                label=("M3 (+MHCA, 12.17M): 0.8173±0.0060 on DRIVE" if lang == "en"
                       else "Varian Ablasi M3 (+MHCA, 12,17M): 0,8173±0,0060 pada DRIVE"))

    ax.set_ylim(0.780, 0.852)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Validation / Test F1-Score at Optimal Threshold (F1@tau* ± SD)" if lang == "en"
                  else "Skor F1 pada Ambang Optimal (F1@tau* ± SD)", fontsize=10, fontweight="bold")

    note_txt = (
        "Exploratory Pooled 2-Way (STARE + CHASE_DB1 + HRF, N=15 pairs): ΔF1@tau* = +0.0021 (12/15 wins, t=2.823, p_t=0.0135*, W=20, p_W=0.0215*)"
        if lang == "en" else
        "Analisis Gabungan Eksploratif 2-Arah (STARE + CHASE_DB1 + HRF, N=15): ΔF1@tau* = +0,0021 (12/15, p_t=0,0135*, p_W=0,0215*)"
    )
    if lang == "en":
        fig.suptitle(
            "Multi-Dataset Paired F1 Comparison Across Four Retinal Cohorts (60 Canonical Runs, Mean ± SD)",
            fontsize=11.0, fontweight="bold", y=0.985, color="#0B2545"
        )
    else:
        fig.suptitle(
            "Perbandingan F1-Score Lintas 4 Dataset Publik (60 Run Eksperimen Kanonik Berpasangan, Mean ± SD)",
            fontsize=11.0, fontweight="bold", y=0.985, color="#0B2545"
        )
    ax.set_title(note_txt, fontsize=8.1, color="#1B4F72", pad=8)

    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)

    # Annotate values
    deltas = ["+0.0020\n(4/5 wins)", "+0.0029*\n(5/5 wins, p=0.0161)", "+0.0013\n(3/5 wins)",
              "-0.0025\n(M2>M3: +0.0039, 7/10)", "+0.0010\n(Unweighted Mean)"]
    if lang == "id":
        deltas = ["+0,0020\n(4/5 seed)", "+0,0029*\n(5/5 seed, p=0,0161)", "+0,0013\n(3/5 seed)",
                  "-0,0025\n(M2>M3: +0,0039, 7/10)", "+0,0010\n(Rerata Tak-Berbobot)"]

    for i in range(len(cohorts)):
        v1 = m2_means[i]
        s1 = m2_sds[i]
        v2 = fsg_means[i]
        s2 = fsg_sds[i]
        lbl1 = f"{v1:.4f}\n±{s1:.4f}" if i < 4 else f"{v1:.4f}"
        lbl2 = f"{v2:.4f}\n±{s2:.4f}" if i < 4 else f"{v2:.4f}"
        ax.text(x[i] - width / 2, v1 + s1 + 0.0010, lbl1,
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0B2545")
        ax.text(x[i] + width / 2, v2 + s2 + 0.0010, lbl2,
                ha="center", va="bottom", fontsize=7.6, color="#7E5109")
        top_y = max(v1 + s1, v2 + s2) + (0.0072 if i < 4 else 0.0048)
        ax.text(x[i], min(top_y, 0.8465), deltas[i], ha="center", va="bottom",
                fontsize=7.3, fontweight="bold",
                color=("#117864" if i != 3 else "#1F618D"),
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8F9F9", edgecolor="#BDC3C7", lw=0.8))

    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    plt.tight_layout()

    if lang == "en":
        out_path = FIG_DIR / "fig2_four_datasets_generalization_barchart_en.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    else:
        out_path = REPO / "docs" / "four_datasets_generalization_barchart.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        # Also save in ijies_v2_figures
        fig.savefig(FIG_DIR / "fig2_four_datasets_generalization_barchart_id.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


def build_convergence_curves():
    """Plot 100-epoch validation F1 and training loss mean±SD across all 60 canonical history.csv files."""
    reg_path = REPO / "docs" / "benchmark_evidence" / "canonical_60runs_registry.csv"
    rows = list(csv.DictReader(open(reg_path, encoding="utf-8")))

    # Group by (dataset, variant)
    curves = {}
    for r in rows:
        ds = r["dataset"]
        mv = r["variant"]
        hpath = (REPO / r["manifest_relpath"]).parent / "history.csv"
        hrows = list(csv.DictReader(open(hpath, encoding="utf-8")))
        val_f1 = np.array([float(x.get("val_f1_05") or x.get("val_f1")) for x in hrows], dtype=float)
        tr_loss = np.array([float(x["train_loss"]) for x in hrows], dtype=float)
        curves.setdefault((ds, mv), {"val_f1": [], "train_loss": []})
        curves[(ds, mv)]["val_f1"].append(val_f1)
        curves[(ds, mv)]["train_loss"].append(tr_loss)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=300)
    ds_order = [
        ("DRIVE", "DRIVE (10 Seed, 16/4/20 3-Arah — Inner-Val 4 Citra)"),
        ("STARE", "STARE (5 Seed, 10/10 2-Arah)"),
        ("CHASE_DB1", "CHASE_DB1 (5 Seed, 14/14 2-Arah)"),
        ("HRF", "HRF (5 Seed, 24/21 2-Arah, Kanvas 1344x1344)"),
    ]
    epochs = np.arange(1, 101)

    style_map = {
        "M2_plus_fsf_grm_no_mhca": ("AMSD-Net (M2 Lite — Usulan)", "#1F618D", "-"),
        "fsgnet_official": ("Baseline Resmi FSG-Net", "#E67E22", "--"),
        "M3_full_e27_vnext": ("Ablasi M3 (+MHCA)", "#C0392B", ":"),
    }

    for idx, (ds, title) in enumerate(ds_order):
        ax = axes[idx // 2][idx % 2]
        for mv in ["M2_plus_fsf_grm_no_mhca", "fsgnet_official", "M3_full_e27_vnext"]:
            if (ds, mv) not in curves:
                continue
            arr = np.vstack(curves[(ds, mv)]["val_f1"])
            mean = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1)
            lbl, col, ls = style_map[mv]
            ax.plot(epochs, mean, label=lbl, color=col, linestyle=ls, linewidth=1.8)
            ax.fill_between(epochs, mean - sd, mean + sd, color=col, alpha=0.16)
        ax.set_title(title, fontsize=9.8, fontweight="bold", color="#0B2545")
        ax.set_xlabel("Epoch Pelatihan (1 s.d. 100)", fontsize=8.8)
        ax.set_ylabel("Validation F1-Score (Mean ± SD)", fontsize=8.8)
        ax.set_xlim(1, 100)
        ax.set_ylim(0.50, 0.86)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Kurva Konvergensi Validation F1-Score Selama 100 Epoch Lintas 4 Dataset (60 Run Kanonik, Mean ± 1 SD)",
        fontsize=11.2, fontweight="bold", color="#0B2545", y=0.99
    )
    plt.tight_layout()
    out_id = FIG_DIR / "fig_convergence_curves_4cohorts_id.png"
    fig.savefig(out_id, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_id)


def build_fig_qualitative():
    """Build publication-grade 300-DPI 4-cohort qualitative RGB error-map comparison with lossless zoomed ROI."""
    fig_w, fig_h = 10.6, 7.05
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor="white")
    # Background canvas axes for headers, sidebar labels, connectors, and legend
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    specs = [
        ("stare", "STARE", "Sample #02 (_2)", "0.857", "0.855", (195, 65, 120, 120)),
        ("chasedb1", "CHASE_DB1", "Sample #04 (_2)", "0.799", "0.802", (192, 52, 120, 120)),
        ("hrf", "HRF", "Sample #03 (_2)", "0.735", "0.722", (155, 125, 120, 120)),
        ("drive", "DRIVE", "Sample #01 (_2)", "0.761", "0.689", (175, 62, 120, 120)),
    ]

    # Exact visual square geometry: cell_w in figure fraction -> cell_h = cell_w * (fig_w / fig_h)
    cell_w = 0.123
    cell_h = cell_w * (fig_w / fig_h)  # ~0.1849
    gap_x = 0.010
    zoom_gap = 0.025  # extra space before zoomed pair for clean gold connector
    x0_grid = 0.150
    x_cols = [
        x0_grid,
        x0_grid + (cell_w + gap_x) * 1,
        x0_grid + (cell_w + gap_x) * 2,
        x0_grid + (cell_w + gap_x) * 3,
        x0_grid + (cell_w + gap_x) * 3 + cell_w + zoom_gap,
        x0_grid + (cell_w + gap_x) * 3 + cell_w + zoom_gap + cell_w + gap_x,
    ]
    # Vertical positions for 4 rows (top to bottom)
    gap_y = 0.024
    top_y = 0.900
    row_ys = [top_y - (i + 1) * cell_h - i * gap_y for i in range(4)]

    # Column headers
    col_headers = [
        (x_cols[0] + cell_w / 2, "(a) Input"),
        (x_cols[1] + cell_w / 2, "(b) Ground Truth"),
        (x_cols[2] + cell_w / 2, "(c) FSG-Net (Error)"),
        (x_cols[3] + cell_w / 2, "(d) AMSD-Net (Error)"),
    ]
    for cx, htxt in col_headers:
        bg.text(cx, 0.928, htxt, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")

    zoom_mid_x = (x_cols[4] + x_cols[5] + cell_w) / 2.0
    bg.text(zoom_mid_x, 0.966, "Zoomed Thin-Vessel Error Detail", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color="#0F172A")
    bg.plot([x_cols[4], x_cols[5] + cell_w], [0.948, 0.948], color="#D97706", lw=1.2)
    bg.text(x_cols[4] + cell_w / 2, 0.928, "(e) FSG-Net", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#1E293B")
    bg.text(x_cols[5] + cell_w / 2, 0.928, "(f) AMSD-Net", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#1E293B")

    C_ROI = "#F59E0B"
    for r_idx, (key, title, sample_lbl, fsg_f1, amsd_f1, (rx, ry, rw, rh)) in enumerate(specs):
        y0 = row_ys[r_idx]
        # Left cohort metadata block
        cy = y0 + cell_h / 2.0
        bg.text(0.075, cy + 0.046, title, ha="center", va="center",
                fontsize=9.4, fontweight="bold", color="#0F172A")
        bg.text(0.075, cy + 0.019, sample_lbl, ha="center", va="center",
                fontsize=7.7, color="#334155")
        bg.text(0.075, cy - 0.012, "Snapshot F1", ha="center", va="center",
                fontsize=7.4, fontweight="bold", color="#0F172A")
        bg.text(0.075, cy - 0.035, f"FSG-Net:  {fsg_f1}", ha="center", va="center",
                fontsize=7.4, color="#334155")
        bg.text(0.075, cy - 0.056, f"AMSD-Net: {amsd_f1}", ha="center", va="center",
                fontsize=7.4, fontweight="bold", color="#0F766E" if float(amsd_f1) >= float(fsg_f1) else "#9A3412")

        im_in = np.array(Image.open(ASSETS_DIR / f"{key}_input.png").convert("RGB"))
        im_gt = np.array(Image.open(ASSETS_DIR / f"{key}_gt.png").convert("RGB"))
        im_fsg = np.array(Image.open(ASSETS_DIR / f"{key}_fsg_err.png").convert("RGB"))
        im_amsd = np.array(Image.open(ASSETS_DIR / f"{key}_amsd_err.png").convert("RGB"))

        H, W = im_gt.shape[:2]
        zoom_fsg = im_fsg[ry:ry + rh, rx:rx + rw]
        zoom_amsd = im_amsd[ry:ry + rh, rx:rx + rw]

        panels = [
            (im_in, False, "bilinear", "#CBD5E1", 0.7),
            (im_gt, True, "nearest", "#CBD5E1", 0.7),
            (im_fsg, True, "nearest", "#CBD5E1", 0.7),
            (im_amsd, True, "nearest", "#CBD5E1", 0.7),
            (zoom_fsg, False, "nearest", C_ROI, 1.3),
            (zoom_amsd, False, "nearest", C_ROI, 1.3),
        ]
        for c_idx, (arr, draw_roi, interp, ec, lw) in enumerate(panels):
            pax = fig.add_axes([x_cols[c_idx], y0, cell_w, cell_h])
            pax.imshow(arr, interpolation=interp)
            pax.set_xticks([])
            pax.set_yticks([])
            for sp in pax.spines.values():
                sp.set_edgecolor(ec)
                sp.set_linewidth(lw)
            if draw_roi:
                roi_rect = Rectangle((rx, ry), rw, rh, fill=False, edgecolor=C_ROI, linewidth=1.35)
                pax.add_patch(roi_rect)

        # Crisp connector from Col 4 ROI right edge to Zoom Col 5 left edge
        roi_right_fig_x = x_cols[3] + cell_w * ((rx + rw) / W)
        roi_mid_fig_y = y0 + cell_h * (1.0 - (ry + rh / 2.0) / H)
        zoom_left_x = x_cols[4]
        zoom_mid_y = y0 + cell_h * 0.50
        elbow_x = x_cols[3] + cell_w + zoom_gap * 0.48
        bg.plot([roi_right_fig_x, elbow_x, zoom_left_x],
                [roi_mid_fig_y, roi_mid_fig_y, zoom_mid_y],
                color=C_ROI, lw=1.25, zorder=10)

    # Bottom RGB legend & exploratory disclaimer bar
    _rbox(bg, 0.015, 0.016, 0.960, 0.038, fc="#F8FAFC", ec="#CBD5E1", lw=0.9, r=0.006, z=2)
    legend_x = 0.026
    for col_hex, lbl in [("#22C55E", "TP (Green)"), ("#EF4444", "FP (Red)"), ("#3B82F6", "FN (Blue)")]:
        sq = Rectangle((legend_x, 0.028), 0.011, 0.014, facecolor=col_hex, edgecolor="#1E293B", lw=0.5, zorder=4)
        bg.add_patch(sq)
        bg.text(legend_x + 0.015, 0.035, lbl, ha="left", va="center", fontsize=7.4, fontweight="bold", color="#0F172A", zorder=4)
        legend_x += 0.090
    bg.text(
        legend_x + 0.004, 0.035,
        "|  Gold ROI: lossless zoom (nearest-neighbor). Left F1: exploratory primary-head (_2) snapshot (100-epoch means in Table 3/5).",
        ha="left", va="center", fontsize=6.9, color="#334155", zorder=4,
    )

    out_path = REPO / "docs" / "figure_qualitative_comparison_4cohorts.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


def build_fig_protocol(lang="en"):
    """Build publication-grade 300-DPI Training and Inference/Evaluation Protocol figure (EN / ID)."""
    fig_w, fig_h = 12.2, 7.65
    fig_aspect = fig_w / fig_h
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    is_en = (lang == "en")
    out_path = FIG_DIR / ("fig_protocol_training_inference_en.png" if is_en else "fig_protocol_training_inference_id.png")

    # Real DRIVE thumbnails (anatomically matched, zero synthetic drawings)
    drive_in = np.array(Image.open(ASSETS_DIR / "drive_input.png").convert("RGB"))
    drive_gt = np.array(Image.open(ASSETS_DIR / "drive_gt.png").convert("RGB"))
    drive_pred = np.array(Image.open(ASSETS_DIR / "drive_amsd_pred.png").convert("RGB"))
    # Build real circular FOV mask from non-black region of drive_in (> 12)
    fov_bool = (drive_in.mean(axis=-1) > 12).astype(np.uint8) * 255
    drive_fov = np.stack([fov_bool] * 3, axis=-1)
    # Build realistic grayscale probability visual (softened green channel + pred highlight)
    gray_fundus = (drive_in[:, :, 1].astype(np.float32) * 0.45 + drive_pred[:, :, 0].astype(np.float32) * 0.55).clip(0, 255).astype(np.uint8)
    drive_prob = np.stack([gray_fundus] * 3, axis=-1)

    C_INK = "#0F172A"
    C_SUB = "#334155"
    C_BD = "#475569"
    C_DASH = "#64748B"

    # =========================================================================
    # TOP PANEL: TRAINING PROTOCOL (y = 0.505 .. 0.985)
    # =========================================================================
    _rbox(ax, 0.008, 0.505, 0.984, 0.480, fc="#FFFFFF", ec="#94A3B8", lw=1.2, r=0.014, z=1)
    ax.text(0.50, 0.960, "Training Protocol" if is_en else "Protokol Pelatihan (Training)",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color=C_INK, zorder=4)

    ty0, th = 0.585, 0.340
    # Card T1: Inputs (per sample)
    _rbox(ax, 0.020, ty0, 0.132, th, fc="#F8FAFC", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.086, ty0 + th - 0.022, "Inputs (per sample)" if is_en else "Input (per sampel)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK, zorder=4)
    for row_y, lbl, img_a in [
        (ty0 + 0.248, "Fundus\nimage" if is_en else "Citra\nfundus", drive_in),
        (ty0 + 0.150, "Ground\ntruth", drive_gt),
        (ty0 + 0.052, "FOV\nmask" if is_en else "Masker\nFOV", drive_fov),
    ]:
        _rbox(ax, 0.028, row_y - 0.042, 0.116, 0.084, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, r=0.006, z=3)
        ax.text(0.058, row_y, lbl, ha="center", va="center", fontsize=7.0, color=C_INK, linespacing=1.15, zorder=4)
        _place_square_thumb(ax, img_a, cx=0.113, cy=row_y, width_data=0.046, fig_aspect=fig_aspect, border_color="#64748B", lw=0.7)

    # Card T2: Pad / resize to square canvas
    _rbox(ax, 0.175, ty0, 0.145, th, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.2475, ty0 + th - 0.030, "Pad / Resize Canvas" if is_en else "Pad / Resize Kanvas",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.2475, ty0 + 0.248,
            "DRIVE: 608² (NEAREST)\nSTARE: 704² (pad, FOV>12)\nCHASE_DB1: 960² | HRF: 1344²\n(BILINEAR + >127 mask)",
            ha="center", va="center", fontsize=6.5, color=C_SUB, linespacing=1.25, zorder=4)
    _place_square_thumb(ax, drive_in, cx=0.2475, cy=ty0 + 0.112, width_data=0.088, fig_aspect=fig_aspect, border_color="#475569", lw=0.9)
    ax.text(0.2475, ty0 + 0.022, "ImageNet RGB norm (mean/std)" if is_en else "Normalisasi RGB ImageNet",
            ha="center", va="center", fontsize=6.5, color=C_INK, fontweight="bold", zorder=4)

    # Card T3: Random crop 384x384
    _rbox(ax, 0.343, ty0 + 0.020, 0.118, th - 0.040, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.402, ty0 + th - 0.044, "Random Crop\n384 × 384" if is_en else "Random Crop\n384 × 384",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_INK, linespacing=1.18, zorder=4)
    ax.text(0.402, ty0 + 0.218, "Training only\n(eff. batch = 16)" if is_en else "Pelatihan saja\n(eff. batch = 16)",
            ha="center", va="center", fontsize=6.9, color=C_SUB, linespacing=1.22, zorder=4)
    tx0, ty_im, tw, th_im = _place_square_thumb(ax, drive_in, cx=0.402, cy=ty0 + 0.108, width_data=0.082, fig_aspect=fig_aspect, border_color="#0F172A", lw=0.9)
    # Crisp dashed 384x384 crop overlay box
    crop_box = Rectangle((tx0 + tw * 0.18, ty_im + th_im * 0.22), tw * 0.62, th_im * 0.62,
                         fill=False, edgecolor="#FACC15", lw=1.4, ls="--", zorder=7)
    ax.add_patch(crop_box)

    # Card T4: Matched vessel-safe augmentation (ZERO rotation icon!)
    _rbox(ax, 0.484, ty0 + 0.020, 0.146, th - 0.040, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.557, ty0 + th - 0.044, "Matched Augmentation" if is_en else "Augmentasi Seragam",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.557, ty0 + 0.222,
            "H/V flip (p=0.5)\nBright/Contrast ±15% (p=0.8)\nGaussian blur r∈[0.2,0.8] (p=0.4)\nNo rotation / No CutMix"
            if is_en else
            "Flip H/V (p=0,5)\nKecerahan/Kontras ±15% (0,8)\nGaussian blur r∈[0,2;0,8] (0,4)\nTanpa rotasi / CutMix",
            ha="center", va="center", fontsize=6.5, color=C_SUB, linespacing=1.28, zorder=4)
    # 4 accurate matching mini-icons in a 2x2 grid (H-flip, V-flip, Brightness/Contrast, Gaussian Blur)
    icon_specs = [
        (0.520, ty0 + 0.118, "H-Flip"),
        (0.594, ty0 + 0.118, "V-Flip"),
        (0.520, ty0 + 0.056, "±15% B/C"),
        (0.594, ty0 + 0.056, "Blur"),
    ]
    for ix, iy, ilbl in icon_specs:
        _rbox(ax, ix - 0.032, iy - 0.022, 0.064, 0.044, fc="#F8FAFC", ec="#94A3B8", lw=0.8, r=0.005, z=3)
        if ilbl == "H-Flip":
            draw_arrow(ax, ix - 0.020, iy + 0.005, ix + 0.020, iy + 0.005, color=C_INK, lw=1.2, style="<->", mscale=8, z=5)
        elif ilbl == "V-Flip":
            draw_arrow(ax, ix, iy - 0.010, ix, iy + 0.015, color=C_INK, lw=1.2, style="<->", mscale=8, z=5)
        elif ilbl == "±15% B/C":
            c_left = Circle((ix, iy + 0.005), 0.009, fc="#FFFFFF", ec=C_INK, lw=1.1, zorder=5)
            ax.add_patch(c_left)
            ax.plot([ix, ix], [iy - 0.004, iy + 0.014], color=C_INK, lw=1.1, zorder=6)
        else:
            for r_rad, al in [(0.011, 0.20), (0.007, 0.45), (0.0035, 0.85)]:
                ax.add_patch(Circle((ix, iy + 0.005), r_rad, fc="#475569", ec="none", alpha=al, zorder=5))
        ax.text(ix, iy - 0.014, ilbl, ha="center", va="center", fontsize=5.8, color=C_SUB, fontweight="bold", zorder=6)

    # Card T5: Model Training (Deep Supervision)
    _rbox(ax, 0.653, ty0 + 0.020, 0.168, th - 0.040, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.737, ty0 + th - 0.044, "Model Training" if is_en else "Pelatihan Model",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_INK, zorder=4)
    _rbox(ax, 0.663, ty0 + 0.105, 0.072, 0.145, fc="#E2E8F0", ec=C_BD, lw=1.1, r=0.008, z=3)
    ax.text(0.699, ty0 + 0.178, "AMSD-Net\n(M2 Lite) /\nFSG-Net", ha="center", va="center",
            fontsize=7.0, fontweight="bold", color=C_INK, linespacing=1.25, zorder=4)
    head_specs = (
        [(ty0 + 0.228, "head1\n(w=1.0)"), (ty0 + 0.166, "head2\n(w=0.4)"), (ty0 + 0.104, "head3\n(w=0.2)")]
        if is_en else
        [(ty0 + 0.228, "head1\n(w=1,0)"), (ty0 + 0.166, "head2\n(w=0,4)"), (ty0 + 0.104, "head3\n(w=0,2)")]
    )
    for hy, hlbl in head_specs:
        _rbox(ax, 0.752, hy - 0.024, 0.060, 0.048, fc="#FFFFFF", ec=C_BD, lw=0.9, r=0.006, z=3)
        ax.text(0.782, hy, hlbl, ha="center", va="center", fontsize=6.4, color=C_INK, linespacing=1.12, zorder=4)
        _poly_arrow(ax, [(0.735, ty0 + 0.178), (0.744, ty0 + 0.178), (0.744, hy), (0.752, hy)],
                    color=C_INK, lw=1.1, mscale=8, z=5)
    ax.text(0.737, ty0 + 0.048,
            "Deep Supervision (if enabled;\nDS=False in M0, M1, M4)"
            if is_en else
            "Deep Supervision (bila aktif;\nDS=False pd M0, M1, M4)",
            ha="center", va="center", fontsize=6.1, color=C_SUB, fontweight="bold", linespacing=1.15, zorder=4)

    # Card T6: Loss & Optimization (with clean cosine-LR curve icon instead of DB cylinder!)
    _rbox(ax, 0.844, ty0 + 0.020, 0.136, th - 0.040, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.912, ty0 + th - 0.044, "Loss & Optimization" if is_en else "Loss & Optimisasi",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK, zorder=4)
    ax.text(0.912, ty0 + 0.212,
            "0.5 BCE + 0.5 SoftDice\nAdamW (lr=1e-3, wd=0.05)\n10-ep warmup + cosine\n100 ep | best val F1@0.50"
            if is_en else
            "0,5 BCE + 0,5 SoftDice\nAdamW (lr=1e-3, wd=0,05)\n10-ep warmup + cosine\n100 ep | best F1@0,50",
            ha="center", va="center", fontsize=6.5, color=C_SUB, linespacing=1.30, zorder=4)
    # Mini Warmup-Cosine LR schedule graphic
    cx0, cy0, cw, ch = 0.862, ty0 + 0.038, 0.100, 0.082
    _rbox(ax, cx0, cy0, cw, ch, fc="#F8FAFC", ec="#94A3B8", lw=0.8, r=0.005, z=3)
    ts = np.linspace(0, 1, 60)
    lr_y = np.where(ts < 0.12, ts / 0.12, 0.5 * (1.0 + np.cos(np.pi * (ts - 0.12) / 0.88)))
    ax.plot(cx0 + 0.008 + ts * (cw - 0.016), cy0 + 0.024 + lr_y * (ch - 0.032),
            color="#0F766E", lw=1.6, zorder=5)
    ax.text(cx0 + cw / 2, cy0 + 0.005, "Warmup-Cosine LR", ha="center", va="bottom", fontsize=5.6, color="#0F766E", fontweight="bold", zorder=6)

    # Arrows between T1..T6
    for x1, x2 in [(0.152, 0.175), (0.320, 0.343), (0.461, 0.484), (0.630, 0.653), (0.821, 0.844)]:
        draw_arrow(ax, x1, ty0 + th / 2, x2, ty0 + th / 2, color=C_INK, lw=1.6, mscale=11, z=6)

    # Bottom dashed repeat loop (EXACT 110-run breakdown!)
    loop_y = 0.548
    _poly_arrow(ax, [(0.912, ty0 + 0.020), (0.912, loop_y), (0.086, loop_y), (0.086, ty0)],
                color=C_DASH, lw=1.3, ls="--", mscale=10, z=5)
    loop_txt = (
        "110 total runs: 50 runs forming 25 matched M2–FSG pairs (DRIVE 3-way 10s; STARE/CHASE_DB1/HRF 2-way 5s) + 10 M3 (+MHCA) + 50 DRIVE ablations (M0–M4b)"
        if is_en else
        "Total 110 run: 50 run membentuk 25 pasangan M2–FSG (DRIVE 3-arah 10s; STARE/CHASE_DB1/HRF 2-arah 5s) + 10 M3 (+MHCA) + 50 ablasi DRIVE (M0–M4b)"
    )
    ax.text(0.50, 0.525, loop_txt, ha="center", va="center", fontsize=7.1, fontweight="bold", color="#1E293B", zorder=5)

    # =========================================================================
    # BOTTOM PANEL: INFERENCE & EVALUATION PROTOCOL (y = 0.012 .. 0.488)
    # =========================================================================
    _rbox(ax, 0.008, 0.012, 0.984, 0.476, fc="#FFFFFF", ec="#94A3B8", lw=1.2, r=0.014, z=1)
    ax.text(0.50, 0.463, "Inference and Evaluation Protocol" if is_en else "Protokol Inferensi dan Evaluasi",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color=C_INK, zorder=4)

    iy0, ih = 0.115, 0.315
    # Card I1: Inputs
    _rbox(ax, 0.020, iy0, 0.122, ih, fc="#F8FAFC", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.081, iy0 + ih - 0.020, "Inputs (per sample)" if is_en else "Input (per sampel)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=4)
    for row_y, lbl, img_a in [
        (iy0 + 0.232, "Fundus\nimage" if is_en else "Citra\nfundus", drive_in),
        (iy0 + 0.140, "Ground\ntruth", drive_gt),
        (iy0 + 0.048, "FOV\nmask" if is_en else "Masker\nFOV", drive_fov),
    ]:
        _rbox(ax, 0.027, row_y - 0.038, 0.108, 0.076, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, r=0.006, z=3)
        ax.text(0.055, row_y, lbl, ha="center", va="center", fontsize=6.6, color=C_INK, linespacing=1.12, zorder=4)
        _place_square_thumb(ax, img_a, cx=0.106, cy=row_y, width_data=0.042, fig_aspect=fig_aspect, border_color="#64748B", lw=0.7)

    # Card I2: Pad / Resize Canvas
    _rbox(ax, 0.158, iy0, 0.118, ih, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.217, iy0 + ih - 0.028, "Pad / Resize\nCanvas" if is_en else "Pad / Resize\nKanvas",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, linespacing=1.15, zorder=4)
    ax.text(0.217, iy0 + 0.220, "DRIVE 608² | STARE 704²\nCHASE 960² | HRF 1344²",
            ha="center", va="center", fontsize=6.2, color=C_SUB, linespacing=1.22, zorder=4)
    _place_square_thumb(ax, drive_in, cx=0.217, cy=iy0 + 0.115, width_data=0.078, fig_aspect=fig_aspect, border_color="#475569", lw=0.8)
    ax.text(0.217, iy0 + 0.024, "Same geometry for\nImage, GT & FOV" if is_en else "Geometri identik\nCitra, GT & FOV",
            ha="center", va="center", fontsize=6.1, color=C_SUB, linespacing=1.15, zorder=4)

    # Card I3: Full Padded Image (No Crop)
    _rbox(ax, 0.292, iy0 + 0.025, 0.098, ih - 0.050, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.341, iy0 + ih - 0.048, "Full Padded\nImage" if is_en else "Citra Penuh\n(Tanpa Crop)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, linespacing=1.15, zorder=4)
    ax.text(0.341, iy0 + 0.210, "No random crop\nat inference" if is_en else "Tanpa crop\nsaat inferensi",
            ha="center", va="center", fontsize=6.4, color=C_SUB, linespacing=1.15, zorder=4)
    _place_square_thumb(ax, drive_in, cx=0.341, cy=iy0 + 0.112, width_data=0.070, fig_aspect=fig_aspect, border_color="#0F172A", lw=0.8)

    # Card I4: Model Inference (conditional head2/head3 execution vs head1-only evaluation)
    _rbox(ax, 0.406, iy0 + 0.025, 0.114, ih - 0.050, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.463, iy0 + ih - 0.044, "Model Inference" if is_en else "Inferensi Model",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=4)
    _rbox(ax, 0.416, iy0 + 0.160, 0.094, 0.084, fc="#E2E8F0", ec=C_BD, lw=1.1, r=0.008, z=3)
    ax.text(0.463, iy0 + 0.202, "AMSD-Net\n(M2 Lite) /\nFSG-Net", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_INK, linespacing=1.16, zorder=4)
    # Dashed auxiliary head2 / head3 boxes (not evaluated)
    _rbox(ax, 0.416, iy0 + 0.092, 0.044, 0.038, fc="#F8FAFC", ec="#94A3B8", lw=0.9, ls="--", r=0.005, z=3)
    ax.text(0.438, iy0 + 0.111, "head2*", ha="center", va="center", fontsize=6.0, color="#64748B", zorder=4)
    _rbox(ax, 0.466, iy0 + 0.092, 0.044, 0.038, fc="#F8FAFC", ec="#94A3B8", lw=0.9, ls="--", r=0.005, z=3)
    ax.text(0.488, iy0 + 0.111, "head3*", ha="center", va="center", fontsize=6.0, color="#64748B", zorder=4)
    draw_arrow(ax, 0.438, iy0 + 0.160, 0.438, iy0 + 0.130, color="#94A3B8", lw=1.0, ls="--", mscale=7, z=5)
    draw_arrow(ax, 0.488, iy0 + 0.160, 0.488, iy0 + 0.130, color="#94A3B8", lw=1.0, ls="--", mscale=7, z=5)
    ax.text(0.463, iy0 + 0.056,
            "Aux heads not evaluated*\n(AMSD skips; FSG computes)"
            if is_en else
            "Aux tidak dievaluasi*\n(AMSD skip; FSG hitung)",
            ha="center", va="center", fontsize=5.6, color="#475569", linespacing=1.18, zorder=4)

    # Pill I5: Evaluate head1 only
    _rbox(ax, 0.534, iy0 + 0.140, 0.056, 0.095, fc="#ECFDF5", ec="#0F766E", lw=1.2, r=0.008, z=2)
    ax.text(0.562, iy0 + 0.188, "Evaluate\nhead1\nonly" if is_en else "Evaluasi\nhead1\nsaja",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#065F46", linespacing=1.18, zorder=4)

    # Card I6: Sigmoid Probability Map
    _rbox(ax, 0.604, iy0 + 0.035, 0.092, ih - 0.070, fc="#FFFFFF", ec=C_BD, lw=1.2, r=0.010, z=2)
    ax.text(0.650, iy0 + ih - 0.056, "Sigmoid\nProb. Map" if is_en else "Peta Prob.\nSigmoid",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_INK, linespacing=1.15, zorder=4)
    _place_square_thumb(ax, drive_prob, cx=0.650, cy=iy0 + 0.145, width_data=0.068, fig_aspect=fig_aspect, border_color="#475569", lw=0.8)
    ax.text(0.650, iy0 + 0.060, "values ∈ [0, 1]" if is_en else "nilai ∈ [0, 1]",
            ha="center", va="center", fontsize=6.4, color=C_SUB, zorder=4)

    # Card I7: Dual Thresholding (EXACT 3-way vs 2-way disclosure!)
    _rbox(ax, 0.710, iy0 + 0.035, 0.118, ih - 0.070, fc="#FFFBEB", ec="#B45309", lw=1.2, r=0.010, z=2)
    ax.text(0.769, iy0 + ih - 0.054, "Dual Thresholding" if is_en else "Ambang Ganda",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#92400E", zorder=4)
    ax.text(0.769, iy0 + 0.188,
            "1) Calibrated τ* ∈ [0.10, 0.90]\n   DRIVE: 4-img inner-val\n   2-way cohorts: val split\n2) Locked τ = 0.50"
            if is_en else
            "1) Kalibrasi τ* ∈ [0,10; 0,90]\n   DRIVE: 4-citra inner-val\n   Kohort 2-arah: split val\n2) Ambang baku τ = 0,50",
            ha="center", va="center", fontsize=6.1, color=C_INK, linespacing=1.25, zorder=4)
    # Mini threshold slider visual
    ax.plot([0.728, 0.810], [iy0 + 0.095, iy0 + 0.095], color="#92400E", lw=1.4, zorder=4)
    ax.plot([0.728, 0.728], [iy0 + 0.088, iy0 + 0.102], color="#92400E", lw=1.2, zorder=4)
    ax.plot([0.810, 0.810], [iy0 + 0.088, iy0 + 0.102], color="#92400E", lw=1.2, zorder=4)
    ax.plot([0.769, 0.769], [iy0 + 0.080, iy0 + 0.110], color="#0F172A", lw=2.2, zorder=5)
    ax.text(0.728, iy0 + 0.074, "0", ha="center", va="center", fontsize=6.2, color=C_SUB)
    ax.text(0.810, iy0 + 0.074, "1", ha="center", va="center", fontsize=6.2, color=C_SUB)
    ax.text(0.769, iy0 + 0.062, "τ* / 0.50" if is_en else "τ* / 0,50", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_INK)

    # Card I8: Binary Mask + FOV-Masked Metrics
    _rbox(ax, 0.842, iy0 + 0.025, 0.138, ih - 0.050, fc="#F0FDF4", ec="#15803D", lw=1.2, r=0.010, z=2)
    ax.text(0.911, iy0 + ih - 0.044, "FOV-Masked Metrics" if is_en else "Metrik Bermasker FOV",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#14532D", zorder=4)
    _place_square_thumb(ax, drive_pred, cx=0.911, cy=iy0 + 0.205, width_data=0.058, fig_aspect=fig_aspect, border_color="#15803D", lw=0.8)
    ax.text(0.911, iy0 + 0.095,
            "Primary: F1/Dice, IoU\nSupporting: Spec, Acc,\nAUC-ROC, clDice"
            if is_en else
            "Utama: F1/Dice, IoU\nPendukung: Spec, Acc,\nAUC-ROC, clDice",
            ha="center", va="center", fontsize=6.4, color=C_INK, linespacing=1.24, zorder=4)

    # Bottom-left dashed disclosure note on conditional DS & head execution fidelity (2 crisp lines)
    _rbox(ax, 0.020, 0.025, 0.655, 0.062, fc="#F8FAFC", ec="#64748B", lw=1.0, ls="--", r=0.008, z=2)
    ax.text(0.3475, 0.056,
            "*Variant-faithful head execution: AMSDNet.m2_lite() computes head1 only in eval(); FSGNet.forward()\n"
            "computes (head1, head2, head3) and evaluator selects head1; ablation variants M0/M1/M4 disable DS."
            if is_en else
            "*Eksekusi kepala sesuai kode: AMSDNet.m2_lite() hanya menghitung head1 saat eval(); FSGNet.forward()\n"
            "menghitung (head1, head2, head3) lalu evaluator memilih head1; varian ablasi M0/M1/M4 menonaktifkan DS.",
            ha="center", va="center", fontsize=6.2, fontweight="bold", color="#334155", linespacing=1.28, zorder=4)
    draw_arrow(ax, 0.463, iy0 + 0.025, 0.463, 0.087, color=C_DASH, lw=1.2, ls="--", mscale=9, z=5)

    # Bottom-right dashed exclusion callout under Metrics (2 crisp lines)
    _rbox(ax, 0.695, 0.025, 0.285, 0.062, fc="#F8FAFC", ec="#64748B", lw=1.0, ls="--", r=0.008, z=2)
    ax.text(0.8375, 0.056,
            "Padding & non-FOV pixels strictly\nexcluded from TP, FP, FN, and TN"
            if is_en else
            "Area padding & luar FOV dieksklusi\npenuh dari TP, FP, FN, dan TN",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_SUB, linespacing=1.28, zorder=4)
    draw_arrow(ax, 0.911, iy0 + 0.025, 0.911, 0.087, color=C_DASH, lw=1.2, ls="--", mscale=9, z=5)

    # Inference horizontal arrows
    for x1, x2, y_arr in [
        (0.142, 0.158, iy0 + ih / 2),
        (0.276, 0.292, iy0 + ih / 2),
        (0.390, 0.406, iy0 + ih / 2),
        (0.520, 0.534, iy0 + 0.192),
        (0.590, 0.604, iy0 + 0.192),
        (0.696, 0.710, iy0 + 0.192),
        (0.828, 0.842, iy0 + 0.192),
    ]:
        draw_arrow(ax, x1, y_arr, x2, y_arr, color=C_INK, lw=1.5, mscale=10, z=6)

    plt.tight_layout(pad=0.10)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    build_fig1_architecture("en")
    build_fig1_architecture("id")
    build_fig2_barchart("en")
    build_fig2_barchart("id")
    build_convergence_curves()
    build_fig_qualitative()
    build_fig_protocol("en")
    build_fig_protocol("id")

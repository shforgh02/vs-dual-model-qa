"""Figure 1 — study design (A) and analysis pipeline (B).

A schematic drawn from the cohort numbers reported in the paper; it reads no data.
Colours match the other figures: Model A #eb6834, Model B #2a78d6, Ensemble Max #f0a30a, tiers green / yellow / red.

Usage: python fig_study_design.py --out-dir <03_Manuscript/Figures>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

A_COL, B_COL, ENS = "#eb6834", "#2a78d6", "#f0a30a"
GREEN, YELLOW, RED = "#2e9e5b", "#f2c230", "#c83a3a"
EDGE, INK, INK2, GREY = "#4d4d4d", "#0b0b0b", "#52514e", "#f2f2f2"
W, H = 180.0, 170.0  # mm


def box(ax, x, y, w, h, title, body="", ec=EDGE, fc="#ffffff", ls="-", bar=None, fs=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", ec=ec, fc=fc,
                                lw=0.6, ls=ls, zorder=2))
    dx = 0.0
    if bar:  # colour accent: a bar on the left edge, so the figure still reads in greyscale
        ax.add_patch(Rectangle((x + 0.35, y + 0.9), 1.3, h - 1.8, fc=bar, ec="none", zorder=3))
        dx = 0.8
    cx = x + w / 2 + dx
    ax.text(cx, y + h - 1.5, title, ha="center", va="top", fontsize=fs + 0.6, fontweight="bold", color=INK, zorder=4)
    if body:
        ax.text(cx, (y + 0.8 + y + h - 4.6) / 2, body, ha="center", va="center", fontsize=fs, color=INK,
                linespacing=1.18, zorder=4)


def arrow(ax, x0, y0, x1, y1, color=EDGE, lw=0.7):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=6, shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color=EDGE, lw=0.7, ls="-"):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=1)


def note(ax, x, y, s, ha="left", fs=5.6, style="italic", color=INK2):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, style=style, color=color, zorder=4)


def panel_a(ax):
    ax.text(1, H - 3, "A", fontsize=11, fontweight="bold", va="top", color=INK)
    note(ax, 9, H - 6.2, "Development (public data)", fs=6.2, style="normal", color=INK2)
    box(ax, 3, 145, 42, 13, "TCIA Vestibular-Schwannoma-SEG", "242 patients; Gamma Knife\nplanning MRI (ceT1, hrT2; 1.5 T)")
    box(ax, 3, 129, 42, 13, "UCSD-VS-Longitudinal (subset)", "470 sessions, 180 patients;\nseveral vendors")
    box(ax, 52, 129, 38, 29, "Development set", "712 scans, 422 patients\n(673 with tumour, 39 without)\n\nfive-fold cross-validation,\nsplit by patient")
    arrow(ax, 45, 151.5, 52, 147)
    arrow(ax, 45, 135.5, 52, 140)
    # the two models, grouped
    ax.add_patch(FancyBboxPatch((96, 126.5), 44, 34, boxstyle="round,pad=0,rounding_size=1.5", ec="#b5b5b5",
                                fc="#fafafa", lw=0.5, ls=(0, (3, 2)), zorder=0))
    box(ax, 98, 145, 40, 13, "Model A", "nnU-Net v2 trained in this study\n(one model per sequence)", bar=A_COL)
    box(ax, 98, 128.5, 40, 13, "Model B", "public nnU-Net (Kujawa et al.);\nreleased weights, no retraining", bar=B_COL)
    note(ax, 118, 143.2, "trained independently; TCIA data shared", ha="center", fs=5.2)
    arrow(ax, 90, 151.5, 98, 151.5)

    note(ax, 9, 123.5, "External testing (institutional; not used for training)", fs=6.2, style="normal", color=INK2)
    box(ax, 3, 99, 42, 21, "Test cohort", "105 consecutive Gamma Knife\npatients (Leksell ICON, 2023–2025)\n\nGE 91 · Siemens 9 · Philips 5 (1.5 T)")
    box(ax, 52, 99, 38, 21, "Test scans", "ceT1: 105\nhrT2: 104 (registered to ceT1)\n\nreference: clinical GTV")
    box(ax, 98, 99, 40, 21, "AI contours and tiers", "ceT1: Model A and Model B\nhrT2: Model A and Ensemble Max\n\nGreen / Yellow / Red per scan")
    arrow(ax, 45, 109.5, 52, 109.5)
    arrow(ax, 90, 109.5, 98, 109.5)
    arrow(ax, 118, 126.5, 118, 120)
    note(ax, 119.5, 123.3, "applied without retraining", fs=5.2)
    # evaluation
    line(ax, [138, 142.5], [109.5, 109.5])
    line(ax, [142.5, 142.5], [105.5, 152])
    for yc, title, body, ls in ((152, "Expert grading", "every output contour,\ngrades 1–4 (one rater)", "-"),
                                (131, "Dosimetry", "clinical dose: ceT1 97,\nhrT2 96 plans (8 excluded)", "-"),
                                (105.5, "Site recalibration", "pre-specified; calibration 30,\ntest 75 (ceT1), 74 (hrT2)",
                                 (0, (3, 2)))):
        box(ax, 146, yc - 6.5, 32, 13, title, body, ls=ls)
        arrow(ax, 142.5, yc, 146, yc)


def panel_b(ax):
    top = 90.0
    ax.text(1, top, "B", fontsize=11, fontweight="bold", va="top", color=INK)
    box(ax, 3, 38, 24, 22, "Input MRI", "ceT1, or hrT2\nregistered\nto ceT1")
    box(ax, 33, 55, 30, 13, "Model A", "probability map", bar=A_COL)
    box(ax, 33, 30, 30, 13, "Model B", "probability map", bar=B_COL)
    arrow(ax, 27, 52, 33, 61.5)
    arrow(ax, 27, 46, 33, 36.5)
    box(ax, 70, 28, 40, 42, "Component selection",
        "threshold P ≥ 0.5\n↓\nconnected components\n(8 largest, ≥ 10 voxels)\n↓\nselection CNN keeps the\ntop-ranked component\n"
        "(treated side if bilateral)\n\nsame steps for both models")
    arrow(ax, 63, 61.5, 70, 61.5, color=A_COL, lw=0.9)
    arrow(ax, 63, 36.5, 70, 36.5, color=B_COL, lw=0.9)
    # gate
    box(ax, 117, 36, 25, 26, "Concordance gate", "inter-model\nDSC and HD95\n\ntraining-free")
    arrow(ax, 110, 57, 117, 57, color=A_COL, lw=0.9)
    arrow(ax, 110, 41, 117, 41, color=B_COL, lw=0.9)
    for y0, col, title, body in ((58, GREEN, "Green", "DSC ≥ 0.90 and HD95 ≤ 1.5 mm\n→ quick review"),
                                 (45.5, YELLOW, "Yellow", "all others\n→ full review"),
                                 (33, RED, "Red", "DSC < 0.70 or HD95 > 3.5 mm\n→ re-contour")):
        box(ax, 146, y0, 32, 11, title, body, bar=col, fs=5.5)
        arrow(ax, 142, 49, 146, y0 + 5.5)
    note(ax, 162, 30.5, "No tier allows unedited planning.", ha="center", fs=5.2)
    # output contour
    box(ax, 117, 70, 61, 13, "Output contour (graded and planned)",
        "ceT1: Model A and Model B contours\nhrT2: Model A and Ensemble Max (voxel-wise maximum)", bar=ENS)
    line(ax, [90, 90], [70, 76.5], color=ENS, lw=0.9)
    arrow(ax, 90, 76.5, 117, 76.5, color=ENS, lw=0.9)
    # comparators
    box(ax, 117, 20, 26, 12.5, "Comparators", "single-model confidence;\nsupervised meta-learner", ls=(0, (3, 2)),
        fs=5.6)
    # evaluation strip
    note(ax, 3, 18.0, "Evaluation of every output contour", fs=6.0, style="normal", color=INK2)
    for i, (title, body) in enumerate((("Geometry", "DSC, HD95, surface Dice\nand volume vs reference"),
                                       ("Expert grade", "1 accept · 2 minor edits\n3 major edits · 4 reject"),
                                       ("Fixed-plan dosimetry", "AI contour placed on the\nunchanged clinical plan"),
                                       ("Surrogate re-planning", "plan conformed to the AI contour;\nmargins 0.5–1.5 mm"))):
        box(ax, 3 + i * 44, 3, 42, 12.5, title, body, fc=GREY)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    panel_a(ax)
    line(ax, [1, W - 1], [94.5, 94.5], color="#d9d9d9", lw=0.5)
    panel_b(ax)
    out = Path(args.out_dir)
    for ext, dpi in (("pdf", 300), ("png", 300), ("tiff", 600)):
        fig.savefig(out / f"Figure1_Study_Design.{ext}", dpi=dpi, facecolor="#ffffff",
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    print("written:", out / "Figure1_Study_Design.{pdf,png,tiff}")


if __name__ == "__main__":
    main()

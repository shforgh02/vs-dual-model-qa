"""Figure — expert grading of automated contours (diverging stacked bars).

Scale: 1 accept as is | 2 minor edits (< 2 min) | 3 major edits (> 2 min) | 4 reject.
Bars are split at the acceptable / needs-editing boundary (grades 1-2 right, 3-4 left), so the
share of clinically acceptable contours reads directly from the centre line.
  A  grade distribution per sequence and model
  B  grade distribution by dual-model concordance tier (training-free QA gate)

Palette (validated with the dataviz skill's validator, ordinal per arm, light surface):
grade 1 #1c5cab, grade 2 #86b6ef, grade 3 #ee9796, grade 4 #c73a39.

Usage: python fig_expert_grading.py --long-csv <02_Results/expert_review/Expert_Grading_Long.csv> --out-dir <03_Manuscript/Figures>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg.labels import display  # noqa: E402

GRADE_COLOR = {1: "#1c5cab", 2: "#86b6ef", 3: "#ee9796", 4: "#c73a39"}
GRADE_TEXT = {1: "#ffffff", 2: "#0b0b0b", 3: "#0b0b0b", 4: "#ffffff"}
GRADE_NAME = {1: "1  Accept as is", 2: "2  Minor edits (< 2 min)", 3: "3  Major edits (> 2 min)", 4: "4  Reject"}
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LABELS = ["ceT1 · Our model", "ceT1 · Kujawa et al.", "hrT2 · Our model", "hrT2 · Ensemble Max"]
TIERS = [("Tier 1: Green", "Green (concordant)"), ("Tier 2: Yellow", "Yellow (intermediate)"), ("Tier 3: Red", "Red (discordant)")]


def shares(g: pd.Series) -> dict:
    n = len(g)
    return {k: 100.0 * (g == k).sum() / n for k in (1, 2, 3, 4)} | {"n": n}


def draw_row(ax, y, s, height=0.62):
    # right arm: 2 then 1 (outer); left arm: 3 then 4 (outer)
    segs = [(2, 0.0, s[2]), (1, s[2], s[1]), (3, -s[3], s[3]), (4, -s[3] - s[4], s[4])]
    for g, left, w in segs:
        if w <= 0:
            continue
        ax.barh(y, w, left=left, height=height, color=GRADE_COLOR[g], edgecolor="#ffffff", linewidth=1.5)
        if w >= 7:
            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7.5, color=GRADE_TEXT[g])
    acc, edit = s[1] + s[2], s[3] + s[4]
    ax.text(acc + 1.5, y, f"{acc:.0f}%", ha="left", va="center", fontsize=8, color=INK, fontweight="bold")
    ax.text(-edit - 1.5, y, f"{edit:.0f}%", ha="right", va="center", fontsize=8, color=INK2)


def style_axis(ax, ylim):
    ax.set_xlim(-108, 108)
    ax.set_ylim(*ylim)
    ax.axvline(0, color=INK, linewidth=0.9, zorder=3)
    ax.set_xticks([-100, -75, -50, -25, 0, 25, 50, 75, 100])
    ax.set_xticklabels(["100", "75", "50", "25", "0", "25", "50", "75", "100"], fontsize=7.5, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, length=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--long-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    df = pd.read_csv(args.long_csv)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]})

    fig = plt.figure(figsize=(7.2, 8.0), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 14.0], hspace=0.30)

    # ---- panel A -------------------------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ys = list(range(len(LABELS)))[::-1]
    for y, lab in zip(ys, LABELS):
        s = shares(df[df["Label"] == lab]["Grade"])
        draw_row(ax, y, s)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{display(lab)}  (n = {shares(df[df['Label'] == lab]['Grade'])['n']})" for lab in LABELS],
                       fontsize=8.5, color=INK)
    style_axis(ax, (-0.6, len(LABELS) - 0.4))
    ax.set_title("A   Expert grade by sequence and model", loc="left", fontsize=10, color=INK, fontweight="bold", pad=24)
    ax.text(-54, len(LABELS) - 0.25, "Needs editing (grade 3–4)", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(54, len(LABELS) - 0.25, "Clinically acceptable (grade 1–2)", ha="center", va="bottom", fontsize=8, color=INK2)

    # ---- panel B -------------------------------------------------------------------------
    bx = fig.add_subplot(gs[1])
    y, ticks, ticklabels, headers = 0.0, [], [], []
    for lab in LABELS[::-1]:
        sub = df[df["Label"] == lab]
        for tier, tname in TIERS[::-1]:
            g = sub[sub["Gate_Tier"] == tier]["Grade"]
            if len(g) == 0:
                continue
            draw_row(bx, y, shares(g), height=0.66)
            ticks.append(y)
            ticklabels.append(f"{tname}  (n = {len(g)})")
            y += 1
        headers.append((y - 0.15, lab))
        y += 1.35
    bx.set_yticks(ticks)
    bx.set_yticklabels(ticklabels, fontsize=8, color=INK)
    for hy, lab in headers:
        bx.text(-108, hy, display(lab), ha="left", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    style_axis(bx, (-0.6, y - 0.5))
    bx.set_title("B   Expert grade by dual-model concordance tier", loc="left", fontsize=10, color=INK,
                 fontweight="bold", pad=6)
    bx.set_xlabel("Share of contours (%)", fontsize=8.5, color=INK2)

    handles = [Patch(facecolor=GRADE_COLOR[k], edgecolor="none", label=GRADE_NAME[k]) for k in (1, 2, 3, 4)]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7.8, bbox_to_anchor=(0.55, 0.995),
               handlelength=1.2, columnspacing=1.2)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(out / f"Figure_Expert_Grading.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff",
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    print(f"-> {out / 'Figure_Expert_Grading.png'}")


if __name__ == "__main__":
    main()

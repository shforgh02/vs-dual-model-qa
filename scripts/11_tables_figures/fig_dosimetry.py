"""Figure — fixed-plan vs surrogate re-planned dosimetry, by concordance tier, and the margin trade-off.

A  Coverage by tier: AI contour under the fixed clinical plan (open), and the reference (true) tumour
   under a plan conformed to the AI contour (surrogate; filled); clinical-plan median as reference line.
   Median and IQR per output contour set.
B  Green tier: share of plans with true coverage >= 95 % against the mean brainstem Dmax increase,
   for AI-contour margins 0 / 0.5 / 1.0 / 1.5 mm.

Palette (validated with the dataviz validator, light surface): ceT1 Kujawa #2a78d6, ceT1 ours #eb6834,
hrT2 ours #1baf7a, hrT2 Ensemble Max #eda100; every series is directly labelled (contrast relief).

Usage: python fig_dosimetry.py --results <02_Results> --out-dir <03_Manuscript/Figures>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg.labels import display  # noqa: E402

SERIES = [("Arm A (ceT1 MRI)", "Kujawa", "ceT1 · Kujawa et al.", "#2a78d6"),
          ("Arm A (ceT1 MRI)", "Our_Model", "ceT1 · Our model", "#eb6834"),
          ("Arm B (T2 MRI)", "Our_Model", "hrT2 · Our model", "#1baf7a"),
          ("Arm B (T2 MRI)", "Ensemble_Max", "hrT2 · Ensemble Max", "#eda100")]
TIERS = [("Tier 1: Green", "Green"), ("Tier 2: Yellow", "Yellow"), ("Tier 3: Red", "Red")]
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def q(x):
    x = pd.Series(x).dropna()
    return x.median(), x.quantile(0.25), x.quantile(0.75)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    R = Path(args.results)
    fixed = pd.read_csv(R / "dosimetry/Dosimetry_PerCase_Included.csv")
    sur = pd.read_csv(R / "dosimetry/Surrogate_Replan_PerCase.csv")
    tiers = pd.read_csv(R / "triage/Dual_Model_Gate_Tiers_PerCase.csv")[["Arm", "Case_ID", "Gate_Tier"]]
    df = sur.merge(fixed, on=["Arm", "Case_ID"], suffixes=("", "_fx")).merge(tiers, on=["Arm", "Case_ID"])
    marg = pd.read_csv(R / "dosimetry/Surrogate_Replan_Margins.csv")

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(7.4, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.42)

    # ---- A: coverage by tier -----------------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    y, ticks, labels, rows = 0.0, [], [], []
    for tier, tname in TIERS[::-1]:
        for arm, m, lab, col in SERIES[::-1]:
            s = df[(df.Arm == arm) & (df.Gate_Tier == tier)]
            if len(s) == 0:
                continue
            fx, sg = q(s[f"{m}_G75_Coverage"]), q(s[f"{m}_AIPlan_TrueCov"])
            ax.plot([fx[1], fx[2]], [y + 0.14, y + 0.14], color=col, lw=1.6, alpha=0.55, solid_capstyle="round")
            ax.plot([sg[1], sg[2]], [y - 0.14, y - 0.14], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(fx[0], y + 0.14, "o", ms=6.5, mfc="#ffffff", mec=col, mew=1.8, zorder=4)
            ax.plot(sg[0], y - 0.14, "o", ms=6.5, color=col, mec="#ffffff", mew=1.2, zorder=4)
            ticks.append(y)
            labels.append(f"{display(lab)}  (n = {len(s)})")
            rows.append({"Tier": tname, "Series": lab, "N": len(s), "Delivered_ref_median": q(s.Delivered_TrueCov)[0],
                         "FixedPlan_AI_median": fx[0], "FixedPlan_AI_q1": fx[1], "FixedPlan_AI_q3": fx[2],
                         "Surrogate_true_median": sg[0], "Surrogate_true_q1": sg[1], "Surrogate_true_q3": sg[2]})
            y += 1
        ax.text(1.5, y - 0.45, tname + " tier", ha="left", va="bottom", fontsize=8.2, fontweight="bold", color=INK)
        y += 0.9
    deliv = df.Delivered_TrueCov.median()
    ax.axvline(deliv, color=MUTED, lw=1.0, zorder=1)
    ax.text(deliv - 1.2, y - 0.2, f"Clinical plan\n{deliv:.0f}%", ha="right", va="bottom", fontsize=7, color=INK2)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.2, color=INK)
    ax.set_xlim(0, 103)
    ax.set_ylim(-0.7, y + 0.9)
    ax.set_xlabel("Coverage (%)", fontsize=8.5, color=INK2)
    ax.set_title("A   Coverage: fixed plan vs plan conformed to the AI contour", loc="left", fontsize=9, fontweight="bold",
                 color=INK, pad=8, x=-0.9)
    leg = [Line2D([], [], marker="o", ls="", mfc="#ffffff", mec=INK2, mew=1.6, ms=6.5,
                  label="AI contour under the clinical plan (fixed plan)"),
           Line2D([], [], marker="o", ls="", color=INK2, ms=6.5, label="True target, plan conformed to AI contour (surrogate)")]
    ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(-0.9, -0.09), fontsize=6.8, frameon=False, ncol=1,
              handletextpad=0.3)
    style(ax)

    # ---- B: margin trade-off (Green) ---------------------------------------------------------
    bx = fig.add_subplot(gs[1])
    for arm, m, lab, col in SERIES:
        s = marg[(marg.Arm == arm) & (marg.Model == m) & (marg.Tier == "Tier 1: Green")].sort_values("Margin_mm")
        xs, ys = s.dBrainstem_Dmax_mean_Gy.values, s.Pct_TrueCov_ge95.values
        bx.plot(xs, ys, color=col, lw=2, solid_capstyle="round", zorder=3)
        bx.plot(xs, ys, "o", ms=6, color=col, mec="#ffffff", mew=1.5, zorder=4)
        for xv, yv, mg in zip(xs, ys, s.Margin_mm.values):
            if lab.startswith("hrT2 · Our") and mg > 0:  # right of the rightmost line, clear of other lines
                bx.annotate(f"{mg:g} mm", (xv, yv), xytext=(6, -3), textcoords="offset points", fontsize=6.5,
                            color=INK2, ha="left", va="center")
        bx.annotate(display(lab), (xs[0], ys[0]), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=6.8, color=INK)
    bx.set_xlim(-2.2, 5.5)
    bx.set_xticks([0, 1, 2, 3, 4])
    bx.axvline(0, color=BASE, lw=0.8, zorder=1)
    bx.text(4.9, 3, "Points along each line: margin\n0, 0.5, 1.0, 1.5 mm (left to right)", fontsize=6.5,
            color=INK2, ha="right", va="bottom")
    bx.set_ylim(0, 103)
    bx.set_xlabel("Brainstem Dmax increase, mean (Gy)", fontsize=8.5, color=INK2)
    bx.set_ylabel("Green-tier plans with true coverage ≥ 95% (%)", fontsize=8.5, color=INK2)
    bx.set_title("B   Green tier: margin on the AI contour", loc="left", fontsize=9, fontweight="bold", color=INK,
                 pad=8)
    style(bx)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(out / f"Figure_Dosimetry_FixedPlan_vs_Replanned.{ext}", dpi=300, bbox_inches="tight",
                    facecolor="#ffffff", **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    pd.DataFrame(rows).to_csv(R / "dosimetry/Figure_Dosimetry_PanelA_data.csv", index=False)
    print(f"-> {out / 'Figure_Dosimetry_FixedPlan_vs_Replanned.png'}")


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=2)
    ax.tick_params(axis="y", length=0, labelcolor=INK)


if __name__ == "__main__":
    main()

"""Supplementary figure — Step 0 site calibration (probability-threshold recalibration), test patients only.

A  Median volume ratio AI / reference, uncalibrated (t = 0.5, open circle) vs recalibrated (chosen t, filled
   circle), per output contour; mean DSC and median recall before -> after as text.
B  ceT1, original Green tier: share of plans with true-target coverage >= 95 % against the mean brainstem Dmax
   increase vs the reference-contour plan (surrogate re-planning). Line = uncalibrated contour with uniform margins
   0 / 0.5 / 1.0 / 1.5 mm; diamond = recalibrated contour, no margin.
C  The same for hrT2.

Criterion shown: DSCopt (threshold with maximum mean DSC on the 30 calibration patients); VolMatch values are in
`threshold_Summary_*.csv`. Palette as in the main figures (validated with the dataviz validator); hrT2 Kujawa takes
categorical slot 5 (#e87ba4). Every series is directly labelled (contrast and CVD relief); plotted values are
written to `Figure_S_Threshold_Calibration_data.csv`.

Usage: python fig_threshold_calibration.py --results <02_Results> --out-dir <03_Manuscript/Figures>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg.labels import display  # noqa: E402

A, B = "Arm A (ceT1 MRI)", "Arm B (T2 MRI)"
SERIES = [(A, "Kujawa", "ceT1 · Kujawa et al.", "#2a78d6"),
          (A, "Our_Model", "ceT1 · Our model", "#eb6834"),
          (B, "Kujawa", "hrT2 · Kujawa et al.", "#e87ba4"),
          (B, "Our_Model", "hrT2 · Our model", "#1baf7a"),
          (B, "Ensemble_Max", "hrT2 · Ensemble Max", "#eda100")]
CRIT, GREEN = "DSCopt", "Tier 1: Green"
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def style(ax, grid_axis="both"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=MUTED, labelsize=7.2, length=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    R = Path(args.results) / "site_calibration"
    geo = pd.read_csv(R / "threshold_Summary_Geometry.csv")
    geo = geo[geo.Criterion == CRIT]
    mar = pd.read_csv(R / "threshold_Summary_vs_Margins.csv")
    mar = mar[mar.Tier == GREEN]

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(7.4, 7.6), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.0], hspace=0.66, wspace=0.30)
    top = gs[0, :].subgridspec(1, 2, width_ratios=[1.0, 0.36], wspace=0.03)
    rows = []

    # ---- A: volume ratio dumbbell ------------------------------------------------------------
    ax = fig.add_subplot(top[0])
    tx = fig.add_subplot(top[1], sharey=ax)
    tx.axis("off")
    ys, labels = [], []
    for i, (arm, m, lab, col) in enumerate(SERIES):
        g = geo[(geo.Arm == arm) & (geo.Model == m)].iloc[0]
        y = len(SERIES) - 1 - i + (0.45 if arm == A else 0.0)
        ax.plot([g.VolRatio_median_base, g.VolRatio_median_new], [y, y], color=col, lw=2, solid_capstyle="round",
                zorder=3)
        ax.plot(g.VolRatio_median_base, y, "o", ms=7, mfc="#ffffff", mec=col, mew=1.8, zorder=4)
        ax.plot(g.VolRatio_median_new, y, "o", ms=7, color=col, mec="#ffffff", mew=1.2, zorder=5)
        tx.text(0.02, y, f"DSC {g.DSC_mean_base:.1f} → {g.DSC_mean_new:.1f}     recall {g.Recall_median_base:.2f}"
                f" → {g.Recall_median_new:.2f}", fontsize=7, color=INK2, va="center", ha="left",
                transform=tx.get_yaxis_transform())
        ys.append(y)
        labels.append(f"{display(lab)}  (t = {g.t:g}, n = {g.Test_n})")
        rows.append({"Panel": "A", "Series": lab, "t": g.t, "N": g.Test_n,
                     "VolRatio_median_base": g.VolRatio_median_base, "VolRatio_median_new": g.VolRatio_median_new,
                     "DSC_mean_base": g.DSC_mean_base, "DSC_mean_new": g.DSC_mean_new,
                     "Recall_median_base": g.Recall_median_base, "Recall_median_new": g.Recall_median_new})
    ax.axvline(1.0, color=MUTED, lw=1.0, zorder=1)
    ax.text(1.0, max(ys) + 0.55, "same volume as reference", fontsize=6.8, color=INK2, ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.15", fc="#ffffff", ec="none"), zorder=6)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.2, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.76, 1.04)
    ax.set_ylim(-0.6, max(ys) + 1.1)
    ax.set_xlabel("Volume ratio, AI / reference (median, test patients)", fontsize=8.2, color=INK2)
    ax.set_title("A   Geometry before and after threshold recalibration (test patients)", loc="left", fontsize=9,
                 fontweight="bold", color=INK, pad=8, x=-0.52)
    leg = [Line2D([], [], marker="o", ls="", mfc="#ffffff", mec=INK2, mew=1.6, ms=6.5, label="Uncalibrated (t = 0.5)"),
           Line2D([], [], marker="o", ls="", color=INK2, ms=6.5, label="Recalibrated (t chosen on 30 local patients)")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=6.8, frameon=False, ncol=2,
              handletextpad=0.3)
    style(ax, "x")
    ax.tick_params(axis="y", length=0, labelcolor=INK)

    # ---- B / C: Green-tier coverage vs brainstem cost ----------------------------------------
    for k, (arm, title) in enumerate([(A, "B   ceT1, Green tier"), (B, "C   hrT2, Green tier")]):
        bx = fig.add_subplot(gs[1, k])
        for s_arm, m, lab, col in SERIES:
            if s_arm != arm:
                continue
            b = mar[(mar.Arm == arm) & (mar.Model == m) & (mar.Contour == "base")].sort_values("Margin_mm")
            c = mar[(mar.Arm == arm) & (mar.Model == m) & (mar.Contour == CRIT) & (mar.Margin_mm == 0)].iloc[0]
            xs, yv = b.dBrainstem_Dmax_mean_Gy.values, b.Pct_TrueCov_ge95.values
            bx.plot(xs, yv, color=col, lw=1.6, solid_capstyle="round", zorder=3, alpha=0.9)
            bx.plot(xs, yv, "o", ms=5, color=col, mec="#ffffff", mew=1.2, zorder=4)
            bx.plot(c.dBrainstem_Dmax_mean_Gy, c.Pct_TrueCov_ge95, "D", ms=7.5, color=col, mec="#ffffff", mew=1.6,
                    zorder=6)
            right = (arm == B and m == "Our_Model")      # keep this label clear of the hrT2 Kujawa line
            bx.annotate(display(lab).split(" · ")[1], (xs[0], yv[0]), xytext=(6 if right else -5, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=6.8, color=INK)
            for mg, xv, yy, cov, ntc in zip(b.Margin_mm, xs, yv, b.TrueCov_median, b.NormalTissue_PIV_cc_median):
                rows.append({"Panel": "B" if arm == A else "C", "Series": lab, "Contour": "uncalibrated",
                             "Margin_mm": mg, "N": int(b.N.iloc[0]), "dBrainstem_Dmax_mean_Gy": xv,
                             "Pct_TrueCov_ge95": yy, "TrueCov_median": cov, "NormalTissue_PIV_cc_median": ntc})
            rows.append({"Panel": "B" if arm == A else "C", "Series": lab, "Contour": f"recalibrated ({CRIT})",
                         "Margin_mm": 0.0, "N": int(c.N), "dBrainstem_Dmax_mean_Gy": c.dBrainstem_Dmax_mean_Gy,
                         "Pct_TrueCov_ge95": c.Pct_TrueCov_ge95, "TrueCov_median": c.TrueCov_median,
                         "NormalTissue_PIV_cc_median": c.NormalTissue_PIV_cc_median})
        n = int(mar[(mar.Arm == arm)].N.iloc[0])
        bx.set_xlim(-1.4 if arm == A else -1.2, 5.0)
        bx.set_xticks([0, 1, 2, 3, 4])
        bx.set_ylim(0, 104)
        bx.axvline(0, color=BASE, lw=0.8, zorder=1)
        bx.set_xlabel("Brainstem Dmax increase vs reference plan,\nmean (Gy)", fontsize=8.2, color=INK2)
        if k == 0:
            bx.set_ylabel("Plans with true coverage ≥ 95% (%)", fontsize=8.2, color=INK2)
        bx.set_title(f"{title} (n = {n})", loc="left", fontsize=9, fontweight="bold", color=INK, pad=8)
        style(bx)
    leg = [Line2D([], [], marker="o", color=INK2, lw=1.6, ms=5, mec="#ffffff",
                  label="Uncalibrated contour + uniform margin 0 / 0.5 / 1.0 / 1.5 mm (left to right)"),
           Line2D([], [], marker="D", ls="", color=INK2, ms=7, mec="#ffffff", label="Recalibrated threshold, no margin")]
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, -0.025), fontsize=6.9, frameon=False, ncol=2,
               handletextpad=0.4)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(out / f"Figure_S_Threshold_Calibration.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff",
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    pd.DataFrame(rows).to_csv(R / "Figure_S_Threshold_Calibration_data.csv", index=False)
    print(f"-> {out / 'Figure_S_Threshold_Calibration.png'}")


if __name__ == "__main__":
    main()

"""Threshold-free comparison of QA scores: workload (share passed by the score) vs residual risk.

For each output contour set (sequence x model) the cases are accepted in order of a QA score
(most trustworthy first). At every distinct score value the accepted share and the rate of
expert-unacceptable (grade 3-4) and rejected (grade 4) contours among the accepted cases are
recorded (tie-aware: tied cases enter together, no arbitrary tie-breaking).

Scores compared (higher = more trustworthy):
  Concordance        training-free dual-model agreement; ordered by inter-model HD95 (rounded to
                     0.01 mm), ties broken by inter-model DSC (both quantities define the tiers)
  Concordance DSC    inter-model DSC only (supplement)
  Single-model conf. mean foreground probability of the output model (conf_fg)
  Meta-learner       supervised XGBoost P(good contour), trained on ceT1 development data
  No triage          constant (overall rate)
Summaries: AUROC for unacceptable / reject, AURC (mean residual unacceptable rate over the curve),
largest share accepted with zero rejects; paired bootstrap (2000) CIs for AUROC differences.
Also: robustness of the zero-reject property of the Green tier to its two thresholds.

Usage: python qa_risk_coverage.py --results <02_Results> --fig-dir <03_Manuscript/Figures>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg.labels import display  # noqa: E402

SCORES = ["Concordance", "Concordance DSC", "Single-model conf.", "Meta-learner"]
COLOR = {"Concordance": "#2a78d6", "Meta-learner": "#eb6834", "Single-model conf.": "#1baf7a"}
STYLE = {"Concordance": "-", "Meta-learner": "--", "Single-model conf.": (0, (1.2, 1.6))}
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MAIN = ["ceT1 · Kujawa et al.", "hrT2 · Ensemble Max"]
SUPP = ["ceT1 · Our model", "hrT2 · Our model"]


def load(results: Path) -> pd.DataFrame:
    g = pd.read_csv(results / "expert_review/Expert_Grading_Long.csv")
    q = pd.read_csv(results / "external_geometric/Master_Full_Geometric_QA_Report.csv")
    parts = []
    for lab, sub in g.groupby("Label"):
        m, arm = sub.Model.iloc[0], sub.Arm.iloc[0]
        s = sub.merge(q[q.Arm == arm][["Case_ID", "DualModel_HD95_inter_mm", f"{m}_feat_conf_fg"]], on="Case_ID")
        s["Concordance"] = -s["DualModel_HD95_inter_mm"].round(2) + 1e-3 * s["DSC_inter"]
        s["Concordance DSC"] = s["DSC_inter"]
        s["Single-model conf."] = s[f"{m}_feat_conf_fg"]
        s["Meta-learner"] = s["Meta_Prob"]
        s["Unacceptable"] = (s.Grade >= 3).astype(int)
        s["Reject"] = (s.Grade == 4).astype(int)
        parts.append(s[["Label", "Case_ID", "Grade", "Gate_Tier", "Unacceptable", "Reject"] + SCORES])
    return pd.concat(parts, ignore_index=True)


def curve(score: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Accept cases with score >= t for every distinct t (descending)."""
    rows = []
    for t in np.unique(score)[::-1]:
        acc = score >= t
        rows.append({"accepted_pct": 100 * acc.mean(), "risk_pct": 100 * y[acc].mean(), "n_bad": int(y[acc].sum())})
    return pd.DataFrame(rows)


def aurc(score, y) -> float:
    """Mean residual risk over coverage (tie-aware: each case contributes its group's rate)."""
    c = curve(score, y)
    cov = np.r_[0.0, c.accepted_pct.values] / 100.0
    return float(np.sum(np.diff(cov) * c.risk_pct.values) / cov[-1])


def max_safe(score, y_rej) -> float:
    c = curve(score, y_rej)
    ok = c[c.n_bad == 0]
    return float(ok.accepted_pct.max()) if len(ok) else 0.0


def auroc(score, y):
    return roc_auc_score(y, -score) if 0 < y.sum() < len(y) else np.nan


def summarise(df: pd.DataFrame, n_boot=2000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for lab, s in df.groupby("Label"):
        for sc in SCORES:
            x = s[sc].values.astype(float)
            r = {"Setting": lab, "Score": sc, "N": len(s), "Base_unacceptable_pct": 100 * s.Unacceptable.mean(),
                 "N_reject": int(s.Reject.sum()),
                 "AUROC_unacceptable": auroc(x, s.Unacceptable.values), "AUROC_reject": auroc(x, s.Reject.values),
                 "AURC_unacceptable_pct": aurc(x, s.Unacceptable.values),
                 "MaxAccepted_zero_rejects_pct": max_safe(x, s.Reject.values)}
            if sc != "Concordance":  # paired bootstrap of AUROC(Concordance) - AUROC(score)
                ref = s["Concordance"].values.astype(float)
                for endpoint in ("Unacceptable", "Reject"):
                    y = s[endpoint].values
                    d = []
                    for _ in range(n_boot):
                        i = rng.integers(0, len(s), len(s))
                        if 0 < y[i].sum() < len(i):
                            d.append(auroc(ref[i], y[i]) - auroc(x[i], y[i]))
                    r[f"dAUROC_{endpoint}_Concordance_minus_this"] = auroc(ref, y) - auroc(x, y)
                    r[f"dAUROC_{endpoint}_CI_low"], r[f"dAUROC_{endpoint}_CI_high"] = np.quantile(d, [0.025, 0.975])
            rows.append(r)
    return pd.DataFrame(rows)


def threshold_robustness(results: Path) -> pd.DataFrame:
    g = pd.read_csv(results / "expert_review/Expert_Grading_Long.csv")
    q = pd.read_csv(results / "external_geometric/Master_Full_Geometric_QA_Report.csv")
    rows = []
    for lab, sub in g.groupby("Label"):
        s = sub.merge(q[q.Arm == sub.Arm.iloc[0]][["Case_ID", "DualModel_HD95_inter_mm"]], on="Case_ID")
        for dsc_t in (0.80, 0.85, 0.90, 0.95):
            for hd_t in (1.0, 1.5, 2.0, 2.5, 3.0):
                green = (s.DSC_inter >= dsc_t) & (s.DualModel_HD95_inter_mm <= hd_t + 1e-6)
                rows.append({"Setting": lab, "Green_DSC_min": dsc_t, "Green_HD95_max_mm": hd_t,
                             "Green_pct": 100 * green.mean(), "Rejects_in_Green": int((s.Grade[green] == 4).sum()),
                             "Unacceptable_in_Green_pct": 100 * (s.Grade[green] >= 3).mean() if green.any() else np.nan})
    return pd.DataFrame(rows)


MIN_ACCEPTED = 5  # curves start once 5 cases are accepted (avoids 1-2-case noise at the origin)
YMAX = {("ceT1", "Unacceptable"): 12, ("ceT1", "Reject"): 6, ("hrT2", "Unacceptable"): 70, ("hrT2", "Reject"): 25}
LABEL_POS = {("ceT1", "Unacceptable"): (40, 6.5), ("ceT1", "Reject"): (40, 3.2),
             ("hrT2", "Unacceptable"): (72, 12), ("hrT2", "Reject"): (24, 5.5)}


def panel(ax, s: pd.DataFrame, endpoint: str, title: str | None):
    seq = "hrT2" if "hrT2" in s.Label.iloc[0] else "ceT1"
    base = 100 * s[endpoint].mean()
    ax.axhline(base, color=MUTED, lw=1.0, zorder=1)
    ax.text(101, base, "No triage", ha="left", va="center", fontsize=7, color=INK2)
    top = base
    for sc in ["Concordance", "Single-model conf.", "Meta-learner"]:
        c = curve(s[sc].values.astype(float), s[endpoint].values)
        c = c[c.accepted_pct >= 100 * MIN_ACCEPTED / len(s)]
        top = max(top, float(c.risk_pct.max()))
        ax.step(c.accepted_pct, c.risk_pct, where="post", color=COLOR[sc], lw=2.0, ls=STYLE[sc],
                solid_capstyle="round", zorder=3)
    green = s.Gate_Tier == "Tier 1: Green"  # pre-specified Green tier operating point
    gx, gy = 100 * green.mean(), 100 * s.loc[green, endpoint].mean()
    ax.plot([gx], [gy], "o", ms=7, color=COLOR["Concordance"], mec="#ffffff", mew=2, zorder=5)
    what = "need editing" if endpoint == "Unacceptable" else "rejected"
    ymax = YMAX[(seq, endpoint)]
    if base > 0.9 * ymax:  # the no-triage line would be cut off (higher error rate): widen the axis to show it
        step = 2 if seq == "ceT1" else 5
        ymax = step * int(np.ceil(1.15 * max(base, top) / step))
    lx, ly = LABEL_POS[(seq, endpoint)]
    if ymax != YMAX[(seq, endpoint)] and endpoint == "Unacceptable":
        ly = 0.72 * ymax  # keep the label between the curves and the no-triage line
    ax.annotate(f"Green tier: {gx:.0f}% passed,\n{gy:.0f}% {what}",
                (gx, gy), xytext=(lx, ly), textcoords="data", ha="center", fontsize=7, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7, "shrinkB": 5})
    ax.set_xlim(0, 100)
    ax.set_ylim(0, ymax)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=2)
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, color=INK, fontweight="bold")


def figure(df: pd.DataFrame, labels, out: Path, name: str):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), dpi=300, sharex=True)
    for j, lab in enumerate(labels):
        s = df[df.Label == lab]
        panel(axes[0, j], s, "Unacceptable", f"{'AB'[j]}   {display(lab)}")
        panel(axes[1, j], s, "Reject", None)
    axes[0, 0].set_ylabel("Needs editing among passed (%)\n(expert grade 3–4)", fontsize=8, color=INK2)
    axes[1, 0].set_ylabel("Rejected among passed (%)\n(expert grade 4)", fontsize=8, color=INK2)
    for ax in axes[1]:
        ax.set_xlabel("Contours passed by the QA score (%)", fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], color=COLOR[k], lw=2, ls=STYLE[k]) for k in COLOR] + \
              [plt.Line2D([], [], color=MUTED, lw=1)]
    names = ["Dual-model concordance (training-free)", "Supervised meta-learner", "Single-model confidence",
             "No triage"]
    order = [0, 2, 1, 3]
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="upper center", ncol=2, frameon=False,
               fontsize=7.8, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="#ffffff",
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--fig-dir", required=True)
    args = ap.parse_args(argv)
    res = Path(args.results)
    df = load(res)
    (res / "extra").mkdir(exist_ok=True)
    summarise(df).to_csv(res / "extra/QA_RiskCoverage_Summary.csv", index=False)
    curves = []
    for lab, s in df.groupby("Label"):
        for sc in SCORES:
            for ep in ("Unacceptable", "Reject"):
                c = curve(s[sc].values.astype(float), s[ep].values)
                curves.append(c.assign(Setting=lab, Score=sc, Endpoint=ep))
    pd.concat(curves).to_csv(res / "extra/QA_RiskCoverage_Curves.csv", index=False)
    threshold_robustness(res).to_csv(res / "extra/Green_Threshold_Robustness.csv", index=False)
    figure(df, MAIN, Path(args.fig_dir), "Figure_QA_Workload_vs_Risk")
    figure(df, SUPP, Path(args.fig_dir), "FigureS_QA_Workload_vs_Risk_OurModel")
    print("done")


if __name__ == "__main__":
    main()

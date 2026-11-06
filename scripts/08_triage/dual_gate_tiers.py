"""Dual-model spatial concordance gate: tier assignment, per-tier accuracy, threshold sweep.

Tier rule (Methods): Red if DSC_inter < 0.70 or HD95_inter > 3.5 mm; Green if DSC_inter >= 0.90
and HD95_inter <= 1.5 mm; otherwise Yellow. DSC_inter / HD95_inter compare our model with
Kujawa et al. on the same scan (no reference contour needed).

Input : Master_Full_Geometric_QA_Report.csv (from 07_external_eval/run_external_pipeline.py)
Output: Dual_Model_Gate_Tiers_PerCase.csv
        Dual_Model_Gate_Tier_Detailed_Statistics.csv
        Dual_Model_Gate_Threshold_Exploration_Grid.csv

Usage: python dual_gate_tiers.py --qa-csv <...> --out-dir <...>
"""
from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, triage  # noqa: E402

METRICS = [("DSC", 100.0), ("HD95_mm", 1.0), ("ASSD_mm", 1.0), ("NSD_1mm_pct", 1.0), ("RVE_pct", 1.0),
           ("Abs_Vol_Diff_cc", 1.0), ("Jaccard_IoU", 1.0), ("Precision_PPV", 1.0), ("Recall_TPR", 1.0)]
ARM_MODELS = {cases.ARM_A: ["Our_Model", "Kujawa"], cases.ARM_B: ["Our_Model", "Kujawa", "Ensemble_Max"]}

GREEN_GRID = [(0.95, 1.0), (0.92, 1.2), (0.90, 1.5), (0.88, 2.0), (0.85, 2.0)]
RED_GRID = [(0.75, 3.0), (0.70, 3.5), (0.65, 4.0), (0.60, 5.0)]


def assign_tiers(df: pd.DataFrame, **thr) -> pd.Series:
    return pd.Series([triage.concordance_tier(d, h, **thr)
                      for d, h in zip(df["DualModel_DSC_inter"], df["DualModel_HD95_inter_mm"])], index=df.index)


def tier_statistics(df: pd.DataFrame, cohort: str, models: list[str]) -> list[dict]:
    rows = []
    for tier in triage.TIERS:
        sub = df[df["Gate_Tier"] == tier]
        for m in models:
            if f"{m}_DSC" not in sub.columns:
                continue
            row = {"Cohort": cohort, "Tier": tier, "Action": triage.TIER_ACTION[tier], "Model": m,
                   "N_Cases": len(sub), "Pct_Cohort": 100.0 * len(sub) / len(df)}
            for key, scale in METRICS:
                s = sub[f"{m}_{key}"] * scale
                row[f"{key}_Mean"] = float(s.mean()) if len(s) else np.nan
                row[f"{key}_SD"] = float(s.std(ddof=1)) if len(s) > 1 else (0.0 if len(s) else np.nan)
                row[f"{key}_Median"] = float(s.median()) if len(s) else np.nan
                row[f"{key}_Q1"] = float(s.quantile(0.25)) if len(s) else np.nan
                row[f"{key}_Q3"] = float(s.quantile(0.75)) if len(s) else np.nan
            rows.append(row)
    return rows


def threshold_grid(df: pd.DataFrame, cohort: str, model: str) -> list[dict]:
    rows = []
    for (gd, gh), (rd, rh) in product(GREEN_GRID, RED_GRID):
        t = assign_tiers(df, green_dsc=gd, green_hd=gh, red_dsc=rd, red_hd=rh)
        row = {"Cohort": cohort, "Evaluated_Model": model, "Green_Threshold": f"DSC>={gd:.2f} & HD<={gh:.1f}mm",
               "Red_Threshold": f"DSC<{rd:.2f} | HD>{rh:.1f}mm"}
        for name, tier in zip(["Tier1_Green", "Tier2_Yellow", "Tier3_Red"], triage.TIERS):
            sub = df[t == tier]
            row[f"{name}_N"], row[f"{name}_Pct"] = len(sub), 100.0 * len(sub) / len(df)
            for stat, fn in [("Mean", "mean"), ("Med", "median")]:
                row[f"{name}_DSC_{stat}"] = getattr(sub[f"{model}_DSC"] * 100.0, fn)() if len(sub) else np.nan
                row[f"{name}_HD95_{stat}"] = getattr(sub[f"{model}_HD95_mm"], fn)() if len(sub) else np.nan
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.qa_csv)
    df["Gate_Tier"] = assign_tiers(df)
    df[["Arm", "Case_ID", "Is_Bilateral_7", "DualModel_DSC_inter", "DualModel_HD95_inter_mm",
        "DualModel_ASSD_inter_mm", "Gate_Tier"]].to_csv(out / "Dual_Model_Gate_Tiers_PerCase.csv", index=False)

    stats, grid = [], []
    for arm, models in ARM_MODELS.items():
        sub = df[df["Arm"] == arm]
        stats += tier_statistics(sub, arm, models)
        grid += threshold_grid(sub, arm, "Ensemble_Max" if arm == cases.ARM_B else "Our_Model")
        counts = sub["Gate_Tier"].value_counts()
        print(f"{arm} (N={len(sub)}): " + ", ".join(f"{t}: {counts.get(t, 0)}" for t in triage.TIERS))
    stats += tier_statistics(df, "Combined (All Cases)", ["Our_Model", "Kujawa", "Ensemble_Max"])
    grid += threshold_grid(df, "Combined (All Cases)", "Our_Model")
    pd.DataFrame(stats).to_csv(out / "Dual_Model_Gate_Tier_Detailed_Statistics.csv", index=False)
    pd.DataFrame(grid).to_csv(out / "Dual_Model_Gate_Threshold_Exploration_Grid.csv", index=False)
    print(f"Wrote tier tables to {out}")


if __name__ == "__main__":
    main()

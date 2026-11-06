"""Dosimetric endpoints by QA triage tier (mean, SD, median, IQR), anti-aliased (G75) masks.

Input : --dosimetry-csv   output of run_dosimetry.py
        --tiers-csv       per-case tiers; column given by --tier-col
                          (final: Dual_Model_Gate_Tiers_PerCase.csv / Gate_Tier;
                           legacy: Master_Full_Geometric_QA_Report.csv / DualModel_Triage_Tier)
Output: --out  long table: Arm, Tier, Model, Metric_Type, Metric, N, Mean, SD, Median, Q1, Q3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, triage  # noqa: E402

CONFORMITY = ["Vol_cc", "Coverage", "Selectivity", "PCI", "RTOG_CI", "GI"]
DOSE = ["Dmin", "Dmean", "Dmax", "D99", "D95", "D90", "D50"]
ARM_MODELS = {cases.ARM_A: ["GT", "Our_Model", "Kujawa"], cases.ARM_B: ["GT", "Our_Model", "Kujawa", "Ensemble_Max"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dosimetry-csv", required=True)
    ap.add_argument("--tiers-csv", required=True)
    ap.add_argument("--tier-col", default="Gate_Tier")
    ap.add_argument("--variant", default="G75", choices=["G75", "Raw"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    dos = pd.read_csv(args.dosimetry_csv)
    tiers = pd.read_csv(args.tiers_csv)[["Case_ID", "Arm", args.tier_col]].rename(columns={args.tier_col: "Tier"})
    df = dos.merge(tiers, on=["Case_ID", "Arm"], how="inner")
    rows = []
    for arm, models in ARM_MODELS.items():
        a = df[df["Arm"] == arm]
        for tier in ["All"] + triage.TIERS:
            sub = a if tier == "All" else a[a["Tier"] == tier]
            for m in models:
                for mtype, names in (("Conformity", CONFORMITY), ("Dose", DOSE)):
                    for k in names:
                        col = f"{m}_{args.variant}_{k}"
                        if col not in sub:
                            continue
                        s = sub[col].dropna()
                        rows.append({"Arm": arm, "Tier": tier, "Model": m, "Metric_Type": mtype, "Metric": k,
                                     "N": len(s), "Pct_Arm": 100.0 * len(sub) / max(len(a), 1),
                                     "Mean": s.mean(), "SD": s.std(ddof=1) if len(s) > 1 else 0.0,
                                     "Median": s.median(), "Q1": s.quantile(0.25), "Q3": s.quantile(0.75)})
        print(f"{arm}: N={len(a)}  " + "  ".join(f"{t.split(': ')[1]}={int((a['Tier'] == t).sum())}" for t in triage.TIERS))
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

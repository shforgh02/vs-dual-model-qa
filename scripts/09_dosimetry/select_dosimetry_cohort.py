"""Decide which plans enter the dosimetric analysis: does the exported RTDOSE reproduce the plan?

For every case we recompute, from the exported RTDOSE and the clinical reference contour, the
values the treatment-planning system reported for the clinical plan, and compare:
  * gradient index (V50%Rx / VRx)  -- depends only on dose grid and prescription
  * coverage of the reference      -- dose grid + contour
  * selectivity                    -- dose grid + contour
A plan is included if all available comparisons agree within the pre-set tolerances below;
otherwise it is excluded as "RTDOSE inconsistent with the clinical plan". Cases without TPS
values are included only if they pass plausibility checks (reference coverage >= 90 %,
2.0 <= GI <= 4.5) and are flagged for a sensitivity analysis.

Simultaneous bilateral plans (PIV covering both sides) are detected separately: selectivity of
the treated-side reference far below the TPS value while GI agrees.

Input : --dosimetry-csv (run_dosimetry.py output, one row per arm x case), --tps-csv (private
        de-identified table with TPS_Coverage_pct, TPS_Selectivity_pct, TPS_GI)
Output: --out  Dosimetry_Cohort_Selection.csv  (one row per case; Include, Reason, deltas)
        --exclusions dosimetry_exclusions.csv   (Case_ID, Reason)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

TOL_COV_PP = 5.0     # percentage points
TOL_SEL_PP = 10.0    # percentage points
TOL_GI = 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dosimetry-csv", required=True)
    ap.add_argument("--tps-csv", required=True)
    ap.add_argument("--variant", default="G75")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclusions", required=True)
    args = ap.parse_args(argv)

    dos = pd.read_csv(args.dosimetry_csv)
    dos = dos.sort_values("Arm").drop_duplicates("Case_ID")  # dose and reference are the same in both arms
    tps = pd.read_csv(args.tps_csv)[["Case_ID", "TPS_Coverage_pct", "TPS_Selectivity_pct", "TPS_GI", "TPS_Volume_cc"]]
    df = dos.merge(tps, on="Case_ID", how="left")
    v = args.variant
    df["Delta_Cov_vs_TPS"] = df[f"GT_{v}_Coverage"] - df["TPS_Coverage_pct"]
    df["Delta_Sel_vs_TPS"] = df[f"GT_{v}_Selectivity"] - df["TPS_Selectivity_pct"]
    df["Delta_GI_vs_TPS"] = df[f"GT_{v}_GI"] - df["TPS_GI"]
    df["Delta_Vol_vs_TPS"] = df[f"GT_{v}_Vol_cc"] - df["TPS_Volume_cc"]

    inc, why = [], []
    for _, r in df.iterrows():
        has_tps = pd.notna(r["TPS_Coverage_pct"])
        if not has_tps:
            ok = r[f"GT_{v}_Coverage"] >= 90 and 2.0 <= r[f"GT_{v}_GI"] <= 4.5
            inc.append(bool(ok))
            why.append("No TPS values; plausibility checks passed (sensitivity analysis)" if ok
                       else "No TPS values; implausible recomputed plan metrics")
            continue
        gi_ok = pd.isna(r["TPS_GI"]) or abs(r["Delta_GI_vs_TPS"]) <= TOL_GI
        cov_ok = abs(r["Delta_Cov_vs_TPS"]) <= TOL_COV_PP
        sel_ok = abs(r["Delta_Sel_vs_TPS"]) <= TOL_SEL_PP
        if gi_ok and cov_ok and sel_ok:
            inc.append(True)
            why.append("Agrees with TPS")
        elif gi_ok and r[f"GT_{v}_Coverage"] < 10:
            inc.append(False)
            why.append("Exported dose does not cover the reference (dose of a plan for another target, e.g. contralateral side)")
        elif gi_ok and cov_ok and r["Delta_Sel_vs_TPS"] < -TOL_SEL_PP:
            inc.append(False)
            why.append("Selectivity far below TPS with matching GI: PIV includes another target (bilateral or multi-target plan)")
        else:
            failed = [n for n, ok in (("GI", gi_ok), ("coverage", cov_ok), ("selectivity", sel_ok)) if not ok]
            inc.append(False)
            why.append("RTDOSE inconsistent with clinical plan (" + ", ".join(failed) + ")")
    df["Include"], df["Reason"] = inc, why
    keep = ["Case_ID", "Include", "Reason", "Rx_Dose_Gy", "Rx_Source", "Dose_Frame", "Geometry_Match",
            f"GT_{v}_Coverage", "TPS_Coverage_pct", "Delta_Cov_vs_TPS", f"GT_{v}_Selectivity", "TPS_Selectivity_pct",
            "Delta_Sel_vs_TPS", f"GT_{v}_GI", "TPS_GI", "Delta_GI_vs_TPS", f"GT_{v}_Vol_cc", "TPS_Volume_cc",
            "Delta_Vol_vs_TPS"]
    df[[c for c in keep if c in df]].to_csv(args.out, index=False)
    df.loc[~df["Include"], ["Case_ID", "Reason"]].to_csv(args.exclusions, index=False)
    print(f"{int(df.Include.sum())} / {len(df)} plans included")
    print(df["Reason"].value_counts().to_string())


if __name__ == "__main__":
    main()

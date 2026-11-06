"""Regression check: does the refactored code (legacy mode) reproduce the Sep-2026 results?

Compares, case by case and column by column:
  1. Master_All_Cases_Benchmark.csv      (per-strategy DSC / HD95)
  2. Master_Full_Geometric_QA_Report.csv (all metrics, concordance, 24 QA features)
  3. Detailed_Per_Blob_Master.csv        (blob-gate probabilities and ranks)
  4. Final masks, voxel by voxel         (<case>_<model>_Final vs old *_Prediction_<model>_Clean)
  5. Meta-learner outputs                (internal OOF and external probabilities / tiers)
  6. Dosimetry                           (tolerance: old registration was unseeded)
Writes a Markdown report and a CSV of every mismatch.

Usage: python check_regression.py --old-root "<folder with the original notebook outputs>" \
          --new-run "<work_dir>/legacy_regression" --report <REGRESSION_REPORT.md>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

RTOL, ATOL = 1e-6, 1e-9


def compare_tables(old: pd.DataFrame, new: pd.DataFrame, keys: list[str], name: str, skip=()):
    cols = [c for c in old.columns if c not in keys and c not in skip]
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    only_old = int((m["_merge"] == "left_only").sum())
    only_new = int((m["_merge"] == "right_only").sum())
    m = m[m["_merge"] == "both"]
    bad, missing = [], []
    for c in cols:
        if f"{c}_new" not in m:
            missing.append(c)
            continue
        a, b = m[f"{c}_old"], m[f"{c}_new"]
        if a.dtype == object or b.dtype == object:
            neq = a.astype(str) != b.astype(str)
        else:
            a, b = a.astype(float), b.astype(float)
            both_nan = a.isna() & b.isna()
            neq = ~both_nan & ~np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=False)
        for i in np.where(neq)[0]:
            r = m.iloc[i]
            bad.append({"table": name, **{k: r[k] for k in keys}, "column": c, "old": r[f"{c}_old"], "new": r[f"{c}_new"]})
    summary = {"table": name, "rows_compared": len(m), "rows_only_old": only_old, "rows_only_new": only_new,
               "columns_compared": len(cols) - len(missing), "columns_missing_in_new": len(missing),
               "cells_compared": len(m) * (len(cols) - len(missing)), "mismatched_cells": len(bad)}
    return summary, bad, missing


def compare_masks(old_root: Path, new_run: Path):
    rows = []
    for arm in ("ArmA_ceT1", "ArmB_hrT2"):
        for cdir in sorted((new_run / "cases" / arm).iterdir()):
            cid = cdir.name
            pairs = [(cdir / f"{cid}_GT.nii.gz", old_root / arm / cid / f"{cid}_GT.nii.gz", "GT")]
            for f in cdir.glob(f"{cid}_*_Final.nii.gz"):
                model = f.name[len(cid) + 1:-len("_Final.nii.gz")]
                pairs.append((f, old_root / arm / cid / f"{cid}_Prediction_{model}_Clean.nii.gz", model))
            for new_f, old_f, model in pairs:
                if not old_f.exists():
                    continue
                a = sitk.GetArrayFromImage(sitk.ReadImage(str(old_f))) > 0
                b = sitk.GetArrayFromImage(sitk.ReadImage(str(new_f))) > 0
                rows.append({"Arm": arm, "Case_ID": cid, "Mask": model, "Identical": bool(np.array_equal(a, b)),
                             "Voxels_Differing": int(np.sum(a ^ b)), "Voxels_Old": int(a.sum())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-root", required=True)
    ap.add_argument("--old-meta-dir", default=None, help="old Final_Evaluation_MetaLearner_Results")
    ap.add_argument("--new-run", required=True)
    ap.add_argument("--new-meta-dir", default=None)
    ap.add_argument("--new-dosimetry", default=None)
    ap.add_argument("--skip-masks", action="store_true")
    ap.add_argument("--report", required=True)
    args = ap.parse_args(argv)
    old_root, new_run = Path(args.old_root), Path(args.new_run)

    summaries, mismatches, notes = [], [], []
    for fname, keys, skip in [("Master_All_Cases_Benchmark.csv", ["Arm", "Case_ID"], ()),
                              ("Master_Full_Geometric_QA_Report.csv", ["Arm", "Case_ID"], ("DualModel_Action",)),
                              ("Detailed_Per_Blob_Master.csv", ["Arm", "Model", "Case_ID", "Blob_ID"], ())]:
        s, bad, missing = compare_tables(pd.read_csv(old_root / fname), pd.read_csv(new_run / fname), keys, fname, skip)
        summaries.append(s)
        mismatches += bad
        if missing:
            notes.append(f"{fname}: columns absent in new output: {missing[:10]}")

    if args.old_meta_dir and args.new_meta_dir:
        om, nm = Path(args.old_meta_dir), Path(args.new_meta_dir)
        o = pd.read_csv(om / "internal_oof_triage_results.csv")
        n = pd.read_csv(nm / "internal_oof_triage_results.csv")
        for col in ("Pred_Prob",):
            d = np.abs(o[col].values - n[col].values)
            summaries.append({"table": f"meta internal OOF {col}", "rows_compared": len(o),
                              "mismatched_cells": int(np.sum(d > 1e-6)), "max_abs_diff": float(d.max())})
        tier_map = {"GREEN (Autonomous Pass)": "Tier 1: Green", "YELLOW (Minor Review)": "Tier 2: Yellow",
                    "RED (Immediate Review)": "Tier 3: Red"}
        summaries.append({"table": "meta internal OOF tier", "rows_compared": len(o),
                          "mismatched_cells": int((o["Triage_Tier"].map(tier_map) != n["Triage_Tier"]).sum())})
        for arm_file in ("external_Arm_A_ceT1_MRI_triage_results.csv", "external_Arm_B_T2_MRI_triage_results.csv"):
            o = pd.read_csv(om / arm_file)
            n = pd.read_csv(nm / arm_file)
            mm = o.merge(n, on=["case_id", "Model"], suffixes=("_old", "_new"))
            d = np.abs(mm["Pred_Prob_old"] - mm["Pred_Prob_new"])
            summaries.append({"table": f"meta {arm_file} Pred_Prob", "rows_compared": len(mm),
                              "mismatched_cells": int(np.sum(d > 1e-6)), "max_abs_diff": float(d.max())})
            summaries.append({"table": f"meta {arm_file} tier", "rows_compared": len(mm),
                              "mismatched_cells": int((mm["Triage_Tier_old"].map(tier_map) != mm["Triage_Tier_new"]).sum())})

    dos_note = None
    if args.new_dosimetry:
        o = pd.read_csv(old_root / "Final_Dosimetry_Benchmark_Clean.csv")
        n = pd.read_csv(args.new_dosimetry)
        mm = o.merge(n, on=["Arm", "Case_ID"], suffixes=("_old", "_new"))
        lines = []
        for m in ("GT", "Our_Model", "Kujawa", "Ensemble_Max"):
            for k in ("Vol_cc", "Coverage", "Selectivity", "PCI", "D95"):
                c = f"{m}_G75_{k}"
                if f"{c}_old" in mm and f"{c}_new" in mm:
                    d = (mm[f"{c}_new"] - mm[f"{c}_old"]).abs()
                    lines.append(f"| {c} | {d.notna().sum()} | {d.median():.4f} | {d.quantile(0.95):.4f} | {d.max():.4f} |")
        dos_note = (f"Dosimetry rows matched: {len(mm)} (old {len(o)}, new {len(n)}).\n\n"
                    "| metric | n | median abs diff | 95th pct | max |\n|---|---|---|---|---|\n" + "\n".join(lines))

    mask_df = None if args.skip_masks else compare_masks(old_root, new_run)

    rep = Path(args.report)
    pd.DataFrame(mismatches).to_csv(rep.with_suffix(".mismatches.csv"), index=False)
    if mask_df is not None:
        mask_df.to_csv(rep.with_suffix(".masks.csv"), index=False)
    with open(rep, "w", encoding="utf-8") as f:
        f.write("# Regression report: refactored code (legacy mode) vs Sep-2026 outputs\n\n")
        f.write(f"Tolerance: rtol = {RTOL}, atol = {ATOL}.\n\n## Tables\n\n")
        f.write(pd.DataFrame(summaries).to_markdown(index=False) + "\n\n")
        if mask_df is not None:
            n_id = int(mask_df["Identical"].sum())
            f.write(f"## Masks\n\n{n_id} / {len(mask_df)} masks voxel-identical.\n\n")
            bad = mask_df[~mask_df["Identical"]]
            if len(bad):
                f.write(bad.to_markdown(index=False) + "\n\n")
        if dos_note:
            f.write("## Dosimetry (old registration used unseeded random sampling, so small differences are expected)\n\n")
            f.write(dos_note + "\n\n")
        if notes:
            f.write("## Notes\n\n" + "\n".join(f"- {x}" for x in notes) + "\n")
    print(open(rep, encoding="utf-8").read())


if __name__ == "__main__":
    main()

"""Checks requested by the internal pre-submission review (aggregate outputs only).

1. Reference volume vs the volume reported by the planning system (GammaPlan): raw rasterised
   RTSTRUCT vs calibrated reference (MRI grid) vs calibrated reference on the dose grid (nearest
   neighbour and G75 anti-aliased).                                   -> Reference_Volume_vs_TPS.csv
2. Treatment-regimen decision (single fraction vs hypofractionated): AUC of reference and AI volumes,
   and agreement of a volume cut-off (Youden, fitted on the reference volume) applied to AI volumes.
                                                                        -> Regimen_From_Contours.csv
3. 12-month radiological status (enlargement / stable / shrinkage > 20 %): do baseline reference
   features predict it? (decides whether an outcome analysis is meaningful)  -> Status12m_Predictors.csv
4. Graded (boundary-recovered) vs reported (final) masks: dosimetric differences and agreement of
   the concordance tier.                                         -> Graded_vs_Reported_Sensitivity.csv

Usage: python review_response_checks.py --results <02_Results> --rx-csv <private/rx_dose.csv>
                                        [--clinical-csv <private clinical sheet, for item 3 only>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score, roc_curve


def auc_abs(y, x):
    m = pd.notna(x)
    a = roc_auc_score(np.asarray(y)[m], np.asarray(x)[m])
    return max(a, 1 - a), ("+" if a >= 0.5 else "-"), int(m.sum())


def ref_vs_tps(res: Path, rx: pd.DataFrame) -> pd.DataFrame:
    mor = pd.read_csv(res / "extra/Case_Morphometry.csv")
    dos = pd.read_csv(res / "dosimetry/Dosimetry_PerCase_Included.csv")
    a = mor[mor.Arm.str.contains("ceT1")][["Case_ID", "GT_Vol_cc", "GTraw_Vol_cc"]]
    a = a.merge(rx[["Case_ID", "TPS_Volume_cc"]], on="Case_ID").merge(
        dos[dos.Arm.str.contains("ceT1")][["Case_ID", "GT_Raw_Vol_cc", "GT_G75_Vol_cc"]], on="Case_ID", how="left")
    a = a.dropna(subset=["TPS_Volume_cc"])
    rows = []
    for col, lab in [("GTraw_Vol_cc", "Raw rasterised RTSTRUCT (MRI grid)"),
                     ("GT_Vol_cc", "Calibrated reference (MRI grid; primary reference)"),
                     ("GT_Raw_Vol_cc", "Calibrated reference on dose grid (nearest neighbour)"),
                     ("GT_G75_Vol_cc", "Calibrated reference on dose grid (G75 anti-aliased; dosimetry)")]:
        s = a.dropna(subset=[col])
        d = s[col] - s.TPS_Volume_cc
        rel = 100 * d / s.TPS_Volume_cc
        rows.append({"Reference": lab, "N": len(s), "Bias_cc": d.mean(), "LoA_low_cc": d.mean() - 1.96 * d.std(),
                     "LoA_high_cc": d.mean() + 1.96 * d.std(), "Median_rel_pct": rel.median(),
                     "Rel_Q1_pct": rel.quantile(.25), "Rel_Q3_pct": rel.quantile(.75),
                     "ICC_proxy_Pearson_r": np.corrcoef(s[col], s.TPS_Volume_cc)[0, 1]})
    return pd.DataFrame(rows)


def regimen(res: Path, rx: pd.DataFrame) -> pd.DataFrame:
    mor = pd.read_csv(res / "extra/Case_Morphometry.csv")
    rows = []
    for arm, models in (("ceT1", ["Our_Model", "Kujawa"]), ("T2 MRI", ["Our_Model", "Kujawa", "Ensemble_Max"])):
        a = mor[mor.Arm.str.contains(arm)].merge(rx[["Case_ID", "Fractions"]], on="Case_ID").dropna(subset=["Fractions"])
        y = (a.Fractions > 1).astype(int).values
        fpr, tpr, thr = roc_curve(y, a.GT_Vol_cc)
        cut = float(thr[np.argmax(tpr - fpr)])
        ref_dec = (a.GT_Vol_cc >= cut).astype(int)
        auc, _, n = auc_abs(y, a.GT_Vol_cc)
        rows.append({"Arm": arm, "Volume_from": "Reference", "N": n, "Hypofractionated_n": int(y.sum()),
                     "AUC_for_regimen": auc, "Cutoff_cc": cut, "Accuracy_vs_actual_pct": 100 * (ref_dec == y).mean(),
                     "Kappa_vs_reference_rule": 1.0, "Agreement_with_reference_rule_pct": 100.0})
        for m in models:
            auc, _, n = auc_abs(y, a[f"{m}_Vol_cc"])
            dec = (a[f"{m}_Vol_cc"] >= cut).astype(int)
            rows.append({"Arm": arm, "Volume_from": m, "N": n, "Hypofractionated_n": int(y.sum()),
                         "AUC_for_regimen": auc, "Cutoff_cc": cut, "Accuracy_vs_actual_pct": 100 * (dec == y).mean(),
                         "Kappa_vs_reference_rule": cohen_kappa_score(ref_dec, dec),
                         "Agreement_with_reference_rule_pct": 100 * (dec == ref_dec).mean()})
    return pd.DataFrame(rows)


def status12m(res: Path, clinical_csv: Path) -> pd.DataFrame:
    clin = pd.read_csv(clinical_csv, usecols=["UID", "Status", "Necrosis"])  # no identifying columns read
    clin["Case_ID"] = clin.UID.map(lambda u: f"VS_{int(u):03d}")
    mor = pd.read_csv(res / "extra/Case_Morphometry.csv")
    dos = pd.read_csv(res / "dosimetry/Dosimetry_PerCase_Included.csv")
    a = mor[mor.Arm.str.contains("ceT1")].merge(clin, on="Case_ID").merge(
        dos[dos.Arm.str.contains("ceT1")][["Case_ID", "Rx_Dose_Gy", "Fractions_RTPLAN", "GT_G75_Coverage",
                                           "GT_G75_D95", "GT_G75_PCI", "GT_G75_GI"]], on="Case_ID", how="left")
    rows = []
    for status in ("Enlargement", "Shrinkage", "Stable"):
        y = (a.Status == status).astype(int)
        for f in ["GT_Vol_cc", "GT_MaxDiam3D_mm", "GT_MedialDist_mm", "Rx_Dose_Gy", "Fractions_RTPLAN",
                  "GT_G75_Coverage", "GT_G75_D95", "GT_G75_PCI", "GT_G75_GI"]:
            auc, sign, n = auc_abs(y, a[f])
            rows.append({"Status_vs_rest": status, "Events": int(y.sum()), "Feature": f, "N": n, "AUC": auc,
                         "Direction": sign})
    nec = pd.crosstab(a.Status, a.Necrosis)
    for st in nec.index:
        rows.append({"Status_vs_rest": st, "Feature": "Necrosis Yes/No/?",
                     "Events": int(nec.loc[st].sum()),
                     "Direction": "/".join(str(int(nec.loc[st].get(k, 0))) for k in ("Yes", "No", "?"))})
    return pd.DataFrame(rows)


def graded_vs_reported(res: Path) -> pd.DataFrame:
    dos = pd.read_csv(res / "dosimetry/Dosimetry_PerCase_Included.csv")
    geo = pd.read_csv(res / "expert_review/Graded_vs_Reported_Mask_Agreement.csv")
    t0 = pd.read_csv(res / "triage/Dual_Model_Gate_Tiers_PerCase.csv")
    t1 = pd.read_csv(res / "secondary_recovery/triage/Dual_Model_Gate_Tiers_PerCase.csv")
    tt = t0.merge(t1, on=["Arm", "Case_ID"], suffixes=("_reported", "_graded"))
    rows = []
    for arm, models in (("ceT1", ["Our_Model", "Kujawa"]), ("T2", ["Our_Model", "Kujawa", "Ensemble_Max"])):
        s = dos[dos.Arm.str.contains(arm)]
        tsub = tt[tt.Arm.str.contains(arm)]
        same_tier = 100 * (tsub.Gate_Tier_reported == tsub.Gate_Tier_graded).mean()
        for m in models:
            g = geo[geo.Arm.str.contains(arm) & (geo.Model == m)]
            r = {"Arm": "ceT1" if arm == "ceT1" else "hrT2", "Model": m,
                 "Geom_DSC_graded_vs_reported_median": g.DSC_median.iloc[0] if len(g) else np.nan,
                 "Vol_ratio_graded_over_reported_median": g.Vol_ratio_graded_over_reported_median.iloc[0] if len(g) else np.nan,
                 "Tier_identical_if_QA_on_graded_masks_pct": same_tier}
            for k in ("Coverage", "D95", "PCI"):
                c0, c1 = f"{m}_G75_{k}", f"{m}_Rec_G75_{k}"
                if c0 in s and c1 in s:
                    d = (s[c1] - s[c0]).dropna()
                    r.update({f"d{k}_graded_minus_reported_mean": d.mean(), f"d{k}_median": d.median(),
                              f"d{k}_abs_P95": d.abs().quantile(.95), "N_dosimetry": len(d)})
            rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--rx-csv", required=True)
    ap.add_argument("--clinical-csv", default=None)
    args = ap.parse_args(argv)
    res, out = Path(args.results), Path(args.results) / "extra"
    rx = pd.read_csv(args.rx_csv)
    ref_vs_tps(res, rx).to_csv(out / "Reference_Volume_vs_TPS.csv", index=False)
    regimen(res, rx).to_csv(out / "Regimen_From_Contours.csv", index=False)
    if args.clinical_csv:
        status12m(res, Path(args.clinical_csv)).to_csv(out / "Status12m_Predictors.csv", index=False)
    graded_vs_reported(res).to_csv(out / "Graded_vs_Reported_Sensitivity.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()

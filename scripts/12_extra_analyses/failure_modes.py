"""Failure modes of expert-unacceptable contours and why concordance misses some of them.

Every graded contour with grade 3-4 is classified from its overlap with the reference:
  Miss / wrong structure   DSC < 0.10 (empty, or the selected component is elsewhere)
  Under-segmentation       recall < 0.85 and precision >= 0.85
  Over-segmentation/leak   precision < 0.85 and recall >= 0.85
  Under + over             recall < 0.85 and precision < 0.85
  Local boundary error     recall and precision >= 0.85 (e.g. a spur or notch; HD95 reported)
Shared error: for contours not flagged Red, is the SECOND model's contour wrong in the same direction
(both under-segment: recall < 0.85 for both; both leak: precision < 0.85 for both)? Concordance cannot
detect errors the two models share.
Also: Spearman correlation between inter-model agreement and each model's accuracy.

Outputs: extra/Failure_Modes_PerContour.csv, extra/Failure_Modes_Summary.csv, extra/Concordance_vs_Accuracy.csv
Usage: python failure_modes.py --results <02_Results>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PARTNER = {("Arm A (ceT1 MRI)", "Our_Model"): "Kujawa", ("Arm A (ceT1 MRI)", "Kujawa"): "Our_Model",
           ("Arm B (T2 MRI)", "Our_Model"): "Kujawa", ("Arm B (T2 MRI)", "Ensemble_Max"): "Kujawa"}


def mode(dsc, rec, prec):
    if dsc < 0.10:
        return "Miss / wrong structure"
    if rec < 0.85 and prec >= 0.85:
        return "Under-segmentation"
    if prec < 0.85 and rec >= 0.85:
        return "Over-segmentation / leak"
    if rec < 0.85 and prec < 0.85:
        return "Under + over"
    return "Local boundary error"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    args = ap.parse_args(argv)
    R = Path(args.results)
    g = pd.read_csv(R / "expert_review/Expert_Grading_Long.csv")
    q = pd.read_csv(R / "external_geometric/Master_Full_Geometric_QA_Report.csv")
    rows = []
    for _, r in g[g.Grade >= 3].iterrows():
        qa = q[(q.Arm == r.Arm) & (q.Case_ID == r.Case_ID)].iloc[0]
        m, p = r.Model, PARTNER[(r.Arm, r.Model)]
        rec, prec = qa[f"{m}_Recall_TPR"], qa[f"{m}_Precision_PPV"]
        prec = 0.0 if pd.isna(prec) else prec
        prec_p = qa[f"{p}_Precision_PPV"]
        prec_p = 0.0 if pd.isna(prec_p) else prec_p
        fm = mode(qa[f"{m}_DSC"], rec, prec)
        shared = None
        if r.Gate_Tier != "Tier 3: Red":
            if fm in ("Under-segmentation", "Under + over") and qa[f"{p}_Recall_TPR"] < 0.85:
                shared = "both under-segment"
            elif fm in ("Over-segmentation / leak", "Under + over") and prec_p < 0.85:
                shared = "both leak"
            else:
                shared = "not shared"
        rows.append({"Label": r.Label, "Case_ID": r.Case_ID, "Grade": r.Grade, "Koos": r.Koos, "Gate_Tier": r.Gate_Tier,
                     "DSC": qa[f"{m}_DSC"], "Recall": rec, "Precision": prec, "HD95_mm": qa[f"{m}_HD95_mm"],
                     "RVE_pct": qa[f"{m}_RVE_pct"], "Vol_ref_cc": qa["GT_Vol_cc"], "Failure_mode": fm,
                     "Partner_model": p, "Partner_Recall": qa[f"{p}_Recall_TPR"], "Partner_Precision": prec_p,
                     "Shared_error_if_not_Red": shared})
    pc = pd.DataFrame(rows)
    out = R / "extra"
    pc.to_csv(out / "Failure_Modes_PerContour.csv", index=False)

    summ = []
    for lab, s in pc.groupby("Label"):
        for grp, ss in (("Grade 3-4", s), ("Grade 4", s[s.Grade == 4]), ("Grade 3", s[s.Grade == 3])):
            r = {"Label": lab, "Group": grp, "N": len(ss)}
            for fm in ["Miss / wrong structure", "Under-segmentation", "Over-segmentation / leak", "Under + over",
                       "Local boundary error"]:
                r[fm] = int((ss.Failure_mode == fm).sum())
            nr = ss[ss.Gate_Tier != "Tier 3: Red"]
            r["Not_Red_n"] = len(nr)
            r["Not_Red_shared_error_n"] = int(nr.Shared_error_if_not_Red.isin(["both under-segment", "both leak"]).sum())
            r["Median_RVE_pct"] = ss.RVE_pct.median()
            summ.append(r)
    pd.DataFrame(summ).to_csv(out / "Failure_Modes_Summary.csv", index=False)

    crow = []
    for arm, a in q.groupby("Arm"):
        for m in ("Our_Model", "Kujawa", "Ensemble_Max"):
            if f"{m}_DSC" not in a or a[f"{m}_DSC"].isna().all():
                continue
            for c, lab in (("DualModel_DSC_inter", "inter-model DSC"), ("DualModel_HD95_inter_mm", "inter-model HD95")):
                rho, p = spearmanr(a[c], a[f"{m}_DSC"], nan_policy="omit")
                rho2, p2 = spearmanr(a[c], a[f"{m}_HD95_mm"], nan_policy="omit")
                crow.append({"Arm": arm, "Model": m, "Concordance": lab, "N": len(a), "rho_vs_DSC": rho, "p_DSC": p,
                             "rho_vs_HD95": rho2, "p_HD95": p2})
    pd.DataFrame(crow).to_csv(out / "Concordance_vs_Accuracy.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()

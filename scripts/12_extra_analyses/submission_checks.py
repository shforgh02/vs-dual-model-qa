"""Pre-submission checks requested in the final review (aggregate per-case CSVs only; no images, no identifiers).

1. Surrogate_By_Fractionation   Green-tier surrogate re-planning contrasts (AI-contour plan minus reference-contour
                                plan) split by single-fraction versus hypofractionated plans, in Gy and in % of the
                                prescription dose; pooled rows reproduce Table S4B.
2. Boundary_Bias                Recall, precision and volume ratio (AI / reference) for contours with DSC >= 0.5:
                                development out-of-fold (Model A, ceT1, final component) versus each external output.

3. Imaging_Sequences_Summary    sequence type and slice thickness of the analysed external scans (Table 1).

Usage: python submission_checks.py --results <02_Results>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUTS = {"Arm A (ceT1 MRI)": ["Our_Model", "Kujawa"], "Arm B (T2 MRI)": ["Our_Model", "Ensemble_Max"]}
MARGINS = {0.0: "", 0.5: "_m0.5", 1.0: "_m1"}


def surrogate_by_fractionation(res: Path) -> pd.DataFrame:
    sr = pd.read_csv(res / "dosimetry/Surrogate_Replan_PerCase.csv")
    fx = pd.read_csv(res / "dosimetry/Dosimetry_PerCase_Included.csv")[["Arm", "Case_ID", "Fractions_RTPLAN"]]
    tier = pd.read_csv(res / "external_geometric/Master_Full_Geometric_QA_Report.csv")[
        ["Arm", "Case_ID", "DualModel_Triage_Tier"]]
    d = sr.merge(fx, on=["Arm", "Case_ID"], how="left").merge(tier, on=["Arm", "Case_ID"], how="left")
    assert d.Fractions_RTPLAN.notna().all(), "fractionation missing for an included plan"
    d = d[d.DualModel_Triage_Tier.str.contains("Green")]
    d["Stratum"] = np.where(d.Fractions_RTPLAN == 1, "Single fraction", "Hypofractionated")
    rows = []
    for arm, models in OUTPUTS.items():
        a = d[d.Arm == arm]
        for m in models:
            for mm, suf in MARGINS.items():
                pre = f"{m}_AIPlan{suf}"
                for stratum in ("All", "Single fraction", "Hypofractionated"):
                    s = a if stratum == "All" else a[a.Stratum == stratum]
                    cov = s[f"{pre}_TrueCov"] - s["ModelRef_TrueCov"]
                    d95 = s[f"{pre}_TrueD95"] - s["ModelRef_TrueD95"]
                    bs = s[s.Has_Brainstem.astype(bool)]
                    dbs = bs[f"{pre}_Brainstem_Dmax"] - bs["ModelRef_Brainstem_Dmax"]
                    co = s[s.Has_Cochlea.astype(bool)]
                    dco = co[f"{pre}_Cochlea_Dmean"] - co["ModelRef_Cochlea_Dmean"]
                    rows.append({
                        "Arm": arm, "Model": m, "Margin_mm": mm, "Stratum": stratum, "N": len(s),
                        "Rx_median_Gy": s.Rx_Dose_Gy.median(),
                        "Coverage_loss_mean_points": cov.mean(),
                        "D95_delta_mean_Gy": d95.mean(), "D95_delta_mean_pctRx": (100 * d95 / s.Rx_Dose_Gy).mean(),
                        "Brainstem_N": len(bs), "Brainstem_delta_mean_Gy": dbs.mean(),
                        "Brainstem_delta_mean_pctRx": (100 * dbs / bs.Rx_Dose_Gy).mean(),
                        "Brainstem_gt2Gy_pct": 100 * (dbs > 2).mean() if len(bs) else np.nan,
                        "Cochlea_N": len(co), "Cochlea_delta_mean_Gy": dco.mean(),
                        "Cochlea_delta_mean_pctRx": (100 * dco / co.Rx_Dose_Gy).mean()})
    return pd.DataFrame(rows)


def boundary_bias(res: Path) -> pd.DataFrame:
    rows = []
    dev = pd.read_csv(res / "internal_cv/Internal_CV_PerCase.csv")
    dev = dev[(dev.Has_Tumor.astype(bool)) & (dev.M1_Top1_DSC >= (0.5 if dev.M1_Top1_DSC.max() <= 1 else 50))]
    rows.append({"Data": "Development (out-of-fold)", "Sequence": "ceT1", "Model": "Our_Model", "N": len(dev),
                 "Recall_median": dev.M1_Top1_Recall_TPR.median(), "Precision_median": dev.M1_Top1_Precision_PPV.median(),
                 "VolRatio_median": (dev.M1_Top1_Vol_Pred_cc / dev.Raw_Vol_GT_cc).median()})
    ext = pd.read_csv(res / "external_geometric/Master_Full_Geometric_QA_Report.csv")
    for arm, seq, models in (("Arm A (ceT1 MRI)", "ceT1", ["Our_Model", "Kujawa"]),
                             ("Arm B (T2 MRI)", "hrT2", ["Our_Model", "Kujawa", "Ensemble_Max"])):
        a = ext[ext.Arm == arm]
        for m in models:
            dsc = a[f"{m}_DSC"]
            s = a[dsc >= (0.5 if dsc.max() <= 1 else 50)]
            rows.append({"Data": "External", "Sequence": seq, "Model": m, "N": len(s),
                         "Recall_median": s[f"{m}_Recall_TPR"].median(),
                         "Precision_median": s[f"{m}_Precision_PPV"].median(),
                         "VolRatio_median": (s[f"{m}_Vol_Pred_cc"] / s[f"{m}_Vol_GT_cc"]).median()})
    return pd.DataFrame(rows)


def imaging_sequences(res: Path) -> pd.DataFrame:
    """Sequence type of the analysed external scans from the DICOM headers (Table 1). ceT1: turbo spin echo if
    TE > 5 ms and flip angle >= 90 degrees, otherwise gradient echo; T2: 2D or 3D from MRAcquisitionType."""
    im = pd.read_csv(res / "cohort/Imaging_Parameters_PerCase.csv")
    qa = pd.read_csv(res / "external_geometric/Master_Full_Geometric_QA_Report.csv")[["Arm", "Case_ID"]]
    t1 = im[(im.Series == "T1+Gd") & im.Case_ID.isin(qa[qa.Arm.str.contains("ceT1")].Case_ID)]
    t2 = im[(im.Series == "T2") & im.Case_ID.isin(qa[qa.Arm.str.contains("T2")].Case_ID)]
    tse = (t1.EchoTime > 5) & (t1.FlipAngle >= 90)
    ge2 = t2.Manufacturer.str.startswith("GE")
    assert ((t2.MRAcquisitionType == "2D") == ge2).all(), "2D T2 not identical to the GE scanner"
    pct = lambda k, n: f"{k} ({100 * k / n:.1f})"  # noqa: E731
    rng = lambda s: f"{s.min():.1f}–{s.max():.1f}" if s.min() != s.max() else f"{s.min():.1f}"  # noqa: E731
    rows = [("ceT1 sequence: 3D gradient echo", pct(int((~tse).sum()), len(t1))),
            ("ceT1 sequence: 3D turbo spin echo", pct(int(tse.sum()), len(t1))),
            ("hrT2 sequence: 2D fast spin echo (GE)", pct(int(ge2.sum()), len(t2))),
            ("hrT2 sequence: 3D turbo spin echo (Siemens, Philips)", pct(int((~ge2).sum()), len(t2))),
            ("Slice thickness, mm: ceT1 / hrT2", f"{rng(t1.SliceThickness)} / {rng(t2.SliceThickness)}")]
    return pd.DataFrame(rows, columns=["Characteristic", "Value"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, type=Path)
    res = ap.parse_args().results
    out = res / "extra"
    surrogate_by_fractionation(res).to_csv(out / "Surrogate_By_Fractionation.csv", index=False)
    boundary_bias(res).to_csv(out / "Boundary_Bias.csv", index=False)
    imaging_sequences(res).to_csv(res / "cohort/Imaging_Sequences_Summary.csv", index=False)
    print("written:", out / "Surrogate_By_Fractionation.csv", out / "Boundary_Bias.csv",
          res / "cohort/Imaging_Sequences_Summary.csv")


if __name__ == "__main__":
    main()

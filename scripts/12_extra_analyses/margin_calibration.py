"""Site calibration of the contouring-convention shift with a single uniform margin.

AI contours are systematically tighter than the institutional (TPS-verified) target definition
(section 8.13 of the study report). Here each final AI mask is expanded isotropically by m mm
(signed-distance offset in physical space) and re-scored against the reference.

Design (no tuning on the evaluated cases): the margin is chosen on a CALIBRATION subset (the first
30 patients by case number, i.e. the earliest treated) as the value maximising mean DSC, and its
effect is reported on the remaining TEST patients (paired Wilcoxon vs no margin).

Output: extra/Margin_Calibration_PerCase.csv, extra/Margin_Calibration_Summary.csv
Usage: python margin_calibration.py --run-dir <work>/final --results <02_Results>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import io, metrics, stats  # noqa: E402

MARGINS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
N_CALIB = 30
ARM_MODELS = {"ArmA_ceT1": ("Arm A (ceT1 MRI)", ["Our_Model", "Kujawa"]),
              "ArmB_hrT2": ("Arm B (T2 MRI)", ["Our_Model", "Kujawa", "Ensemble_Max"])}
KEEP = ["DSC", "HD95_mm", "NSD_1mm_pct", "Recall_TPR", "Precision_PPV", "Vol_Pred_cc", "Vol_GT_cc"]


FINE_MM = 0.25  # evaluation grid (integer-factor nearest-neighbour upsampling of the cropped masks)


def fine_crop(gt: np.ndarray, pm: np.ndarray, spacing, pad_mm: float = 4.0):
    """Crop both masks to their union box (+pad) and upsample by integer factors to <= FINE_MM.
    Overlap measures at margin 0 are identical to the native grid."""
    pad = int(np.ceil(pad_mm / min(spacing))) + 1
    sl, _ = metrics.bbox_slices(gt, pm, margin=pad)
    f = [max(1, int(np.ceil(s / FINE_MM))) for s in spacing]
    up = lambda a: np.repeat(np.repeat(np.repeat(a[sl] > 0, f[0], 0), f[1], 1), f[2], 2)
    return up(gt), up(pm), np.asarray(spacing, dtype=np.float64) / np.asarray(f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--results", required=True)
    args = ap.parse_args(argv)
    rows = []
    for tag, (arm, models) in ARM_MODELS.items():
        cdirs = sorted(d for d in (Path(args.run_dir) / "cases" / tag).iterdir() if (d / f"{d.name}_GT.nii.gz").exists())
        for cdir in tqdm(cdirs, desc=tag, mininterval=5):
            cid = cdir.name
            gt_img = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
            gt = (io.to_xyz(gt_img, np.uint8) > 0).astype(np.uint8)
            sp = np.array(gt_img.GetSpacing(), dtype=np.float64)
            for m in models:
                f = cdir / f"{cid}_{m}_Final.nii.gz"
                if not f.exists():
                    continue
                pm = (io.to_xyz(sitk.ReadImage(str(f)), np.uint8) > 0).astype(np.uint8)
                if not pm.any():
                    for mg in MARGINS:
                        rows.append({"Arm": arm, "Case_ID": cid, "Model": m, "Margin_mm": mg, "DSC": 0.0,
                                     "HD95_mm": metrics.PENALTY_DIST_MM, "NSD_1mm_pct": 0.0, "Recall_TPR": 0.0,
                                     "Precision_PPV": 0.0, "Vol_Pred_cc": 0.0, "Vol_GT_cc": gt.sum() * np.prod(sp) / 1000})
                    continue
                g_f, p_f, sp_f = fine_crop(gt, pm, sp)
                surf = metrics.Surface(g_f.astype(np.uint8), sp_f)
                dist = distance_transform_edt(~p_f, sampling=sp_f)
                for mg in MARGINS:
                    res = metrics.full_metrics((dist <= mg + 1e-6).astype(np.uint8), g_f.astype(np.uint8), sp_f, surf)
                    rows.append({"Arm": arm, "Case_ID": cid, "Model": m, "Margin_mm": mg,
                                 **{k: res[k] for k in KEEP}})
    df = pd.DataFrame(rows)
    out = Path(args.results) / "extra"
    df.to_csv(out / "Margin_Calibration_PerCase.csv", index=False)

    summ = []
    for (arm, m), s in df.groupby(["Arm", "Model"]):
        ids = sorted(s.Case_ID.unique())
        calib, test = set(ids[:N_CALIB]), set(ids[N_CALIB:])
        cal = s[s.Case_ID.isin(calib)].groupby("Margin_mm").DSC.mean()
        best = float(cal.idxmax())
        t0 = s[s.Case_ID.isin(test) & (s.Margin_mm == 0)].set_index("Case_ID")
        for mg in MARGINS:
            t = s[s.Case_ID.isin(test) & (s.Margin_mm == mg)].set_index("Case_ID").loc[t0.index]
            w = stats.paired_wilcoxon(t.DSC, t0.DSC)
            summ.append({"Arm": arm, "Model": m, "Margin_mm": mg, "Chosen_on_calibration": mg == best,
                         "Calib_n": len(calib), "Calib_DSC_mean": 100 * cal.get(mg, np.nan),
                         "Test_n": len(t), "Test_DSC_mean": 100 * t.DSC.mean(), "Test_DSC_median": 100 * t.DSC.median(),
                         "Test_dDSC_mean_vs_0": 100 * w["mean_diff"], "Test_p_vs_0": w["p"],
                         "Test_HD95_median": t.HD95_mm.median(), "Test_NSD_median": t.NSD_1mm_pct.median(),
                         "Test_Recall_median": t.Recall_TPR.median(), "Test_Precision_median": t.Precision_PPV.median(),
                         "Test_VolRatio_median": (t.Vol_Pred_cc / t.Vol_GT_cc).median()})
    pd.DataFrame(summ).to_csv(out / "Margin_Calibration_Summary.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()

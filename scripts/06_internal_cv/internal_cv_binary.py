"""Internal CV from nnU-Net's own validation masks (binary, no probabilities): Raw and LCC only.

Used for the hrT2 model (Dataset302), whose out-of-fold probability maps were not saved; the
blob gate and other probability-based steps are evaluated on ceT1 only (run_internal_cv.py).
Masks: <nnUNet_results>/<dataset>/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_k/validation/*.nii.gz
(written by nnU-Net at the end of training for the fold's validation cases).

Usage: python internal_cv_binary.py --results-dir <.../Dataset302_ArmB_T2/nnUNetTrainer__nnUNetPlans__3d_fullres> \
          --labels-tr <nnUNet_raw/Dataset302_ArmB_T2/labelsTr> --out <csv>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import label
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import io, metrics  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--labels-tr", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = []
    for k in range(5):
        vdir = Path(args.results_dir) / f"fold_{k}" / "validation"
        for p in tqdm(sorted(vdir.glob("*.nii.gz")), desc=f"fold {k}", mininterval=2):
            cid = p.name[:-7]
            gt_img = sitk.ReadImage(str(Path(args.labels_tr) / p.name))
            gt = (io.to_xyz(gt_img, np.uint8) > 0).astype(np.uint8)
            pr = (io.to_xyz(io.resample_like(sitk.ReadImage(str(p)), gt_img, interpolator=sitk.sitkNearestNeighbor),
                            np.uint8) > 0).astype(np.uint8)
            sp = np.array(gt_img.GetSpacing(), dtype=np.float64)
            lab, n = label(pr)
            lcc = (lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)).astype(np.uint8) if n else pr
            row = {"Case_ID": cid, "Fold": k, "Has_Tumor": int(gt.any()),
                   "Dataset": "TCIA_VS_SEG" if cid.upper().startswith("VS_SEG") else "UCSD_VS_Longitudinal"}
            if gt.any():
                surf = metrics.Surface(gt, sp)
                for name, m in (("Raw", pr), ("LCC", lcc)):
                    row.update({f"{name}_{kk}": v for kk, v in metrics.full_metrics(m, gt, sp, surf).items()})
            else:
                row.update({"Raw_Any_FP": int(pr.any()), "LCC_Any_FP": int(lcc.any())})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    t = df[df["Has_Tumor"] == 1]
    print(f"{len(df)} scans ({len(t)} tumour-bearing): Raw DSC {100 * t.Raw_DSC.mean():.2f} "
          f"(median {100 * t.Raw_DSC.median():.2f}), HD95 {t.Raw_HD95_mm.mean():.2f}; "
          f"LCC DSC {100 * t.LCC_DSC.mean():.2f}, HD95 {t.LCC_HD95_mm.mean():.2f}")


if __name__ == "__main__":
    main()

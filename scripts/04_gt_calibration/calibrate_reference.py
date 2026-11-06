"""Calibrate rasterised RTSTRUCT reference contours (external cohort).

Converting planning contours (polygons drawn on 0.5 x 0.5 mm ceT1 slices) to voxels marks every
voxel the polygon touches, which inflates small targets. Each axial slice is smoothed with a 2D
Gaussian (sigma = 1 voxel) and re-thresholded at tau = 0.70; a slice that would vanish keeps its
original pixels. Mean effect on the 105 ceT1 references: 4.51 -> 3.94 cc (-18.2 %).
The same transform is applied to the Arm B reference (already on the ceT1 grid).


Usage
  python calibrate_reference.py --in-dir <labelsTs raw> --out-dir <labelsTs calibrated> [--verify <existing dir>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import SimpleITK as sitk

SIGMA_VOX = 1.0
TAU = 0.70


def calibrate(gt_zyx: np.ndarray, sigma: float = SIGMA_VOX, tau: float = TAU) -> np.ndarray:
    """Slice-wise (axial) Gaussian level-set; input/output in SimpleITK (z, y, x) order."""
    out = np.zeros_like(gt_zyx, dtype=np.uint8)
    for z in range(gt_zyx.shape[0]):
        s = gt_zyx[z]
        if not np.any(s):
            continue
        new = (ndi.gaussian_filter(s.astype(np.float32), sigma=sigma) >= tau).astype(np.uint8)
        out[z] = new if np.any(new) else s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify", default=None, help="folder with previously calibrated masks to compare against")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(Path(args.in_dir).glob("*.nii.gz")):
        img = sitk.ReadImage(str(p))
        arr = (sitk.GetArrayFromImage(img) > 0).astype(np.uint8)
        new = calibrate(arr)
        vox_cc = float(np.prod(img.GetSpacing())) / 1000.0
        o = sitk.GetImageFromArray(new)
        o.CopyInformation(img)
        sitk.WriteImage(o, str(out / p.name), True)
        row = {"Case_ID": p.name.replace(".nii.gz", ""), "Old_Vol_cc": arr.sum() * vox_cc,
               "New_Vol_cc": new.sum() * vox_cc}
        row["Volume_Reduction_Pct"] = 100 * (1 - row["New_Vol_cc"] / row["Old_Vol_cc"]) if row["Old_Vol_cc"] else 0
        if args.verify:
            ref = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(args.verify) / p.name))) > 0
            row["Identical_To_Existing"] = bool(np.array_equal(ref, new > 0))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out.parent / "Reference_Calibration_Summary.csv", index=False)
    print(f"{len(df)} masks; mean volume {df.Old_Vol_cc.mean():.3f} -> {df.New_Vol_cc.mean():.3f} cc "
          f"({df.Volume_Reduction_Pct.mean():.1f} % mean reduction)")
    if args.verify:
        print(f"identical to existing: {int(df.Identical_To_Existing.sum())} / {len(df)}")


if __name__ == "__main__":
    main()

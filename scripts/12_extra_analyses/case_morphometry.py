"""Per-case morphometry and raw-reference metrics for the external cohort (one pass, masks only).

For the calibrated reference, the raw (uncalibrated RTSTRUCT) reference and every final model mask:
  * volume (cc), maximum 3D diameter, maximum axial diameter (largest distance within the
    physical axial projection), medial extent (smallest distance of the mask to the head
    midsagittal plane, mm) and lateral side
and, for every final model mask, all geometric metrics against the RAW reference (sensitivity
analysis for the reference calibration).

Output: one row per arm x case -> Case_Morphometry.csv
Usage: python case_morphometry.py --run-dir <work>/final --out <02_Results/extra/Case_Morphometry.csv>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.spatial import ConvexHull
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, features, io, metrics  # noqa: E402
from vsseg.config import load_config  # noqa: E402

ARM_MODELS = {"ArmA_ceT1": (cases.ARM_A, ["Our_Model", "Kujawa"]),
              "ArmB_hrT2": (cases.ARM_B, ["Our_Model", "Kujawa", "Ensemble_Max"])}


def physical_points(mask_xyz: np.ndarray, img: sitk.Image) -> np.ndarray | None:
    pts = metrics.surface_points(mask_xyz, np.ones(3))  # index coordinates of boundary voxels
    if pts is None:
        return None
    sp = np.asarray(img.GetSpacing())
    d = np.asarray(img.GetDirection()).reshape(3, 3)
    return np.asarray(img.GetOrigin()) + (pts * sp) @ d.T


def max_distance(pts: np.ndarray) -> float:
    if pts is None or len(pts) < 2:
        return 0.0
    try:
        hull = pts[ConvexHull(pts).vertices] if len(pts) > 4 else pts
    except Exception:
        hull = pts
    best = 0.0
    for i in range(0, len(hull), 512):  # chunked: exact maximum with bounded memory
        d2 = ((hull[i:i + 512, None, :] - hull[None, :, :]) ** 2).sum(-1)
        best = max(best, float(d2.max()))
    return float(np.sqrt(best))


def describe(mask_xyz, img, midline_x, vox_cc):
    pts = physical_points(mask_xyz, img)
    if pts is None:
        return {"Vol_cc": 0.0, "MaxDiam3D_mm": 0.0, "MaxAxialDiam_mm": 0.0, "MedialDist_mm": np.nan, "Side": None}
    return {"Vol_cc": float(mask_xyz.sum()) * vox_cc,
            "MaxDiam3D_mm": max_distance(pts),
            "MaxAxialDiam_mm": max_distance(pts[:, :2]),   # LPS: drop superior-inferior axis
            "MedialDist_mm": float(np.min(np.abs(pts[:, 0] - midline_x))),
            "Side": "L" if np.median(pts[:, 0]) > midline_x else "R"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cases", nargs="*", default=None, help="recompute only these cases and update --out in place")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    raw_dir = cfg.path("external.arma_gt_raw")
    rows = []
    for tag, (arm, models) in ARM_MODELS.items():
        cdirs = sorted(d for d in (Path(args.run_dir) / "cases" / tag).iterdir() if (d / f"{d.name}_GT.nii.gz").exists())
        if args.cases:
            cdirs = [d for d in cdirs if d.name in set(args.cases)]
        for cdir in tqdm(cdirs, desc=tag, mininterval=2):
            cid = cdir.name
            gt_img = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
            gt = (io.to_xyz(gt_img, np.uint8) > 0).astype(np.uint8)
            raw_img = io.resample_like(sitk.ReadImage(str(io.find_case_file(raw_dir, cid))), gt_img,
                                       interpolator=sitk.sitkNearestNeighbor)
            raw = (io.to_xyz(raw_img, np.uint8) > 0).astype(np.uint8)
            mri_img = sitk.ReadImage(str(io.find_case_file(cfg.path("external.arma_images"), cid)))
            hmin, hspan = features.head_box(io.to_xyz(mri_img))
            centre_idx = hmin + hspan / 2.0
            midline_x = float(mri_img.TransformContinuousIndexToPhysicalPoint([float(c) for c in centre_idx])[0])
            sp = np.array(gt_img.GetSpacing(), dtype=np.float64)
            vox_cc = float(np.prod(sp)) / 1000.0
            row = {"Arm": arm, "Case_ID": cid, "Is_Bilateral_7": int(cases.is_bilateral(cid)), "Midline_x_mm": midline_x}
            row.update({f"GT_{k}": v for k, v in describe(gt, gt_img, midline_x, vox_cc).items()})
            row.update({f"GTraw_{k}": v for k, v in describe(raw, gt_img, midline_x, vox_cc).items()})
            surf_raw = metrics.Surface(raw, sp)
            for m in models:
                f = cdir / f"{cid}_{m}_Final.nii.gz"
                pm = (io.to_xyz(sitk.ReadImage(str(f)), np.uint8) > 0).astype(np.uint8)
                row.update({f"{m}_{k}": v for k, v in describe(pm, gt_img, midline_x, vox_cc).items()})
                row.update({f"{m}_vsRaw_{k}": v for k, v in metrics.full_metrics(pm, raw, sp, surf_raw).items()})
            rows.append(row)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if args.cases and Path(args.out).exists():
        old = pd.read_csv(args.out)
        old = old[~old["Case_ID"].isin(args.cases)]
        new = pd.concat([old, new], ignore_index=True).sort_values(["Arm", "Case_ID"]).reset_index(drop=True)
    new.to_csv(args.out, index=False)
    print(f"{len(new)} rows -> {args.out}")


if __name__ == "__main__":
    main()

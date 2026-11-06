"""Score binary masks from comparison models (BiomedParse v2, Shapey et al.) on the external cohort.

Masks are moved to the ceT1 reference grid (hrT2 masks via the same rigid T2 -> ceT1 transform
used for our models, nearest-neighbour) and scored with the shared exact metrics against the
calibrated reference. Reported as produced ("Raw") and after keeping the largest component ("LCC").
Empty predictions get DSC 0 and the 50 mm distance penalty.

Usage: python evaluate_baseline_masks.py --model BiomedParse --arm A --masks-dir <dir> \
          --run-dir <work_dir>/final --out <csv>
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
from vsseg import cases, io, metrics  # noqa: E402
from vsseg.config import load_config  # noqa: E402


def find_mask(folder: Path, cid: str) -> Path | None:
    for cand in (folder / f"{cid}.nii.gz", folder / cid / f"{cid}.nii.gz", folder / f"{cid}_0000.nii.gz"):
        if cand.exists():
            return cand
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", choices=["A", "B"], required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--run-dir", required=True, help="external run folder with cases/<arm>/<case>/ (GT, .tfm)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    arm_name, arm_tag = (cases.ARM_A, "ArmA_ceT1") if args.arm == "A" else (cases.ARM_B, "ArmB_hrT2")
    rows = []
    cdirs = [d for d in sorted((Path(args.run_dir) / "cases" / arm_tag).iterdir()) if (d / f"{d.name}_GT.nii.gz").exists()]
    for cdir in tqdm(cdirs, desc=f"{args.model} {arm_tag}"):
        cid = cdir.name
        gt_img = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
        mp = find_mask(Path(args.masks_dir), cid)
        row = {"Arm": arm_name, "Case_ID": cid, "Model": args.model, "Mask_Found": int(mp is not None)}
        if mp is None:
            rows.append(row)
            continue
        m_img = sitk.ReadImage(str(mp))
        tfm_p = cdir / f"{cid}_T2_to_T1c.tfm"
        tfm = sitk.ReadTransform(str(tfm_p)) if (args.arm == "B" and tfm_p.exists()) else None
        m = io.to_xyz(io.resample_like(m_img, gt_img, tfm, interpolator=sitk.sitkNearestNeighbor), np.uint8) > 0
        gt = io.to_xyz(gt_img, np.uint8) > 0
        sp = np.array(gt_img.GetSpacing(), dtype=np.float64)
        surf = metrics.Surface(gt, sp)
        native_empty = not np.any(sitk.GetArrayViewFromImage(m_img))
        row.update({"Empty_Prediction": int(native_empty), "N_Components": int(label(m)[1])})
        lab, n = label(m)
        lcc = (lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)) if n else m
        for name, mask in (("Raw", m), ("LCC", lcc)):
            for k, v in metrics.full_metrics(mask.astype(np.uint8), gt.astype(np.uint8), sp, surf).items():
                row[f"{name}_{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    ok = df[df["Mask_Found"] == 1]
    print(f"{args.model} {arm_tag}: {len(ok)}/{len(df)} masks, {int(ok['Empty_Prediction'].sum())} empty; "
          f"DSC raw {100 * ok['Raw_DSC'].mean():.2f} % (median {100 * ok['Raw_DSC'].median():.2f}), "
          f"LCC {100 * ok['LCC_DSC'].mean():.2f} %")


if __name__ == "__main__":
    main()

"""Build the blob-gate training set from out-of-fold nnU-Net predictions (development data).

For every tumour-bearing development scan (fold k = its nnU-Net validation fold):
  * connected components (6-connectivity) of the OOF binary prediction, >= 5 voxels
  * label: 1 if the component overlaps the reference, else 0 (false positive)
  * a 3 x 64^3 crop centred on the rounded centroid:
      ch0 MRI, z-scored on non-zero tissue, clipped to [-3, 3], scaled to [0, 1] (background 0.5)
      ch1 nnU-Net foreground probability, ch2 binary component mask (zero padding outside volume)
  * prior features: centroid normalised to the head bounding box, log(1 + volume mm3), mean P
Arrays are in (x, y, z) order (nibabel), probabilities transposed from nnU-Net's (z, y, x).

Writes training_meta.csv (one row per candidate) and blob_crops/*.npz.

Usage: python extract_candidates.py --labels-tr <labelsTr> --images-tr <imagesTr> \
          --oof-dirs <val_fold_0/output> ... <val_fold_4/output> --out-dir <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import center_of_mass, label
from tqdm import tqdm

MIN_VOXELS = 5
HALF = 32


def mri_to_unit(mri: np.ndarray) -> np.ndarray:
    tissue = mri > 0
    if not tissue.any():
        return mri
    z = np.zeros_like(mri)
    z[tissue] = np.clip((mri[tissue] - mri[tissue].mean()) / (mri[tissue].std() + 1e-5), -3.0, 3.0)
    return (z + 3.0) / 6.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-tr", required=True)
    ap.add_argument("--images-tr", required=True)
    ap.add_argument("--oof-dirs", nargs=5, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    (out / "blob_crops").mkdir(parents=True, exist_ok=True)

    meta = []
    for fold, fdir in enumerate(args.oof_dirs):
        for pred_p in tqdm(sorted(Path(fdir).glob("*.nii.gz")), desc=f"fold {fold}"):
            cid = pred_p.name.replace(".nii.gz", "")
            gt_p, npz_p = Path(args.labels_tr) / pred_p.name, Path(fdir) / f"{cid}.npz"
            img_p = Path(args.images_tr) / f"{cid}_0000.nii.gz"
            if not (gt_p.exists() and npz_p.exists() and img_p.exists()):
                continue
            gt_nii = nib.load(str(gt_p))
            gt = gt_nii.get_fdata() > 0
            if not gt.any():
                continue  # tumour-free scans are not used
            vox_mm3 = float(np.prod(gt_nii.header.get_zooms()[:3]))
            pred = nib.load(str(pred_p)).get_fdata() > 0
            prob = np.load(str(npz_p))["probabilities"][1]
            prob = (prob.transpose(2, 1, 0) if prob.shape != pred.shape else prob).astype(np.float32)
            mri = nib.load(str(img_p)).get_fdata().astype(np.float32)
            lab, n = label(pred)
            if n == 0:
                continue
            mri_n = mri_to_unit(mri)
            t_idx = np.argwhere(mri > 0)
            lo = t_idx.min(axis=0) if len(t_idx) else np.zeros(3, int)
            hi = t_idx.max(axis=0) if len(t_idx) else np.array(mri.shape)
            span = np.maximum(hi - lo, 1)
            pads = ((HALF, HALF),) * 3
            p_mri, p_prob, p_lab = (np.pad(a, pads, constant_values=0) for a in (mri_n, prob, lab))
            for b in range(1, n + 1):
                bm = lab == b
                cnt = int(bm.sum())
                if cnt < MIN_VOXELS:
                    continue
                inter = int(np.sum(bm & gt))
                c = [int(round(v)) for v in center_of_mass(bm)]
                norm = [float(np.clip((c[d] - lo[d]) / span[d], 0.0, 1.0)) for d in range(3)]
                sl = tuple(slice(c[d], c[d] + 2 * HALF) for d in range(3))  # padded coords
                tensor = np.stack([p_mri[sl], p_prob[sl], (p_lab[sl] == b).astype(np.float32)]).astype(np.float32)
                sid = f"{cid}_blob_{b}"
                crop_path = out / "blob_crops" / f"{sid}.npz"
                np.savez_compressed(crop_path, tensor=tensor)
                g = int(gt.sum())
                meta.append({"sample_id": sid, "case_id": cid, "fold": fold, "blob_id": b,
                             "crop_path": str(crop_path), "is_true_tumor": int(inter > 0),
                             "dice_alone": 2.0 * inter / (cnt + g + 1e-8),
                             "iou_with_gt": inter / (cnt + g - inter + 1e-8),
                             "norm_x": norm[0], "norm_y": norm[1], "norm_z": norm[2],
                             "log_vol": float(np.log1p(cnt * vox_mm3)),
                             "mean_prob": float(prob[bm].mean()), "max_prob": float(prob[bm].max())})
    df = pd.DataFrame(meta)
    df.to_csv(out / "training_meta.csv", index=False)
    print(f"{len(df)} candidates ({int(df.is_true_tumor.sum())} tumour, {int((1 - df.is_true_tumor).sum())} FP)")


if __name__ == "__main__":
    main()

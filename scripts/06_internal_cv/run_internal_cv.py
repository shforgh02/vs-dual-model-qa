"""Internal 5-fold cross-validation (development data, ceT1) with the final post-processing.

For every development scan, using only models that never saw it (out-of-fold):
  * nnU-Net fold-k probabilities  (val_fold_k/output/*.npz, see config internal.oof_dirs)
  * blob gate fold k              (trained on candidates from the other folds)
Strategies: Raw (P >= 0.5), LCC, gate tau = 0.20, gate Top-1, Top-1 + 3D recovery.
Metrics: exact surface distances (same code as the external evaluation).

Also rebuilds the meta-learner training table: every true-positive component (>= 10 voxels,
overlapping the reference) gets the 24 QA features and its own DSC / HD95, both as-is and
after 3D recovery, so training labels use the same metric definitions as the external test.

Outputs (in --out-dir):
  Internal_CV_PerCase.csv
  Training_Components_Features.csv   (column `recovered` = 0 / 1)

Usage: python run_internal_cv.py --out-dir <work_dir>/internal_cv [--folds 0 1 2 3 4] [--cases ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import find_objects, label
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import blob_gate, features, io, metrics, postprocess  # noqa: E402
from vsseg.config import load_config, torch_device  # noqa: E402

STRATS = ["Raw", "LCC", "M1_Tau020", "M1_Top1", "M1_Top1_Rec"]


def process(case_id, fold, cfg, gate_model, device, gate_norm, oof_dir):
    img_p = io.find_case_file(cfg.path("internal.images_tr"), case_id)
    gt_p = Path(cfg.path("internal.labels_tr")) / f"{case_id}.nii.gz"
    if img_p is None or not gt_p.exists() or not (Path(oof_dir) / f"{case_id}.npz").exists():
        return None
    img = sitk.ReadImage(str(img_p))
    if img.GetDimension() == 4:  # multi-channel training image: channel 0 = ceT1
        img = img[:, :, :, 0]
    gt_img = sitk.ReadImage(str(gt_p))
    p_img = io.load_probability_map_sitk(Path(oof_dir), case_id, gt_img)
    mri = io.to_xyz(img) if img.GetSize() == gt_img.GetSize() else io.to_xyz(
        io.resample_like(img, gt_img, interpolator=sitk.sitkLinear))
    gt = (io.to_xyz(gt_img, np.uint8) > 0).astype(np.uint8)
    p = io.to_xyz(p_img)
    spacing = np.array(gt_img.GetSpacing(), dtype=np.float64)
    vox_mm3 = float(np.prod(spacing))
    has_tumor = bool(gt.any())

    ctx = blob_gate.GateContext(mri, norm=gate_norm)
    masks, blobs, _ = postprocess.select_components(p, [gate_model], ctx, vox_mm3, device, gt=gt)
    masks["M1_Top1_Rec"] = postprocess.recover_boundary(p, masks["M1_Top1"], spacing)

    row = {"Case_ID": case_id, "Fold": fold, "Has_Tumor": int(has_tumor), "GT_Vol_cc": gt.sum() * vox_mm3 / 1000,
           "Spacing": "x".join(f"{s:.3f}" for s in spacing), "N_Candidates": len(blobs),
           "Dataset": "TCIA_VS_SEG" if case_id.upper().startswith("VS_SEG") else "UCSD_VS_Longitudinal"}
    surf = metrics.Surface(gt, spacing)
    for s in STRATS:
        if has_tumor:
            for k, v in metrics.full_metrics(masks[s], gt, spacing, surf).items():
                row[f"{s}_{k}"] = v
        else:
            row[f"{s}_FP_Vol_cc"] = float(masks[s].sum()) * vox_mm3 / 1000
            row[f"{s}_Any_FP"] = int(masks[s].any())

    comp_rows = []
    if has_tumor:
        hmin, hspan = features.head_box(mri)
        bstats = features.brain_stats(mri)
        lab, n = label(masks["Raw"])
        counts = np.bincount(lab.ravel())
        objs = find_objects(lab)
        for b in range(1, n + 1):
            if counts[b] < 10:
                continue
            sl = objs[b - 1]
            if not np.any((lab[sl] == b) & (gt[sl] > 0)):
                continue  # false-positive component: not used for training
            comp = (lab == b).astype(np.uint8)
            for rec in (0, 1):
                m = postprocess.recover_boundary(p, comp, spacing) if rec else comp
                d, h, _ = metrics.dice_hd95_assd(m, gt, spacing, surf)
                f = features.extract_features(m, p, mri, spacing, hmin, hspan, stats=bstats)
                comp_rows.append({"case_id": case_id, "fold": fold, "blob_id": b, "recovered": rec,
                                  **f, "target_dice": d, "target_hd95": h})
    return row, comp_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--gate-norm", choices=["legacy", "train_matched"], default="train_matched")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(cfg.runtime.get("sitk_threads", 8)))
    device = torch_device(cfg)
    out = Path(args.out_dir)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    splits = json.load(open(cfg.path("internal.splits_json")))
    oof_dirs = cfg.paths("internal.oof_dirs")
    import torch

    for k in args.folds:
        model = blob_gate.AnatomicalBlobGate().to(device)
        model.load_state_dict(torch.load(cfg.path("models.blob_gate_dir") / f"blob_gate_fold_{k}.pth",
                                         map_location=device))
        model.eval()
        ids = splits[k]["val"] if not args.cases else [c for c in splits[k]["val"] if c in set(args.cases)]
        for cid in tqdm(ids, desc=f"fold {k}", mininterval=2.0):
            fp = out / "rows" / f"{cid}.json"
            if fp.exists():
                continue
            t0 = time.time()
            try:
                res = process(cid, k, cfg, model, device, args.gate_norm, oof_dirs[k])
            except Exception as exc:
                print(f"\n[{cid}] FAILED: {exc!r}")
                continue
            if res is None:
                continue
            row, comps = res
            row["sec"] = time.time() - t0
            json.dump({"row": row, "comps": comps}, open(fp, "w"), default=float)

    rows = [json.load(open(p)) for p in sorted((out / "rows").glob("*.json"))]
    pd.DataFrame([r["row"] for r in rows]).to_csv(out / "Internal_CV_PerCase.csv", index=False)
    pd.DataFrame([c for r in rows for c in r["comps"]]).to_csv(out / "Training_Components_Features.csv", index=False)
    print(f"{len(rows)} cases -> {out}")


if __name__ == "__main__":
    main()

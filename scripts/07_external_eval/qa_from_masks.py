"""QA report (metrics, dual-model concordance, 24 features) for a chosen set of saved final masks.

Recomputes the `Master_Full_Geometric_QA_Report.csv` of run_external_pipeline.py for masks saved
as <run>/cases/<arm>/<case>/<case>_<model>_<suffix>.nii.gz (suffix `Final` = gate + rules,
`FinalRec` = + 3D recovery), with the same library functions, so the triage and meta-learner can
be run on either version without repeating the whole pipeline. Also reports agreement between the
two versions (DSC_inter / HD95 between `Final` and `FinalRec`) per model.

Validation: with --suffix FinalRec it reproduces the QA rows written by the final run.

Usage: python qa_from_masks.py --run-dir <work>/final --suffix Final --out <csv> [--arms A B] [--cases ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, features, io, metrics, triage  # noqa: E402
from vsseg.config import load_config  # noqa: E402

ARMS = {"A": (cases.ARM_A, "ArmA_ceT1", "external.arma_images", "predictions.our_arma", "predictions.kuj_arma", False),
        "B": (cases.ARM_B, "ArmB_hrT2", "external.armb_images", "predictions.our_armb", "predictions.kuj_armb", True)}


def qa_case(cid, cdir, arm, cfg, suffix):
    name, tag, img_key, our_key, kuj_key, t2 = arm
    gt_img = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
    mri_img = sitk.ReadImage(str(io.find_case_file(cfg.path(img_key), cid)))
    p_our = io.load_probability_map_sitk(cfg.path(our_key), cid, mri_img)
    p_kuj = io.load_probability_map_sitk(cfg.path(kuj_key), cid, mri_img)
    if t2:
        tfm = sitk.ReadTransform(str(cdir / f"{cid}_T2_to_T1c.tfm"))
        t1c = sitk.ReadImage(str(io.find_case_file(cfg.path("external.arma_images"), cid)))
        mri_img, p_our, p_kuj = (io.resample_like(x, t1c, tfm) for x in (mri_img, p_our, p_kuj))
    mri, gt = io.to_xyz(mri_img), (io.to_xyz(gt_img, np.uint8) > 0).astype(np.uint8)
    sp = np.array(mri_img.GetSpacing(), dtype=np.float32)
    p = {"Our_Model": io.to_xyz(p_our), "Kujawa": io.to_xyz(p_kuj)}
    if t2:
        p["Ensemble_Max"] = np.maximum(p["Our_Model"], p["Kujawa"])
    masks = {m: (io.to_xyz(sitk.ReadImage(str(cdir / f"{cid}_{m}_{suffix}.nii.gz")), np.uint8) > 0).astype(np.uint8)
             for m in p}
    row = {"Arm": name, "Case_ID": cid, "Is_Bilateral_7": int(cases.is_bilateral(cid)),
           "Is_Case_002": int(cases.is_legacy_top2(cid)), "GT_Vol_cc": float(gt.sum()) * float(np.prod(sp)) / 1000.0}
    conc = metrics.inter_model_concordance(masks["Our_Model"], masks["Kujawa"], sp)
    conc["DualModel_Triage_Tier"] = triage.concordance_tier(conc["DualModel_DSC_inter"], conc["DualModel_HD95_inter_mm"])
    row.update(conc)
    surf = metrics.Surface(gt, sp)
    hmin, hspan = features.head_box(mri)
    bstats = features.brain_stats(mri)
    for m in p:
        row.update({f"{m}_{k}": v for k, v in metrics.full_metrics(masks[m], gt, sp, surf).items()})
        row.update(features.extract_features(masks[m], p[m], mri, sp, hmin, hspan, prefix=f"{m}_feat_", stats=bstats))
        other = "FinalRec" if suffix == "Final" else "Final"
        f_other = cdir / f"{cid}_{m}_{other}.nii.gz"
        if f_other.exists():
            mo = (io.to_xyz(sitk.ReadImage(str(f_other)), np.uint8) > 0).astype(np.uint8)
            c = metrics.inter_model_concordance(masks[m], mo, sp)
            row[f"{m}_vs_{other}_DSC"] = c["DualModel_DSC_inter"]
            row[f"{m}_vs_{other}_HD95_mm"] = c["DualModel_HD95_inter_mm"]
            row[f"{m}_vs_{other}_VolRatio"] = float(mo.sum()) / max(float(masks[m].sum()), 1.0)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--suffix", default="Final", choices=["Final", "FinalRec"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", default=["A", "B"])
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(cfg.runtime.get("sitk_threads", 8)))
    rows = []
    for a in args.arms:
        arm = ARMS[a]
        cdirs = sorted(d for d in (Path(args.run_dir) / "cases" / arm[1]).iterdir()
                       if d.is_dir() and (d / f"{d.name}_GT.nii.gz").exists())
        if args.cases:
            cdirs = [d for d in cdirs if d.name in set(args.cases)]
        for d in tqdm(cdirs, desc=f"QA {arm[1]} ({args.suffix})", mininterval=2):
            try:
                rows.append(qa_case(d.name, d, arm, cfg, args.suffix))
            except Exception as exc:
                print(f"\n[{d.name}] FAILED: {exc!r}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()

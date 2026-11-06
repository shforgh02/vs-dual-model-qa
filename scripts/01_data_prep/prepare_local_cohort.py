"""Institutional external cohort (Gamma Knife planning MRI) -> NIfTI. PRIVATE DATA.

Per patient folder (<number> - <name>, subfolders T1+Gd, T1, T2 exported from GammaPlan):
N4 bias correction; the reference contour is rasterised from RTSS.dcm of the series it was drawn
on (normally T1+Gd); T1 and T2 are rigidly registered to ceT1 (Euler 3D, Mattes MI, 3-level
pyramid, B-spline resampling; tumour-region metric mask when the contour was drawn on that
series); the contour is moved to ceT1 space if needed. Output IDs are VS_<number> only.

Later per-case QA corrections produced the evaluation folders used in the paper
(Consolidated_ArmA_Final_105 / Consolidated_ArmB_Final_104), followed by the reference
calibration in ../04_gt_calibration. This script documents the initial conversion; patient folders
are identifiable and must never be shared.

Usage: python prepare_local_cohort.py --dicom-root <private> --out-dir <private/Dataset101>
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import SimpleITK as sitk

from common import load_dicom_series, n4_bias_correction, register_rigid_mi, rtstruct_to_mask


def case_id(folder_name: str) -> str:
    m = re.search(r"\d+", folder_name.split("-")[0])
    tx = re.search(r"Tx\d+", folder_name)
    return f"VS_{int(m.group()) if m else 999:03d}" + (f"_{tx.group()}" if tx else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dicom-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    imgs, lbls = Path(args.out_dir) / "imagesTs", Path(args.out_dir) / "labelsTs"
    imgs.mkdir(parents=True, exist_ok=True)
    lbls.mkdir(parents=True, exist_ok=True)
    done = 0
    for pdir in sorted(d for d in Path(args.dicom_root).iterdir() if d.is_dir() and d.name != "nnUNet_raw"):
        cid = case_id(pdir.name)  # never log the folder name (contains the patient's name)
        src = next(((m, pdir / m / "RTSS.dcm") for m in ("T1+Gd", "T2", "T1") if (pdir / m / "RTSS.dcm").exists()),
                   (None, None))
        if not all((pdir / m).exists() for m in ("T1+Gd", "T1", "T2")) or src[0] is None:
            logging.warning(f"{cid}: missing series or RTSS, skipped")
            continue
        try:
            series = {m: load_dicom_series(pdir / m) for m in ("T1+Gd", "T1", "T2")}
            t1c = n4_bias_correction(series["T1+Gd"][0])
            t1 = n4_bias_correction(series["T1"][0])
            t2 = n4_bias_correction(series["T2"][0])
            ref = {"T1+Gd": t1c, "T1": series["T1"][0], "T2": series["T2"][0]}[src[0]]
            raw = rtstruct_to_mask(series[src[0]][1], src[1], ref)
            reg_t1, tfm_t1 = register_rigid_mi(t1c, t1, raw if src[0] == "T1" else None)
            reg_t2, tfm_t2 = register_rigid_mi(t1c, t2, raw if src[0] == "T2" else None)
            if src[0] == "T1+Gd":
                mask = raw
            else:
                mask = sitk.Resample(raw, t1c, tfm_t1 if src[0] == "T1" else tfm_t2, sitk.sitkNearestNeighbor, 0.0)
            sitk.WriteImage(t1c, str(imgs / f"{cid}_0000.nii.gz"))
            sitk.WriteImage(reg_t1, str(imgs / f"{cid}_0001.nii.gz"))
            sitk.WriteImage(reg_t2, str(imgs / f"{cid}_0002.nii.gz"))
            sitk.WriteImage(mask, str(lbls / f"{cid}.nii.gz"))
            done += 1
        except Exception as exc:
            logging.error(f"{cid}: {exc}")
    logging.info(f"{done} patients written to {args.out_dir}")


if __name__ == "__main__":
    main()

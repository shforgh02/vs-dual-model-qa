"""TCIA Vestibular-Schwannoma-SEG (Shapey et al., 242 patients) -> nnU-Net format.

Per patient: ceT1 and hrT2 DICOM series and the RTSTRUCT; N4 bias correction; hrT2 moved to
ceT1 with the clinical Gamma Knife registration matrix shipped with the dataset
(registration_matrices/vs_gk_<n>_t2/inv_T2_LPS_to_T1_LPS.tfm, or the inverse of the T1 file);
the reference contour is rasterised on the series it references and moved to ceT1 if needed.
Output: <case>_0000 (ceT1), <case>_0002 (hrT2), labels <case>.nii.gz; IDs VS_SEG_xxx.

Usage: python prepare_tcia_vs_seg.py --tcia-root <Vestibular-Schwannoma-SEG> --out-dir <Dataset102>
"""
from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path

import pydicom
import SimpleITK as sitk

from common import load_dicom_series, n4_bias_correction, resample_bspline, rtstruct_to_mask


def clinical_transform(matrix_root: Path, case_id: str):
    n = int(re.search(r"\d+", case_id).group())
    p = matrix_root / f"vs_gk_{n}_t2" / "inv_T2_LPS_to_T1_LPS.tfm"
    if p.exists():
        return sitk.ReadTransform(str(p))
    p = matrix_root / f"vs_gk_{n}_t1" / "inv_T1_LPS_to_T2_LPS.tfm"
    return sitk.ReadTransform(str(p)).GetInverse() if p.exists() else None


def map_series(patient_dir: Path) -> dict:
    out = {"ceT1": None, "T2": None, "RTSTRUCT": None, "ref_uid": None}
    for root, _, files in os.walk(patient_dir):
        dcm = [f for f in files if f.endswith(".dcm")]
        if not dcm:
            continue
        try:
            ds = pydicom.dcmread(os.path.join(root, dcm[0]), stop_before_pixels=True, force=True)
        except Exception:
            continue
        if ds.Modality == "MR":
            desc = getattr(ds, "SeriesDescription", "").lower()
            if "t1" in desc or "mpr" in desc:
                out["ceT1"] = (root, ds.SeriesInstanceUID)
            elif "t2" in desc or "ciss" in desc or "fiesta" in desc:
                out["T2"] = (root, ds.SeriesInstanceUID)
        elif ds.Modality == "RTSTRUCT":
            out["RTSTRUCT"] = os.path.join(root, dcm[0])
            try:
                out["ref_uid"] = (ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                                  .RTReferencedSeriesSequence[0].SeriesInstanceUID)
            except Exception:
                out["ref_uid"] = None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tcia-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = Path(args.tcia_root)
    matrices = root / "Vestibular-Schwannoma-SEG_matrices-Mar-2021" / "registration_matrices"
    search = root / "vestibular_schwannoma_seg" if (root / "vestibular_schwannoma_seg").exists() else root
    imgs, lbls = Path(args.out_dir) / "imagesTr", Path(args.out_dir) / "labelsTr"
    imgs.mkdir(parents=True, exist_ok=True)
    lbls.mkdir(parents=True, exist_ok=True)
    done = 0
    for pdir in sorted(d for d in search.iterdir() if d.is_dir() and "VS-SEG" in d.name):
        cid = pdir.name.replace("-", "_")
        tfm = clinical_transform(matrices, pdir.name)
        s = map_series(pdir)
        if tfm is None or not (s["ceT1"] and s["T2"] and s["RTSTRUCT"]):
            logging.warning(f"{cid}: missing matrix or series, skipped")
            continue
        try:
            t1c, t1c_files = load_dicom_series(s["ceT1"][0], largest=False)
            t2, t2_files = load_dicom_series(s["T2"][0], largest=False)
            on_t1 = s["ref_uid"] == s["ceT1"][1]
            raw = rtstruct_to_mask(t1c_files if on_t1 else t2_files, s["RTSTRUCT"], t1c if on_t1 else t2)
            t1c, t2 = n4_bias_correction(t1c), n4_bias_correction(t2)
            t2_on_t1 = resample_bspline(t2, t1c, tfm)
            mask = raw if on_t1 else sitk.Resample(raw, t1c, tfm, sitk.sitkNearestNeighbor, 0.0)
            sitk.WriteImage(t1c, str(imgs / f"{cid}_0000.nii.gz"))
            sitk.WriteImage(t2_on_t1, str(imgs / f"{cid}_0002.nii.gz"))
            sitk.WriteImage(mask, str(lbls / f"{cid}.nii.gz"))
            done += 1
        except Exception as exc:
            logging.error(f"{cid}: {exc}")
    logging.info(f"{done} TCIA patients written to {args.out_dir}")


if __name__ == "__main__":
    main()

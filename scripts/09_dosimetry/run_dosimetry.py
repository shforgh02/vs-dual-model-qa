"""Dosimetric evaluation of reference and automated contours on the clinical Gamma Knife plan.

For each case: read the RTDOSE grid, compute PIV (dose >= Rx) and half-PIV, map every mask
(GT, Our_Model, Kujawa, Ensemble_Max) onto the dose grid (nearest-neighbour "Raw" and
anti-aliased "G75"), and compute coverage, selectivity, Paddick CI, RTOG CI, GI and DVH points.

Two routes to the dose grid:
  --dose-frame T2_registered   (legacy) RTDOSE exported in the T2 frame; translation-only MI
                               registration T1+Gd DICOM -> T2 DICOM (unseeded random sampling).
  --dose-frame T1Gd_identity   (final) RTDOSE exported in the T1+Gd frame. The canonical ceT1
                               NIfTI has the same geometry as the T1+Gd DICOM series (checked per
                               case), so no registration is needed; falls back to seeded
                               registration if the geometry differs.
Prescription:
  --rx-source clinical         (legacy) de-identified clinical table, 12 Gy if missing
  --rx-source rtplan           (final) TargetPrescriptionDose from the RTPLAN in the same frame,
                               cross-checked against the clinical table

Usage
  python run_dosimetry.py --cases-dir <work>/final/cases --masks Final --out <csv> \
         --dose-frame T1Gd_identity --rx-source rtplan --exclusions dosimetry_exclusions.csv
"""
from __future__ import annotations

import argparse
import gc
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, dosimetry, io, registration  # noqa: E402
from vsseg.config import load_config  # noqa: E402

warnings.filterwarnings("ignore")
ARMS = [(cases.ARM_A, "ArmA_ceT1"), (cases.ARM_B, "ArmB_hrT2")]
LEGACY_DEFAULT_RX = 12.0


def series_dirs(root: Path):
    """{folder name (upper): path} for image-series folders that contain RT exports."""
    out = {}
    for sub in sorted(p for p in root.rglob("*") if p.is_dir()):
        if (sub / "RTDOSE.dcm").exists() or any("RTDOSE" in f.name.upper() for f in sub.glob("*.dcm")):
            out[sub.name.upper()] = sub
    return out


def rtplan_prescription(folder: Path):
    import pydicom

    plans = [f for f in folder.glob("*.dcm") if "RTPLAN" in f.name.upper()]
    if not plans:
        return None, None
    ds = pydicom.dcmread(str(plans[0]), stop_before_pixels=True)
    rx = None
    for ref in getattr(ds, "DoseReferenceSequence", []):
        if hasattr(ref, "TargetPrescriptionDose"):
            rx = float(ref.TargetPrescriptionDose)
            break
    fx = None
    for fg in getattr(ds, "FractionGroupSequence", []):
        fx = int(getattr(fg, "NumberOfFractionsPlanned", 0)) or None
    return rx, fx


def geometry_matches(a: sitk.Image, b: sitk.Image, tol_mm: float = 0.01) -> bool:
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=tol_mm)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4))


def same_physical_image(canonical: sitk.Image, dicom: sitk.Image, center, half_mm: float = 35.0) -> float:
    """Normalised cross-correlation between the canonical NIfTI and the DICOM series resampled onto it
    with the identity transform, inside a 70 mm cube around the tumour. ~1 when the two are the same
    acquisition stored on different voxel grids (e.g. reoriented), so no registration is needed."""
    roi = dosimetry._crop(canonical, center, half_mm)
    a = sitk.GetArrayFromImage(sitk.Cast(roi, sitk.sitkFloat32)).ravel()
    b = sitk.GetArrayFromImage(io.resample_like(sitk.Cast(dicom, sitk.sitkFloat32), roi)).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases-dir", required=True, help="<run>/cases (contains ArmA_ceT1/, ArmB_hrT2/)")
    ap.add_argument("--masks", nargs="+", default=["FinalRec"],
                    help="mask suffixes: <case>_<model>_<suffix>.nii.gz; first = primary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dose-frame", choices=["T2_registered", "T1Gd_identity"], default="T1Gd_identity")
    ap.add_argument("--rx-source", choices=["clinical", "rtplan"], default="rtplan")
    ap.add_argument("--seed", type=int, default=42, help="registration sampling seed (-1 = unseeded)")
    ap.add_argument("--exclusions", default=None, help="CSV with Case_ID column (and Reason)")
    ap.add_argument("--exclude-uids", nargs="*", type=int, default=[])
    ap.add_argument("--arms", nargs="+", default=["A", "B"])
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(cfg.runtime.get("sitk_threads", 8)))
    seed = None if args.seed < 0 else args.seed

    excluded = set(args.exclude_uids)
    if args.exclusions:
        excluded |= {cases.case_uid(c) for c in pd.read_csv(args.exclusions)["Case_ID"]}
    clinical = pd.read_csv(cfg.path("private.rx_dose_csv")).set_index("UID")
    patients = dosimetry.build_patient_cache(cfg.path("private.dicom_root"))

    out_csv = Path(args.out)
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(prev["Arm"] + "|" + prev["Case_ID"])

    arm_letter = {"ArmA_ceT1": "A", "ArmB_hrT2": "B"}
    for arm_name, arm_tag in [a for a in ARMS if arm_letter[a[1]] in args.arms]:
        arm_dir = Path(args.cases_dir) / arm_tag
        case_dirs = sorted(d for d in arm_dir.iterdir() if d.is_dir() and (d / f"{d.name}_GT.nii.gz").exists())
        if args.cases:
            case_dirs = [d for d in case_dirs if d.name in set(args.cases)]
        for cdir in tqdm(case_dirs, desc=f"Dosimetry {arm_tag}"):
            cid = cdir.name
            uid = cases.case_uid(cid)
            if uid in excluded or f"{arm_name}|{cid}" in done:
                continue
            root = patients.get(uid)
            if root is None:
                print(f"\n[{cid}] no DICOM folder")
                continue
            try:
                row = evaluate_case(cid, uid, arm_name, cdir, root, clinical, args, seed, cfg)
            except Exception as exc:
                print(f"\n[{cid}] FAILED: {exc!r}")
                continue
            if row is None:
                continue
            pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            gc.collect()
    print(f"Done -> {out_csv}")


def evaluate_case(cid, uid, arm_name, cdir, root, clinical, args, seed, cfg):
    rx_clin = float(clinical.loc[uid, "Rx_Dose_Gy"]) if uid in clinical.index else np.nan
    fx_clin = int(clinical.loc[uid, "Fractions"]) if uid in clinical.index else None
    gt_img = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
    center = registration.tumor_physical_center(gt_img, sitk.GetArrayViewFromImage(gt_img) > 0)

    if args.dose_frame == "T2_registered":
        rtdose, t1c_dir, t2_dir = dosimetry.find_patient_dicom(uid, {uid: root})
        if not rtdose or not t1c_dir or not t2_dir:
            return None
        dose_img, dose, vox_cc = dosimetry.read_rtdose(rtdose)
        tfm = dosimetry.register_canonical_to_planning(dosimetry.read_series(t2_dir, largest=False),
                                                       dosimetry.read_series(t1c_dir, largest=False), center, seed=seed)
        frame, geo_ok, align, ncc = rtdose.parent.name, None, "T2 registration", None
        rx_plan, fx_plan = rtplan_prescription(rtdose.parent)
    else:
        dirs = series_dirs(root)
        t1c_key = next((k for k in dirs if "T1" in k and ("GD" in k or "CE" in k or "+" in k)), None)
        if t1c_key is None:
            print(f"\n[{cid}] no T1+Gd RT export")
            return None
        frame_dir = dirs[t1c_key]
        dose_img, dose, vox_cc = dosimetry.read_rtdose(next(frame_dir.glob("*RTDOSE*.dcm")))
        canonical = sitk.ReadImage(str(io.find_case_file(cfg.path("external.arma_images"), cid)))
        dicom_t1c = dosimetry.read_series(frame_dir)
        geo_ok = geometry_matches(canonical, dicom_t1c)
        ncc = 1.0 if geo_ok else same_physical_image(canonical, dicom_t1c, center)
        if geo_ok or ncc >= 0.90:   # same acquisition (possibly on another voxel grid): identity is exact
            tfm, align = sitk.TranslationTransform(3), ("identical grid" if geo_ok else "same image, regridded")
        else:
            tfm, align = dosimetry.register_canonical_to_planning(dicom_t1c, canonical, center, seed=seed), "registered"
        frame = frame_dir.name
        rx_plan, fx_plan = rtplan_prescription(frame_dir)

    if args.rx_source == "rtplan" and rx_plan:
        rx, rx_src = rx_plan, "RTPLAN"
    elif not np.isnan(rx_clin):
        rx, rx_src = rx_clin, "clinical"
    else:
        rx, rx_src = (rx_plan, "RTPLAN") if rx_plan else (LEGACY_DEFAULT_RX, "default_12Gy")

    piv_cc = float(np.sum(dose >= rx) * vox_cc)
    half_piv_cc = float(np.sum(dose >= 0.5 * rx) * vox_cc)
    shift = registration.shift_magnitude_mm(tfm, center)
    row = {"Case_ID": cid, "UID": uid, "Arm": arm_name, "Rx_Dose_Gy": rx, "Rx_Source": rx_src,
           "Rx_Clinical_Gy": rx_clin, "Rx_RTPLAN_Gy": rx_plan, "Fractions_Clinical": fx_clin,
           "Fractions_RTPLAN": fx_plan, "Dose_Frame": frame, "Geometry_Match": geo_ok, "Alignment": align if args.dose_frame == "T1Gd_identity" else "T2 registration", "Identity_NCC": ncc if args.dose_frame == "T1Gd_identity" else None,
           "Reg_Shift_mm": shift, "PIV_Vol_cc": piv_cc, "Half_PIV_Vol_cc": half_piv_cc, "Dosimetry_Flag": "OK"}

    masks = {"GT": gt_img}
    primary = args.masks[0]
    for suffix in args.masks:
        for f in sorted(cdir.glob(f"{cid}_*_{suffix}.nii.gz")):
            model = f.name[len(cid) + 1: -len(f"_{suffix}.nii.gz")]
            masks[model if suffix == primary else f"{model}_{suffix}"] = sitk.ReadImage(str(f))
    for name, img in masks.items():
        raw, g75 = dosimetry.mask_to_dose_grid(img, dose_img, tfm)
        for variant, m in (("Raw", raw), ("G75", g75)):
            for k, v in dosimetry.dose_metrics(m, dose, rx, piv_cc, half_piv_cc, vox_cc).items():
                row[f"{name}_{variant}_{k}"] = v
    for name in masks:
        if name == "GT":
            continue
        for d, k in (("Cov", "Coverage"), ("Sel", "Selectivity"), ("Vol", "Vol_cc"), ("PCI", "PCI")):
            row[f"Delta_{d}_{name}_G75"] = row[f"{name}_G75_{k}"] - row[f"GT_G75_{k}"]
    if row["GT_G75_Coverage"] < 90.0:
        row["Dosimetry_Flag"] = "LOW_GT_COV"
    return row


if __name__ == "__main__":
    main()

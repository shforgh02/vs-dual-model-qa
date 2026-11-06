"""Gamma Knife dosimetric evaluation of contours on the clinical RTDOSE grid.

The clinical plan (isocentres, sectors, weights) is fixed; only the target contour changes.
Masks are moved from the canonical ceT1 NIfTI space onto the RTDOSE grid with a
translation-only MI registration (canonical ceT1 -> stereotactic planning MRI), then
anti-aliased: recursive Gaussian sigma = 0.75 mm, linear resampling, iso-level tau = 0.45
("G75"). Nearest-neighbour resampling ("Raw") is kept for comparison.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

G75_SIGMA_MM = 0.75
G75_TAU = 0.45
DOSE_METRICS = ["Vol_cc", "Coverage", "Selectivity", "PCI", "RTOG_CI", "GI",
                "Dmin", "Dmean", "Dmax", "D99", "D95", "D90", "D50"]


def ensure_3d(img: sitk.Image | None) -> sitk.Image | None:
    if img is None:
        return None
    if img.GetDimension() == 4:
        size = list(img.GetSize())
        size[3] = 0
        ex = sitk.ExtractImageFilter()
        ex.SetSize(size)
        ex.SetIndex([0, 0, 0, 0])
        return ex.Execute(img)
    if img.GetDimension() == 2:
        return sitk.JoinSeriesImageFilter().Execute([img])
    return img


# --- DICOM discovery (folder names start with the case number; contents are identifiable) ---
def build_patient_cache(dicom_root: Path) -> dict[int, Path]:
    cache = {}
    if not Path(dicom_root).exists():
        return cache
    for d in Path(dicom_root).iterdir():
        if d.is_dir():
            digits = "".join(filter(str.isdigit, d.name.split("-")[0].split("_")[0].strip()))
            if digits:
                cache[int(digits)] = d
    return cache


def find_patient_dicom(uid: int, cache: dict[int, Path]):
    """(RTDOSE file, ceT1 series dir, T2/planning series dir) for one patient."""
    root = cache.get(int(uid))
    if not root or not root.exists():
        return None, None, None
    rtdose, series = None, []
    for r, _, files in os.walk(root):
        rp = Path(r)
        dcm = [f for f in files if f.upper().endswith(".DCM") or "." not in f]
        for f in files:
            if "RTDOSE" in f.upper() and f.upper().endswith(".DCM"):
                rtdose = rp / f
        img = [f for f in dcm if not any(k in f.upper() for k in ("RTDOSE", "RTSTRUCT", "RTPLAN", "RTSS"))]
        if len(img) > 10:
            series.append((rp, rp.name.upper(), len(img)))
    if not series or not rtdose:
        return rtdose, None, None
    t1c = next((p for p, n, _ in series if "T1" in n and ("GD" in n or "CE" in n or "+" in n)), None)
    if t1c is None:
        t1c = next((p for p, n, _ in series if "T1" in n), None)
    t2 = next((p for p, n, _ in series if "T2" in n), None)
    if t2 is None:
        t2 = sorted(series, key=lambda s: s[2], reverse=True)[0][0]
    return rtdose, (t1c or t2), t2


def read_series(folder: Path, largest: bool = True) -> sitk.Image:
    """Read the MRI series in a GammaPlan export folder.

    Each folder also contains the single-file RTDOSE, which GDCM reports as a separate series; the
    original code took the first series ID, which for some scans is the dose grid. largest=True
    (default) picks the series with the most files, i.e. the image. largest=False reproduces the
    original behaviour (regression only).
    """
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(str(folder))
    if largest:
        sid = max(ids, key=lambda s: len(reader.GetGDCMSeriesFileNames(str(folder), s)))
    else:
        sid = ids[0]
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(folder), sid))
    return ensure_3d(reader.Execute())


def read_rtdose(path: Path):
    """(dose image geometry, dose array in Gy (z, y, x), voxel volume cc)."""
    import pydicom

    img = ensure_3d(sitk.ReadImage(str(path)))
    ds = pydicom.dcmread(str(path))
    dose = ds.pixel_array.astype(np.float32) * float(getattr(ds, "DoseGridScaling", 1.0))
    return img, dose, float(np.prod(img.GetSpacing())) / 1000.0


def _crop(img: sitk.Image, center, half_mm=35.0) -> sitk.Image:
    img = ensure_3d(img)
    idx = img.TransformPhysicalPointToIndex(list(center[:3]))
    sp, sz = img.GetSpacing(), img.GetSize()
    r = [int(np.ceil(half_mm / sp[i])) for i in range(3)]
    lo = [max(0, idx[i] - r[i]) for i in range(3)]
    hi = [min(sz[i], idx[i] + r[i]) for i in range(3)]
    size = [int(hi[i] - lo[i]) for i in range(3)]
    if any(s <= 0 for s in size):
        return img
    return sitk.RegionOfInterest(img, size=size, index=[int(v) for v in lo])


def register_canonical_to_planning(planning_img: sitk.Image, canonical_t1c: sitk.Image, center,
                                   seed: int | None = 42) -> sitk.Transform:
    """Translation-only Mattes MI registration in a 70 mm cube around the tumour.

    seed=None reproduces the original (unseeded, non-deterministic) behaviour.
    """
    fixed = sitk.Cast(_crop(planning_img, center), sitk.sitkFloat32)
    moving = sitk.Cast(_crop(canonical_t1c, center), sitk.sitkFloat32)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    if seed is None:
        reg.SetMetricSamplingPercentage(0.30)
    else:
        reg.SetMetricSamplingPercentage(0.30, seed)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=0.01, numberOfIterations=50)
    reg.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
    try:
        return reg.Execute(fixed, moving)
    except Exception:
        return sitk.TranslationTransform(3)


def mask_to_dose_grid(mask: sitk.Image, dose_img: sitk.Image, transform):
    """(nearest-neighbour mask, G75 anti-aliased mask) on the dose grid, (z, y, x) bool."""
    nn_res = sitk.ResampleImageFilter()
    nn_res.SetReferenceImage(dose_img)
    nn_res.SetTransform(transform)
    nn_res.SetInterpolator(sitk.sitkNearestNeighbor)
    raw = sitk.GetArrayFromImage(nn_res.Execute(mask)) > 0

    smooth = sitk.SmoothingRecursiveGaussian(sitk.Cast(mask > 0, sitk.sitkFloat32), sigma=G75_SIGMA_MM)
    lin = sitk.ResampleImageFilter()
    lin.SetReferenceImage(dose_img)
    lin.SetTransform(transform)
    lin.SetInterpolator(sitk.sitkLinear)
    lin.SetDefaultPixelValue(0.0)
    g75 = sitk.GetArrayFromImage(lin.Execute(smooth)) >= G75_TAU
    return raw, g75


def dose_metrics(mask: np.ndarray, dose: np.ndarray, rx: float, piv_cc: float, half_piv_cc: float,
                 vox_cc: float) -> dict:
    """Coverage, selectivity, Paddick CI, RTOG CI, gradient index and DVH points."""
    n = int(np.sum(mask))
    if n == 0:
        return {"Vol_cc": 0.0, "Coverage": 0.0, "Selectivity": 0.0, "PCI": 0.0, "RTOG_CI": np.nan,
                "GI": np.nan, "Dmin": 0.0, "Dmean": 0.0, "Dmax": 0.0, "D99": 0.0, "D95": 0.0,
                "D90": 0.0, "D50": 0.0}
    tv = n * vox_cc
    d = dose[mask]
    ov = np.sum(mask & (dose >= rx)) * vox_cc
    return {
        "Vol_cc": float(tv),
        "Coverage": float(ov / tv * 100.0),
        "Selectivity": float(ov / piv_cc * 100.0) if piv_cc > 0 else 0.0,
        "PCI": float(ov ** 2 / (tv * piv_cc)) if tv * piv_cc > 0 else 0.0,
        "RTOG_CI": float(piv_cc / tv),
        "GI": float(half_piv_cc / piv_cc) if piv_cc > 0 else np.nan,
        "Dmin": float(np.min(d)), "Dmean": float(np.mean(d)), "Dmax": float(np.max(d)),
        "D99": float(np.percentile(d, 1.0)), "D95": float(np.percentile(d, 5.0)),
        "D90": float(np.percentile(d, 10.0)), "D50": float(np.percentile(d, 50.0)),
    }

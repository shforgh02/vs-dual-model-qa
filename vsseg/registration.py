"""Rigid hrT2 -> ceT1 registration around the tumour (external cohort, Arm B).

Mattes mutual information (64 bins, all voxels sampled), 2-level pyramid, regular-step
gradient descent, Euler 3D transform initialised on image geometry. Registration is
restricted to a 70 mm cube centred on the tumour.
"""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def tumor_physical_center(gt_img: sitk.Image, gt_arr_zyx: np.ndarray):
    """Physical centre of mass of the reference mask (image centre if empty)."""
    coords = np.argwhere(gt_arr_zyx > 0)
    if len(coords) == 0:
        return gt_img.TransformContinuousIndexToPhysicalPoint([s / 2.0 for s in gt_img.GetSize()[:3]])
    z, y, x = coords.mean(axis=0)
    return gt_img.TransformContinuousIndexToPhysicalPoint([float(x), float(y), float(z)])


def crop_to_roi(img: sitk.Image, center_physical, half_size_mm: float = 35.0) -> sitk.Image:
    idx = list(img.TransformPhysicalPointToIndex(center_physical))
    size, spacing = img.GetSize(), img.GetSpacing()
    for i in range(3):
        idx[i] = max(0, min(size[i] - 1, idx[i]))
    r = [int(np.ceil(half_size_mm / spacing[i])) for i in range(3)]
    lo = [max(0, idx[i] - r[i]) for i in range(3)]
    hi = [min(size[i], idx[i] + r[i]) for i in range(3)]
    return sitk.RegionOfInterest(img, size=[int(hi[i] - lo[i]) for i in range(3)], index=[int(v) for v in lo])


def _clip_intensities(roi: sitk.Image) -> sitk.Image:
    arr = sitk.GetArrayFromImage(roi).astype(np.float32)
    out = sitk.GetImageFromArray(np.clip(arr, np.percentile(arr, 1), np.percentile(arr, 99)))
    out.CopyInformation(roi)
    return sitk.Cast(out, sitk.sitkFloat32)


def register_t2_to_t1c(img_t2: sitk.Image, img_t1c: sitk.Image, tumor_center_physical) -> sitk.Transform:
    """Transform mapping ceT1 (fixed) physical points to hrT2 (moving) points.

    Use it with a resampler whose reference is the ceT1 grid to bring hrT2 data into ceT1 space.
    """
    t2_roi = _clip_intensities(crop_to_roi(img_t2, tumor_center_physical, 35.0))
    t1_roi = _clip_intensities(crop_to_roi(img_t1c, tumor_center_physical, 35.0))
    init = sitk.CenteredTransformInitializer(
        t1_roi, t2_roi, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=64)
    reg.SetMetricSamplingStrategy(reg.NONE)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[2, 1])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[0.5, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=0.0001, numberOfIterations=200, relaxationFactor=0.5)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(init, inPlace=False)
    try:
        return reg.Execute(t1_roi, t2_roi)
    except Exception as exc:  # pragma: no cover - logged and replaced by identity
        print(f"Rigid registration failed ({exc}); using identity.")
        return sitk.Euler3DTransform()


def shift_magnitude_mm(transform: sitk.Transform, point) -> float:
    p0 = np.asarray(point, dtype=np.float64)
    p1 = np.asarray(transform.TransformPoint(tuple(p0)), dtype=np.float64)
    return float(np.linalg.norm(p1 - p0))

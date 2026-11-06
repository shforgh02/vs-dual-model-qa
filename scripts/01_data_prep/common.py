"""Shared helpers for data preparation."""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np
import SimpleITK as sitk

TUMOUR_ROI_KEYWORDS = ["tv", "gtv", "tumor", "tumour", "target", "pi", "vs", "schwannoma", "lesion", "acoustic", "an"]


def load_dicom_series(folder, largest: bool = True):
    """Read the (largest) DICOM series in a folder as float32. Returns (image, file names)."""
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(str(folder))
    if not ids:
        return None, None
    sid = max(ids, key=lambda s: len(reader.GetGDCMSeriesFileNames(str(folder), s))) if largest else ids[0]
    names = reader.GetGDCMSeriesFileNames(str(folder), sid)
    reader.SetFileNames(names)
    img = reader.Execute()
    if img.GetNumberOfComponentsPerPixel() > 1:
        img = sitk.VectorIndexSelectionCast(img, 0, sitk.sitkFloat32)
    return sitk.Cast(img, sitk.sitkFloat32), names


def n4_bias_correction(image: sitk.Image, shrink: int = 4) -> sitk.Image:
    """N4 bias-field correction on a shrunk copy (Otsu foreground mask), applied at full resolution.
    The z shrink factor is limited for thin acquisitions (e.g. 14-slice IAC scans)."""
    mask = sitk.OtsuThreshold(image, 0, 1, 200)
    sz = max(1, min(shrink, image.GetSize()[2] // 2))
    factors = [shrink, shrink, sz]
    corr = sitk.N4BiasFieldCorrectionImageFilter()
    corr.Execute(sitk.Shrink(image, factors), sitk.Shrink(mask, factors))
    return sitk.Divide(sitk.Cast(image, sitk.sitkFloat32), sitk.Exp(corr.GetLogBiasFieldAsImage(image)))


def rtstruct_to_mask(dicom_names, rtss_path, ref_img: sitk.Image, keywords=TUMOUR_ROI_KEYWORDS) -> sitk.Image:
    """Rasterise the tumour ROI of an RTSTRUCT onto its reference series (rt_utils)."""
    from rt_utils import RTStructBuilder

    with tempfile.TemporaryDirectory() as tmp:
        for f in dicom_names:
            shutil.copy(f, tmp)
        shutil.copy(rtss_path, os.path.join(tmp, "RTSS.dcm"))
        rt = RTStructBuilder.create_from(dicom_series_path=tmp, rt_struct_path=os.path.join(tmp, "RTSS.dcm"))
        rois = rt.get_roi_names()
        hits = [r for r in rois if any(k in r.lower() for k in keywords)]
        roi = hits[0] if hits else rois[0]
        arr = np.transpose(rt.get_roi_mask_by_name(roi), (2, 0, 1)).astype(np.uint8)
    mask = sitk.GetImageFromArray(arr)
    mask.CopyInformation(ref_img)
    return mask


def register_rigid_mi(fixed: sitk.Image, moving: sitk.Image, moving_mask=None, pyramid: bool = True):
    """Euler 3D, Mattes MI (50 bins, 10 % random sampling), gradient descent; B-spline resampling.
    Returns (resampled moving image, transform)."""
    init = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                             sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.1)
    if moving_mask is not None:
        dil = sitk.BinaryDilateImageFilter()
        dil.SetKernelRadius(5)
        reg.SetMetricMovingImageMask(dil.Execute(moving_mask))
    if pyramid:
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([2, 1, 0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(init, inPlace=False)
    try:
        tfm = reg.Execute(fixed, moving)
    except Exception:
        tfm = init
    return resample_bspline(moving, fixed, tfm), tfm


def resample_bspline(moving: sitk.Image, fixed: sitk.Image, tfm) -> sitk.Image:
    res = sitk.ResampleImageFilter()
    res.SetReferenceImage(fixed)
    res.SetTransform(tfm)
    res.SetInterpolator(sitk.sitkBSpline)
    res.SetDefaultPixelValue(float(sitk.GetArrayViewFromImage(moving).min()))
    return res.Execute(moving)

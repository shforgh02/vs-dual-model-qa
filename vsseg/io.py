"""Image / probability-map loading and SimpleITK <-> NumPy helpers.

Convention: NumPy arrays used for analysis are in (x, y, z) index order, i.e. the
transpose of `sitk.GetArrayFromImage`, so that `spacing = img.GetSpacing()` matches axes.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def find_case_file(folder: Path, case_id: str, suffix: str = ".nii.gz") -> Path | None:
    """Return folder/<case_id>_0000<suffix> or folder/<case_id><suffix>, whichever exists."""
    for name in (f"{case_id}_0000{suffix}", f"{case_id}{suffix}"):
        p = Path(folder) / name
        if p.exists():
            return p
    return None


def to_xyz(img: sitk.Image, dtype=np.float32) -> np.ndarray:
    return sitk.GetArrayFromImage(img).transpose(2, 1, 0).astype(dtype)


def from_xyz(arr_xyz: np.ndarray, ref_img: sitk.Image, is_mask: bool = False) -> sitk.Image:
    arr_zyx = arr_xyz.transpose(2, 1, 0)
    if is_mask:
        arr_zyx = arr_zyx.astype(np.uint8)
    out = sitk.GetImageFromArray(arr_zyx)
    out.CopyInformation(ref_img)
    return out


def load_probability_map_sitk(folder: Path, case_id: str, ref_img: sitk.Image) -> sitk.Image:
    """Foreground probability as a SimpleITK image on the grid of `ref_img`.

    Reads nnU-Net `.npz` (key 'probabilities', shape (C, z, y, x); channel 1 = tumour).
    Falls back to a binary `.nii.gz` prediction (linearly resampled) if no `.npz` exists.
    """
    folder = Path(folder)
    ref_shape = sitk.GetArrayViewFromImage(ref_img).shape
    for name in (f"{case_id}.npz", f"{case_id}_0000.npz", f"{case_id}.nii.gz.npz"):
        p = folder / name
        if not p.exists():
            continue
        data = np.load(str(p))
        for key in ("probabilities", "softmax", "prob", "data"):
            if key in data:
                arr = data[key]
                if arr.ndim == 4:
                    arr = arr[1].astype(np.float32)
                else:
                    arr = arr / 255.0 if arr.max() > 1.0 else arr.astype(np.float32)
                if arr.shape != ref_shape and arr.T.shape == ref_shape:
                    arr = arr.T
                img = sitk.GetImageFromArray(arr)
                img.CopyInformation(ref_img)
                return img

    for name in (f"{case_id}.nii.gz", f"{case_id}_0000.nii.gz"):
        p = folder / name
        if p.exists():
            warnings.warn(f"{case_id}: no .npz in {folder}; using binary mask as probability.")
            res = sitk.ResampleImageFilter()
            res.SetReferenceImage(ref_img)
            res.SetInterpolator(sitk.sitkLinear)
            res.SetDefaultPixelValue(0.0)
            return res.Execute(sitk.ReadImage(str(p)))
    raise FileNotFoundError(f"Prediction not found for {case_id} in {folder}")


def resample_like(img: sitk.Image, ref: sitk.Image, transform: sitk.Transform | None = None,
                  interpolator=sitk.sitkLinear, default: float = 0.0) -> sitk.Image:
    res = sitk.ResampleImageFilter()
    res.SetReferenceImage(ref)
    if transform is not None:
        res.SetTransform(transform)
    res.SetInterpolator(interpolator)
    res.SetDefaultPixelValue(default)
    return res.Execute(img)


class AsyncWriter:
    """Write NIfTI files on background threads (compression is the slow part)."""

    def __init__(self, workers: int = 4):
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.futures = []

    def write(self, img: sitk.Image, path: Path):
        self.futures.append(self.pool.submit(sitk.WriteImage, img, str(path)))

    def close(self):
        for f in self.futures:
            f.result()  # re-raise any write error
        self.pool.shutdown(wait=True)

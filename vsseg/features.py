"""24 uncertainty / morphology / contrast features for the QA meta-learner.

Axis order: pass (x, y, z) arrays with (x, y, z) spacing so that norm_x/norm_y/norm_z
are named correctly (the internal training features were computed in this order).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, center_of_mass, label

from .metrics import bbox_slices

EPS = 1e-7

FEATURES = [
    "vol_cc", "log_vol", "sphericity", "compactness", "surface_to_volume", "elongation_ratio",
    "conf_fg", "max_prob", "core_entropy", "boundary_entropy", "core_bound_ratio",
    "boundary_entropy_std", "uvm_cc_05", "uvm_to_vol_ratio", "margin_gradient_mean",
    "margin_gradient_std", "topo_betti0_var", "topo_betti0_range", "mri_fg_zscore_mean",
    "mri_fg_zscore_std", "halo_contrast_cohens_d", "norm_x", "norm_y", "norm_z",
]


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def head_box(mri: np.ndarray):
    """Bounding box of non-zero tissue: (min index, span) used to normalise coordinates."""
    sl, lo = bbox_slices(mri > 0, margin=0)
    if sl is None:
        return np.zeros(3, dtype=np.int64), np.maximum(np.array(mri.shape), 1)
    hi = np.array([s.stop - 1 for s in sl])
    return lo, np.maximum(hi - lo, 1)


def brain_stats(mri: np.ndarray):
    """Mean and SD of non-zero tissue intensities (computed once per scan)."""
    tissue = mri > 0
    if tissue.any():
        return float(np.mean(mri[tissue])), float(np.std(mri[tissue])) + EPS
    return 0.0, 1.0


def extract_features(mask: np.ndarray, p_map: np.ndarray, mri: np.ndarray, spacing,
                     head_min, head_span, prefix: str = "", stats=None) -> dict:
    sl0, off0 = bbox_slices(mask, margin=0)
    if sl0 is None:
        return {f"{prefix}{f}": 0.0 for f in FEATURES}
    m0 = mask[sl0] > 0
    n_vox = int(np.sum(m0))

    vox_mm3 = float(np.prod(spacing))
    vox_cc = vox_mm3 / 1000.0
    vol_cc = n_vox * vox_cc
    vol_mm3 = n_vox * vox_mm3

    com = np.asarray(center_of_mass(m0)) + off0
    norm = [float(np.clip((com[d] - head_min[d]) / head_span[d], 0.0, 1.0)) for d in range(3)]

    pos = np.argwhere(m0) + off0
    lo = np.maximum(pos.min(axis=0) - 15, 0)
    hi = np.minimum(pos.max(axis=0) + 16, p_map.shape)
    sl = tuple(slice(int(lo[d]), int(hi[d])) for d in range(3))
    p_c, m_c, mri_c = p_map[sl], mask[sl] > 0, mri[sl]

    ent = binary_entropy(p_c)
    core = binary_erosion(m_c, iterations=2) if n_vox > 150 else binary_erosion(m_c, iterations=1)
    boundary = binary_dilation(m_c, iterations=2) ^ core
    core_ent = float(np.mean(ent[core])) if core.any() else float(np.mean(ent[m_c]))
    bound_ent = float(np.mean(ent[boundary])) if boundary.any() else float(np.mean(ent[m_c]))
    bound_ent_std = float(np.std(ent[boundary])) if boundary.any() else 0.0

    uvm_cc = float(np.sum((ent > 0.5) & binary_dilation(m_c, iterations=3)) * vox_cc)

    gx, gy, gz = np.gradient(p_c, spacing[0], spacing[1], spacing[2])
    grad = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
    g_mean = float(np.mean(grad[boundary])) if boundary.any() else 0.0
    g_std = float(np.std(grad[boundary])) if boundary.any() else 0.0

    betti0 = [label(p_c >= t)[1] for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]

    border_vox = np.sum(m_c ^ binary_erosion(m_c))
    facet = (spacing[0] * spacing[1] + spacing[1] * spacing[2] + spacing[0] * spacing[2]) / 3.0
    area = border_vox * facet
    spans = (pos.max(axis=0) - pos.min(axis=0) + 1) * np.asarray(spacing)

    b_mean, b_std = stats if stats is not None else brain_stats(mri)
    fg = (mri_c[m_c] - b_mean) / b_std
    halo = binary_dilation(m_c, iterations=3) ^ m_c
    if halo.any():
        h = (mri_c[halo] - b_mean) / b_std
        cohens_d = float((np.mean(fg) - np.mean(h)) / (float(np.std(h)) + EPS))
    else:
        cohens_d = 0.0

    res = {
        "vol_cc": vol_cc, "log_vol": float(np.log1p(vol_mm3)),
        "sphericity": float((np.pi ** (1 / 3) * (6.0 * vol_mm3) ** (2 / 3)) / (area + EPS)),
        "compactness": float(area ** 1.5 / (vol_mm3 + EPS)),
        "surface_to_volume": float(area / (vol_mm3 + EPS)),
        "elongation_ratio": float(np.max(spans) / (np.min(spans) + EPS)),
        "conf_fg": float(np.mean(p_c[m_c])), "max_prob": float(np.max(p_c[m_c])),
        "core_entropy": core_ent, "boundary_entropy": bound_ent,
        "core_bound_ratio": float(core_ent / (bound_ent + EPS)), "boundary_entropy_std": bound_ent_std,
        "uvm_cc_05": uvm_cc, "uvm_to_vol_ratio": float(uvm_cc / (vol_cc + EPS)),
        "margin_gradient_mean": g_mean, "margin_gradient_std": g_std,
        "topo_betti0_var": float(np.var(betti0)), "topo_betti0_range": float(np.max(betti0) - np.min(betti0)),
        "mri_fg_zscore_mean": float(np.mean(fg)), "mri_fg_zscore_std": float(np.std(fg)),
        "halo_contrast_cohens_d": cohens_d,
        "norm_x": norm[0], "norm_y": norm[1], "norm_z": norm[2],
    }
    return {f"{prefix}{k}": v for k, v in res.items()}

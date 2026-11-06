"""Geometric agreement metrics between binary masks.

All functions are axis-order agnostic: pass `spacing` in the same axis order as the array.

Surface distances use the set of boundary voxels (voxels removed by a 6-connected erosion),
scaled to millimetres. HD95 is the 95th percentile of the pooled bidirectional
point-to-surface distances; ASSD is their mean; NSD@tau is the fraction of boundary points
(both surfaces) within tau mm of the other surface.

`max_pts=None` uses every boundary point (exact; used for the final results).
`max_pts=1200` reproduces the strided sub-sampling of the Sep-2026 notebooks (legacy).

Speed: every function first crops to the union bounding box of its inputs (margin 2),
which gives results identical to working on the full volume.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

PENALTY_DIST_MM = 50.0   # assigned when a prediction or reference is empty
EPS = 1e-7
LEGACY_MAX_PTS = 1200
CROP_MARGIN = 2

_STRUCT6 = ndi.generate_binary_structure(3, 1)


def bbox_slices(*masks, margin: int = CROP_MARGIN):
    """(slices, offset) of the union bounding box of the non-empty masks, padded by `margin`.

    Uses axis projections (much faster than argwhere on a 512 x 512 x 200 volume).
    Returns (None, None) if every mask is empty.
    """
    lo = hi = shape = None
    for m in masks:
        if m is None:
            continue
        shape = m.shape
        p01 = np.any(m, axis=2)
        if not p01.any():
            continue
        axes = [np.any(p01, axis=1), np.any(p01, axis=0), np.any(m, axis=(0, 1))]
        mlo = np.array([int(np.argmax(a)) for a in axes])
        mhi = np.array([len(a) - int(np.argmax(a[::-1])) - 1 for a in axes])
        lo = mlo if lo is None else np.minimum(lo, mlo)
        hi = mhi if hi is None else np.maximum(hi, mhi)
    if lo is None:
        return None, None
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin + 1, np.asarray(shape))
    return tuple(slice(int(lo[d]), int(hi[d])) for d in range(3)), lo.astype(np.int64)


def _surface_points_local(mask: np.ndarray, spacing, max_pts, offset) -> np.ndarray | None:
    pos = np.argwhere(mask > 0)
    if len(pos) == 0:
        return None
    lo = np.maximum(pos.min(axis=0) - 1, 0)
    hi = np.minimum(pos.max(axis=0) + 2, mask.shape)
    if np.prod(hi - lo) < 2_000_000:
        sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] > 0
        border = sub ^ ndi.binary_erosion(sub, structure=_STRUCT6)
        local = np.argwhere(border)
        if len(local) == 0:
            return None
        pts = (local + lo + offset) * spacing
    else:
        padded = np.pad(mask > 0, 1, mode="constant", constant_values=0)
        p = pos + 1
        is_border = (
            (~padded[p[:, 0] + 1, p[:, 1], p[:, 2]]) | (~padded[p[:, 0] - 1, p[:, 1], p[:, 2]])
            | (~padded[p[:, 0], p[:, 1] + 1, p[:, 2]]) | (~padded[p[:, 0], p[:, 1] - 1, p[:, 2]])
            | (~padded[p[:, 0], p[:, 1], p[:, 2] + 1]) | (~padded[p[:, 0], p[:, 1], p[:, 2] - 1])
        )
        border_pos = pos[is_border]
        if len(border_pos) == 0:
            return None
        pts = (border_pos + offset) * spacing
    if max_pts is not None and len(pts) > max_pts:
        pts = pts[:: max(1, len(pts) // max_pts)][:max_pts]
    return pts


def surface_points(mask: np.ndarray, spacing, max_pts: int | None = None) -> np.ndarray | None:
    """Boundary voxel coordinates in mm (full-volume index frame), shape (n, 3)."""
    sl, off = bbox_slices(mask)
    if sl is None:
        return None
    return _surface_points_local(mask[sl], np.asarray(spacing), max_pts, off)


class Surface:
    """Pre-computed boundary points + KD-tree (reuse the reference surface across predictions)."""

    def __init__(self, mask: np.ndarray, spacing, max_pts: int | None = None):
        self.pts = surface_points(mask, spacing, max_pts)
        self.tree = cKDTree(self.pts) if self.pts is not None else None

    @property
    def empty(self) -> bool:
        return self.pts is None


def _distances(pts_p: np.ndarray, surf_g: Surface):
    d_p2g, _ = surf_g.tree.query(pts_p)
    d_g2p, _ = cKDTree(pts_p).query(surf_g.pts)
    return d_p2g, d_g2p


def dice_hd95_assd(pred: np.ndarray, gt: np.ndarray, spacing, gt_surface: Surface,
                   max_pts: int | None = None) -> tuple[float, float, float]:
    """(DSC, HD95 mm, ASSD mm) with the empty-mask conventions of the original pipeline."""
    sl, off = bbox_slices(pred, gt)
    if sl is None:
        return 1.0, 0.0, 0.0
    p, g = pred[sl] > 0, gt[sl] > 0
    sum_p, sum_g = float(p.sum()), float(g.sum())
    if sum_p == 0 or sum_g == 0:
        return 0.0, PENALTY_DIST_MM, PENALTY_DIST_MM
    dice = 2.0 * float(np.sum(p & g)) / (sum_p + sum_g)
    if gt_surface is None or gt_surface.empty:
        return dice, PENALTY_DIST_MM, PENALTY_DIST_MM
    pts_p = _surface_points_local(p, np.asarray(spacing), max_pts, off)
    if pts_p is None:
        return dice, PENALTY_DIST_MM, PENALTY_DIST_MM
    try:
        d_p2g, d_g2p = _distances(pts_p, gt_surface)
        hd95 = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
        assd = float((np.sum(d_p2g) + np.sum(d_g2p)) / (len(pts_p) + len(gt_surface.pts)))
    except Exception:
        hd95, assd = PENALTY_DIST_MM, PENALTY_DIST_MM
    return dice, hd95, assd


def full_metrics(pred: np.ndarray, gt: np.ndarray, spacing, gt_surface: Surface,
                 max_pts: int | None = None, tau_mm: float = 1.0) -> dict:
    """All geometric metrics reported in the paper, as a flat dict."""
    vox_cc = float(np.prod(spacing)) / 1000.0
    sl, off = bbox_slices(pred, gt)
    if sl is None:
        return {"DSC": 1.0, "HD95_mm": 0.0, "ASSD_mm": 0.0, "NSD_1mm_pct": 100.0, "Vol_Pred_cc": 0.0,
                "Vol_GT_cc": 0.0, "Abs_Vol_Diff_cc": 0.0, "RVE_pct": 0.0, "Jaccard_IoU": 1.0, "VOE_pct": 0.0,
                "Precision_PPV": 1.0, "Recall_TPR": 1.0, "FP_Vol_cc": 0.0, "FN_Vol_cc": 0.0}
    p, g = pred[sl] > 0, gt[sl] > 0
    sum_p, sum_g = float(p.sum()), float(g.sum())
    vol_p, vol_g = sum_p * vox_cc, sum_g * vox_cc
    abs_diff = abs(vol_p - vol_g)
    rve = abs_diff / (vol_g + EPS) * 100.0 if vol_g > 0 else 0.0
    inter = float(np.sum(p & g))
    union = float(np.sum(p | g))
    dice = 2.0 * inter / (sum_p + sum_g)
    jacc = inter / (union + EPS)
    base = {"Vol_Pred_cc": vol_p, "Vol_GT_cc": vol_g, "Abs_Vol_Diff_cc": abs_diff, "RVE_pct": rve,
            "Jaccard_IoU": jacc, "VOE_pct": (1.0 - jacc) * 100.0,
            "Precision_PPV": inter / (sum_p + EPS) if sum_p > 0 else 0.0,
            "Recall_TPR": inter / (sum_g + EPS) if sum_g > 0 else 0.0,
            "FP_Vol_cc": float(np.sum(p & ~g)) * vox_cc, "FN_Vol_cc": float(np.sum(~p & g)) * vox_cc}
    if sum_p == 0 or sum_g == 0 or gt_surface is None or gt_surface.empty:
        return {"DSC": 0.0, "HD95_mm": PENALTY_DIST_MM, "ASSD_mm": PENALTY_DIST_MM, "NSD_1mm_pct": 0.0,
                **base, "Jaccard_IoU": 0.0, "VOE_pct": 100.0}
    pts_p = _surface_points_local(p, np.asarray(spacing), max_pts, off)
    if pts_p is None:
        return {"DSC": dice, "HD95_mm": PENALTY_DIST_MM, "ASSD_mm": PENALTY_DIST_MM, "NSD_1mm_pct": 0.0, **base}
    try:
        d_p2g, d_g2p = _distances(pts_p, gt_surface)
        n = len(pts_p) + len(gt_surface.pts)
        hd95 = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
        assd = float((np.sum(d_p2g) + np.sum(d_g2p)) / n)
        nsd = float((np.sum(d_p2g <= tau_mm) + np.sum(d_g2p <= tau_mm)) / n * 100.0)
    except Exception:
        hd95, assd, nsd = PENALTY_DIST_MM, PENALTY_DIST_MM, 0.0
    return {"DSC": dice, "HD95_mm": hd95, "ASSD_mm": assd, "NSD_1mm_pct": nsd, **base}


def inter_model_concordance(mask_a: np.ndarray, mask_b: np.ndarray, spacing,
                            max_pts: int | None = None) -> dict:
    """DSC / HD95 / ASSD between two model outputs (no reference needed)."""
    empty = {"DualModel_DSC_inter": 0.0, "DualModel_HD95_inter_mm": PENALTY_DIST_MM,
             "DualModel_ASSD_inter_mm": PENALTY_DIST_MM}
    sl, off = bbox_slices(mask_a, mask_b)
    if sl is None:
        return empty
    a, b = mask_a[sl] > 0, mask_b[sl] > 0
    sum_a, sum_b = float(a.sum()), float(b.sum())
    if sum_a == 0 or sum_b == 0:   # one or both models found nothing: gross discordance
        return empty
    dsc = 2.0 * float(np.sum(a & b)) / (sum_a + sum_b)
    sp = np.asarray(spacing)
    pts_a = _surface_points_local(a, sp, max_pts, off)
    pts_b = _surface_points_local(b, sp, max_pts, off)
    if pts_a is None or pts_b is None:
        hd95 = assd = PENALTY_DIST_MM
    else:
        try:
            d_a2b, _ = cKDTree(pts_b).query(pts_a)
            d_b2a, _ = cKDTree(pts_a).query(pts_b)
            hd95 = float(np.percentile(np.concatenate([d_a2b, d_b2a]), 95))
            assd = float((np.sum(d_a2b) + np.sum(d_b2a)) / (len(pts_a) + len(pts_b)))
        except Exception:
            hd95 = assd = PENALTY_DIST_MM
    return {"DualModel_DSC_inter": dsc, "DualModel_HD95_inter_mm": hd95, "DualModel_ASSD_inter_mm": assd}

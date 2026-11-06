"""Post-processing of nnU-Net probability maps.

Stage 1  threshold P >= 0.5 and label connected components (6-connectivity).
Stage 2  candidate selection: Raw, LCC, IPM, blob gate (tau = 0.20 or Top-1), bilateral target.
Stage 3  3D boundary recovery anchored to the stage-2 mask (`recover_boundary`).

Legacy switches (to reproduce the Sep-2026 CSVs exactly):
  bilateral_rule="gt_overlap"  bilateral cases pick the top-2 component that touches the GT.
  legacy_top2_cases            VS_002 final mask = Top-1 ∪ Top-2.
The final pipeline uses bilateral_rule="treated_side" and no per-case exceptions.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import label

from . import blob_gate
from .metrics import bbox_slices

MIN_CANDIDATE_VOXELS = 10
MAX_CANDIDATES = 8
GATE_TAU = 0.20

STRATEGIES = ["Raw", "LCC", "IPM", "M1_Tau020", "M1_Top1", "M1_Top2", "Bilat_Target"]


def select_components(p_map: np.ndarray, gate_models, gate_ctx: blob_gate.GateContext,
                      voxel_vol_mm3: float, device, gt: np.ndarray | None = None,
                      treated_side: int | None = None):
    """Run every candidate-selection strategy on one probability map.

    Returns (masks: dict strategy -> uint8 mask, blobs: list of scored candidates,
             info: dict with the ids chosen by each strategy).
    `gt` is used only for (a) the legacy GT-overlap bilateral rule and (b) bookkeeping.
    `treated_side` (+1 / -1 along x relative to the head midline) drives the
    'treated_side' bilateral rule.
    """
    raw = (p_map >= 0.5).astype(np.uint8)
    labeled, n = label(raw)
    counts = np.bincount(labeled.ravel())
    valid = [i for i in range(1, n + 1) if counts[i] >= MIN_CANDIDATE_VOXELS]
    valid = sorted(valid, key=lambda i: counts[i], reverse=True)[:MAX_CANDIDATES]

    def mask_of(ids):
        ids = tuple(ids)
        if len(ids) == 0:
            return np.zeros_like(raw)
        if len(ids) == 1:
            return (labeled == ids[0]).astype(np.uint8)
        return np.isin(labeled, ids).astype(np.uint8)

    masks = {"Raw": raw}
    info = {}
    if n > 0:
        lcc = int(np.argmax(counts[1:]) + 1)
        mass = np.bincount(labeled.ravel(), weights=p_map.ravel(), minlength=n + 1)[1:]
        ipm = int(np.argmax(mass) + 1)
        masks["LCC"], masks["IPM"] = mask_of((lcc,)), mask_of((ipm,))
    else:
        masks["LCC"] = masks["IPM"] = np.zeros_like(raw)

    blobs = blob_gate.score_components(gate_models, gate_ctx, p_map, labeled, valid, counts,
                                       voxel_vol_mm3, device, gt=gt)
    if blobs:
        top1 = blobs[0]
        top2 = blobs[1] if len(blobs) > 1 else None
        tau_ids = tuple(sorted(b["b_id"] for b in blobs if b["model1_p"] >= GATE_TAU)) or (top1["b_id"],)
        top2_ids = tuple(sorted([top1["b_id"]] + ([top2["b_id"]] if top2 else [])))
        masks["M1_Tau020"] = mask_of(tau_ids)
        masks["M1_Top1"] = mask_of((top1["b_id"],))
        masks["M1_Top2"] = mask_of(top2_ids)
        # Legacy oracle rule (GT overlap) -- kept for the regression check only
        if top1["overlap_vox"] > 0:
            gt_target = top1["b_id"]
        elif top2 is not None and top2["overlap_vox"] > 0:
            gt_target = top2["b_id"]
        else:
            gt_target = top1["b_id"]
        # Treated-side rule: highest-ranked candidate on the treated side of the head
        side_target = top1["b_id"]
        if treated_side is not None:
            midline = gate_ctx.head_min[0] + gate_ctx.head_span[0] / 2.0
            for b in blobs:
                if np.sign(b["cx"] - midline) == treated_side:
                    side_target = b["b_id"]
                    break
        masks["Bilat_Target_GT"] = mask_of((gt_target,))
        masks["Bilat_Target_Side"] = mask_of((side_target,))
        info.update(top1=top1["b_id"], top2=top2["b_id"] if top2 else None, tau_ids=tau_ids,
                    gt_target=gt_target, side_target=side_target)
    else:
        for s in ("M1_Tau020", "M1_Top1", "M1_Top2", "Bilat_Target_GT", "Bilat_Target_Side"):
            masks[s] = raw
    return masks, blobs, info


def final_mask_key(case_bilateral: bool, case_legacy_top2: bool, bilateral_rule: str,
                   use_legacy_top2: bool) -> str:
    """Which strategy defines the final (pre-recovery) mask for a case."""
    if use_legacy_top2 and case_legacy_top2:
        return "M1_Top2"
    if case_bilateral:
        return "Bilat_Target_GT" if bilateral_rule == "gt_overlap" else "Bilat_Target_Side"
    return "M1_Top1"


def treated_side_from_reference(gt: np.ndarray, gate_ctx: blob_gate.GateContext) -> int | None:
    """+1 / -1: side of the head midline (x axis) on which the treated lesion lies.

    Equivalent to the laterality stated on the treatment request; computed from the
    planning contour's centroid because laterality is not stored separately.
    """
    sl, off = bbox_slices(gt, margin=0)
    if sl is None:
        return None
    cx = np.nonzero(gt[sl])[0].mean() + off[0]
    midline = gate_ctx.head_min[0] + gate_ctx.head_span[0] / 2.0
    return int(np.sign(cx - midline)) or None


# ---------------------------------------------------------------------------
# Stage 3: 3D boundary recovery (verbatim from `Image Creation.ipynb`, 2026-10-25)
# ---------------------------------------------------------------------------
RECOVERY_PARAMS = dict(sigma_mm=(0.50, 0.50, 1.00), tau=1.0 / np.e, hyst_p=0.28,
                       tight_halo=(5, 5, 3), allowed_halo=(7, 7, 5), closing=(3, 3, 3))
ROI_MARGIN_VOX = 14


def keep_only_connected_to_anchor(candidate: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Keep candidate voxels that are 26-connected to the anchor; always keep the anchor."""
    if np.sum(anchor) == 0:
        return candidate.astype(np.uint8)
    combined = (candidate > 0) | (anchor > 0)
    lab, num = label(combined, structure=ndi.generate_binary_structure(3, 3))
    if num == 0:
        return anchor.astype(np.uint8)
    keep = np.unique(lab[anchor > 0])
    keep = keep[keep > 0]
    out = np.isin(lab, keep) & (candidate > 0)
    return (out | (anchor > 0)).astype(np.uint8)


def apply_best_3d_recovery(p_sub: np.ndarray, base_sub: np.ndarray, spacing,
                           sec_anchor_sub: np.ndarray | None = None) -> np.ndarray:
    """Recover boundary voxels lost by hard thresholding, without adding new components.

    1. Smooth P with an anisotropic Gaussian (0.5, 0.5, 1.0 mm) and threshold at 1/e.
    2. Hysteresis: also accept raw P >= 0.28 within a 5x5x3 halo of the base mask.
    3. Limit growth to a 7x7x5 halo of the base mask (or of base ∪ second anchor).
    4. Keep only voxels connected to the base mask; 3x3x3 closing; fill holes.
    """
    base_bin = base_sub > 0
    if np.sum(base_bin) == 0:
        return base_bin.astype(np.uint8)
    sx, sy, sz = max(spacing[0], 0.1), max(spacing[1], 0.1), max(spacing[2], 0.1)
    allowed_halo = ndi.binary_dilation(base_bin, structure=np.ones((7, 7, 5), dtype=bool))
    tight_halo = ndi.binary_dilation(base_bin, structure=np.ones((5, 5, 3), dtype=bool))
    p_smooth = ndi.gaussian_filter(p_sub, sigma=[0.50 / sx, 0.50 / sy, 1.00 / sz])
    tau_inv_e = 1.0 / np.e
    if sec_anchor_sub is not None and np.sum(sec_anchor_sub > 0) > 0:
        sec_bin = sec_anchor_sub > 0
        bridge_halo = ndi.binary_dilation(base_bin | sec_bin, structure=np.ones((7, 7, 5), dtype=bool))
        cand = ((p_smooth >= tau_inv_e) | ((p_sub >= 0.28) & tight_halo) | sec_bin) & bridge_halo
    else:
        cand = ((p_smooth >= tau_inv_e) | ((p_sub >= 0.28) & tight_halo)) & allowed_halo
    rec = keep_only_connected_to_anchor(cand, base_bin)
    rec = ndi.binary_fill_holes(ndi.binary_closing(rec > 0, structure=np.ones((3, 3, 3), dtype=bool)))
    return rec.astype(np.uint8)


def roi_slices(masks, shape=None, margin: int = ROI_MARGIN_VOX):
    """Bounding box of the union of `masks` plus a margin, clipped to the volume."""
    sl, _ = bbox_slices(*masks, margin=margin)
    return sl


def recover_boundary(p_map: np.ndarray, base: np.ndarray, spacing,
                     sec_anchor: np.ndarray | None = None, roi=None) -> np.ndarray:
    """Full-volume wrapper: run `apply_best_3d_recovery` inside an ROI around the anchors.

    The ROI depends only on the predicted masks (never on the reference). Because growth is
    confined to a 3-voxel halo and the Gaussian kernel is truncated at 4 sigma, results are
    identical for any ROI with margin >= 8 voxels.
    """
    out = np.zeros_like(base, dtype=np.uint8)
    if np.sum(base > 0) == 0:
        return out
    sl = roi if roi is not None else roi_slices([base, sec_anchor], base.shape)
    sec = sec_anchor[sl] if sec_anchor is not None else None
    out[sl] = apply_best_3d_recovery(p_map[sl].astype(np.float32), base[sl], spacing, sec)
    return out

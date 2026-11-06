"""Blob gate: a small 3D CNN + spatial MLP that scores each candidate connected component.

Input per candidate: a 3 x 64^3 crop centred on the component (normalised MRI, nnU-Net
foreground probability, binary component mask) and a 5-vector
[x, y, z normalised to the head bounding box, log(1 + volume_mm3) / 10, mean probability].
Output: probability that the component is tumour. Five fold models are averaged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import center_of_mass, find_objects

CROP = 64


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.drop = nn.Dropout3d(0.1)

    def forward(self, x):
        x = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.01)
        x = self.drop(self.bn2(self.conv2(x)))
        return self.pool(F.leaky_relu(x, negative_slope=0.01))


class AnatomicalBlobGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = ConvBlock3D(3, 16)
        self.block2 = ConvBlock3D(16, 32)
        self.block3 = ConvBlock3D(32, 64)
        self.block4 = ConvBlock3D(64, 128)
        self.gap = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.spatial_mlp = nn.Sequential(
            nn.Linear(5, 32), nn.LayerNorm(32), nn.LeakyReLU(0.01),
            nn.Linear(32, 32), nn.LayerNorm(32), nn.LeakyReLU(0.01),
        )
        self.drop = nn.Dropout(0.3)
        self.gate_head = nn.Sequential(
            nn.Linear(160, 64), nn.LeakyReLU(0.01), nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, img, feats):
        vis = self.gap(self.block4(self.block3(self.block2(self.block1(img))))).view(img.size(0), -1)
        anat = self.spatial_mlp(feats)
        return self.gate_head(self.drop(torch.cat([vis, anat], dim=1))).squeeze(-1)


def load_ensemble(model_dir: Path, device, n_folds: int = 5) -> list[AnatomicalBlobGate]:
    models = []
    for k in range(n_folds):
        m = AnatomicalBlobGate().to(device)
        m.load_state_dict(torch.load(Path(model_dir) / f"blob_gate_fold_{k}.pth", map_location=device))
        m.eval()
        models.append(m)
    return models


def safe_crop(vol: np.ndarray, center, size: int = CROP) -> np.ndarray:
    """size^3 crop centred on `center` (rounded), zero-padded at the volume edges."""
    half = size // 2
    starts = [int(round(c)) - half for c in center]
    ends = [s + size for s in starts]
    pad_before = [max(0, -s) for s in starts]
    pad_after = [max(0, ends[d] - vol.shape[d]) for d in range(3)]
    sub = vol[tuple(slice(max(0, starts[d]), min(vol.shape[d], ends[d])) for d in range(3))]
    if any(pad_before) or any(pad_after):
        sub = np.pad(sub, tuple(zip(pad_before, pad_after)), mode="constant")
    return sub.astype(np.float32)


class GateContext:
    """Per-scan quantities shared by all candidates: normalised MRI and head bounding box.

    norm="legacy"        z-score every voxel (as in the Sep-2026 external run); background
                         ends up at (clip(-mean/std) + 3) / 6, typically ~0.25.
    norm="train_matched" z-score tissue voxels only and leave background at 0.5, exactly as the
                         training crops were built (scripts/05_blob_gate/extract_candidates.py).
    """

    def __init__(self, mri_xyz: np.ndarray, norm: str = "legacy"):
        from .metrics import bbox_slices

        tissue = mri_xyz > 0
        sl, lo = bbox_slices(tissue, margin=0)
        if sl is not None:
            vals = mri_xyz[tissue]
            mean, std = np.mean(vals), np.std(vals) + 1e-5
            self.head_min = lo
            self.head_span = np.maximum(np.array([s.stop - 1 for s in sl]) - lo, 1)
        else:
            mean, std = 0.0, 1.0
            self.head_min = np.zeros(3, dtype=np.int64)
            self.head_span = np.maximum(np.array(mri_xyz.shape), 1)
        if norm == "train_matched" and sl is not None:
            z = np.zeros_like(mri_xyz, dtype=np.float32)
            z[tissue] = np.clip((mri_xyz[tissue] - mean) / std, -3.0, 3.0)
            self.mri_norm = (z + 3.0) / 6.0
        else:
            self.mri_norm = (np.clip((mri_xyz - mean) / std, -3.0, 3.0) + 3.0) / 6.0


@torch.no_grad()
def score_components(models, ctx: GateContext, p_map: np.ndarray, labeled: np.ndarray,
                     component_ids, counts: np.ndarray, voxel_vol_mm3: float, device,
                     gt: np.ndarray | None = None) -> list[dict]:
    """Score each component with the fold-averaged gate. Returns dicts sorted by probability.

    `gt` is only used to record overlap for reporting; it never affects the score.
    """
    if len(component_ids) == 0:
        return []
    objects = find_objects(labeled)  # one pass: bounding box of every component
    crops, feats, blobs = [], [], []
    for b_id in component_ids:
        sl = objects[b_id - 1]
        off = np.array([s.start for s in sl], dtype=np.float64)
        bm_local = labeled[sl] == b_id
        v_mm3 = counts[b_id] * voxel_vol_mm3
        center = tuple(np.asarray(center_of_mass(bm_local)) + off)
        comp_crop = (safe_crop(labeled, center) == b_id).astype(np.float32)
        crops.append(np.stack([safe_crop(ctx.mri_norm, center), safe_crop(p_map, center), comp_crop], axis=0))
        norm = [(center[d] - ctx.head_min[d]) / ctx.head_span[d] for d in range(3)]
        mean_p = float(np.mean(p_map[sl][bm_local]))
        feats.append([norm[0], norm[1], norm[2], np.log1p(v_mm3) / 10.0, mean_p])
        overlap = int(np.sum(bm_local & (gt[sl] > 0))) if gt is not None else -1
        blobs.append({"b_id": int(b_id), "vol_cc": v_mm3 / 1000.0, "voxel_count": int(counts[b_id]),
                      "cx": center[0], "cy": center[1], "cz": center[2], "mean_p": mean_p,
                      "overlap_vox": overlap, "is_true_tumor": int(overlap > 0)})
    x_img = torch.from_numpy(np.stack(crops, axis=0)).float().to(device)
    x_feat = torch.from_numpy(np.array(feats, dtype=np.float32)).to(device)
    probs = np.mean(np.stack([torch.sigmoid(m(x_img, x_feat)).cpu().numpy() for m in models], 0), 0)
    for b, p in zip(blobs, probs):
        b["model1_p"] = float(p)
    blobs.sort(key=lambda b: b["model1_p"], reverse=True)
    for rank, b in enumerate(blobs, 1):
        b["rank_m1"] = rank
    return blobs

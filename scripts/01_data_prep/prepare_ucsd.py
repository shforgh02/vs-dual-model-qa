"""UCSD-VS-Longitudinal -> nnU-Net format (internal auditory canal acquisitions only).

A session (VS_XXXX_YY) is used if it has a post-contrast T1 IAC scan, its segmentation
(seg_t1postIAC) and a T2 IAC scan. ceT1 is the anchor: N4-corrected and written unchanged with its
untouched label; T2 (and pre-contrast T1 if present) are N4-corrected and rigidly registered to
it (Euler 3D, Mattes MI, B-spline resampling). Output channels: _0000 ceT1, _0001 T1pre (blank if
missing), _0002 T2. 470 sessions from 180 patients met the criteria.

Usage: python prepare_ucsd.py --ucsd-root <UCSD-VS-Longitudinal> --out-dir <Dataset105>
"""
from __future__ import annotations

import argparse
import logging
import re
import shutil
from pathlib import Path

import SimpleITK as sitk

from common import n4_bias_correction, register_rigid_mi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ucsd-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    imgs, lbls = Path(args.out_dir) / "imagesTr", Path(args.out_dir) / "labelsTr"
    imgs.mkdir(parents=True, exist_ok=True)
    lbls.mkdir(parents=True, exist_ok=True)
    sessions = sorted({d for d in Path(args.ucsd_root).rglob("*") if d.is_dir() and re.match(r"^VS_\d{4}_\d{2}$", d.name)})
    done = 0
    for s in sessions:
        files = list(s.glob("*.nii.gz"))
        seg = [f for f in files if "seg_t1postIAC" in f.name]
        t1post = [f for f in files if "t1postIAC.nii" in f.name and "seg" not in f.name]
        t2 = [f for f in files if "t2IAC.nii" in f.name]
        t1pre = [f for f in files if "t1preIAC.nii" in f.name]
        if not (seg and t1post and t2):
            continue
        cid = s.name
        try:
            anchor = n4_bias_correction(sitk.ReadImage(str(t1post[0]), sitk.sitkFloat32))
            sitk.WriteImage(anchor, str(imgs / f"{cid}_0000.nii.gz"))
            shutil.copy(seg[0], lbls / f"{cid}.nii.gz")
            if t1pre:
                moved, _ = register_rigid_mi(anchor, n4_bias_correction(sitk.ReadImage(str(t1pre[0]), sitk.sitkFloat32)),
                                             pyramid=False)
            else:
                moved = sitk.Image(anchor.GetSize(), sitk.sitkFloat32)
                moved.CopyInformation(anchor)
            sitk.WriteImage(moved, str(imgs / f"{cid}_0001.nii.gz"))
            moved, _ = register_rigid_mi(anchor, n4_bias_correction(sitk.ReadImage(str(t2[0]), sitk.sitkFloat32)),
                                         pyramid=False)
            sitk.WriteImage(moved, str(imgs / f"{cid}_0002.nii.gz"))
            done += 1
        except Exception as exc:
            logging.error(f"{cid}: {exc}")
    logging.info(f"{done} UCSD sessions written to {args.out_dir}")


if __name__ == "__main__":
    main()

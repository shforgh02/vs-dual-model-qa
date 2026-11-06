"""Assemble the two single-channel nnU-Net datasets used for training.

Dataset301_ArmA_ceT1: imagesTr = TCIA + UCSD ceT1 (channel 0000); imagesTs = external ceT1.
Dataset302_ArmB_T2  : imagesTr = TCIA + UCSD hrT2 (source channel 0002, written as 0000);
                      imagesTs = external hrT2.
Labels are the same for both datasets. The external cohort is never placed in imagesTr.

The original assembly script (run before upload to the cloud instance as nnUNet_raw_VAST) was
not preserved; this script reproduces its documented result and checks it against an existing
dataset folder with --check (expects 712 training cases: 242 TCIA + 470 UCSD).

Usage: python build_nnunet_datasets.py --tcia <Dataset102> --ucsd <Dataset105> --out <nnUNet_raw> \
          [--external <Dataset101>] [--check <existing nnUNet_raw>]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

DATASETS = {"Dataset301_ArmA_ceT1": ("ceT1", "0000"), "Dataset302_ArmB_T2": ("T2", "0002")}


def build(sources: list[Path], external: Path | None, out: Path):
    for name, (channel, src_ch) in DATASETS.items():
        d = out / name
        for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        n = 0
        for s in sources:
            for lbl in sorted((s / "labelsTr").glob("*.nii.gz")):
                cid = lbl.name[:-7]
                img = s / "imagesTr" / f"{cid}_{src_ch}.nii.gz"
                if img.exists():
                    shutil.copy(lbl, d / "labelsTr" / lbl.name)
                    shutil.copy(img, d / "imagesTr" / f"{cid}_0000.nii.gz")
                    n += 1
        if external is not None:
            for lbl in sorted((external / "labelsTs").glob("*.nii.gz")):
                cid = lbl.name[:-7]
                img = external / "imagesTs" / f"{cid}_{src_ch}.nii.gz"
                if img.exists():
                    shutil.copy(lbl, d / "labelsTs" / lbl.name)
                    shutil.copy(img, d / "imagesTs" / f"{cid}_0000.nii.gz")
        json.dump({"channel_names": {"0": channel}, "labels": {"background": 0, "tumor": 1}, "numTraining": n,
                   "file_ending": ".nii.gz", "name": name,
                   "description": "Isolated Single-Channel: Train(TCIA+UCSD), Test(Local)"},
                  open(d / "dataset.json", "w"), indent=4)
        print(f"{name}: {n} training cases")


def check(out: Path, ref: Path):
    for name in DATASETS:
        a = {p.name for p in (out / name / "labelsTr").glob("*.nii.gz")}
        b = {p.name for p in (ref / name / "labelsTr").glob("*.nii.gz")}
        print(f"{name}: built {len(a)}, reference {len(b)}, identical case list: {a == b}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tcia", required=True)
    ap.add_argument("--ucsd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--external", default=None)
    ap.add_argument("--check", default=None)
    args = ap.parse_args(argv)
    build([Path(args.tcia), Path(args.ucsd)], Path(args.external) if args.external else None, Path(args.out))
    if args.check:
        check(Path(args.out), Path(args.check))


if __name__ == "__main__":
    main()

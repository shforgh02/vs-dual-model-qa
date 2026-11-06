"""Patient-clustered 5-fold split for the development data (identical for ceT1 and hrT2).

All longitudinal UCSD examinations of one patient (VS_XXXX_01, VS_XXXX_02, ...) fall in the same
fold; each TCIA VS-SEG case (VS_SEG_xxx) is its own patient. Base IDs are shuffled with
NumPy seed 42 and split with KFold(n_splits=5, shuffle=True, random_state=42).

NOTE: the shuffle depends on the order in which the label files are listed, which differs between
file systems, so re-running this script does not regenerate the original folds. The released
config/splits_final.json is the authoritative split (verified leak-free: no patient appears in
both the training and validation part of any fold).

Usage: python make_splits.py --labels-tr <Dataset301/labelsTr> --out splits_final.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold


def patient_id(case: str) -> str:
    if "VS_SEG" in case:
        return case
    parts = case.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 3 and parts[2].isdigit() else case


def make_splits(case_ids: list[str]) -> list[dict]:
    groups: dict[str, list[str]] = {}
    for c in case_ids:
        groups.setdefault(patient_id(c), []).append(c)
    bases = list(groups)
    np.random.seed(42)
    np.random.shuffle(bases)
    splits = []
    for tr, va in KFold(n_splits=5, shuffle=True, random_state=42).split(bases):
        splits.append({"train": [c for i in tr for c in groups[bases[i]]],
                       "val": [c for i in va for c in groups[bases[i]]]})
    return splits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-tr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", default=None, help="existing splits_final.json to compare with")
    args = ap.parse_args(argv)
    cases = [p.name.replace(".nii.gz", "") for p in Path(args.labels_tr).glob("*.nii.gz")]
    splits = make_splits(cases)
    json.dump(splits, open(args.out, "w"), indent=4)
    print(f"{len(cases)} cases, val sizes {[len(s['val']) for s in splits]}")
    if args.check:
        ref = json.load(open(args.check))
        same = all(set(a["val"]) == set(b["val"]) for a, b in zip(splits, ref))
        print("identical to reference:", same)


if __name__ == "__main__":
    main()

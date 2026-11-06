"""Acquisition parameters of the external cohort from DICOM headers (no pixel data, no names).

For each patient folder and series (T1+Gd, T2): manufacturer, model, field strength, pixel
spacing, slice thickness, matrix, number of slices, TR/TE, and contrast-agent field. Only
technical tags are read; patient-identifying tags are never accessed or written.

Usage: python imaging_parameters.py --dicom-root <private> --out <Imaging_Parameters_PerCase.csv>
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import pydicom

TAGS = ["Manufacturer", "ManufacturerModelName", "MagneticFieldStrength", "SliceThickness", "SpacingBetweenSlices",
        "RepetitionTime", "EchoTime", "FlipAngle", "MRAcquisitionType", "SeriesDescription", "Rows", "Columns"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dicom-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = []
    for pdir in sorted(Path(args.dicom_root).iterdir()):
        if not pdir.is_dir() or pdir.name == "nnUNet_raw":
            continue
        m = re.match(r"\s*(\d+)", pdir.name)
        if not m:
            continue
        cid = f"VS_{int(m.group(1)):03d}"
        for series in ("T1+Gd", "T2"):
            sdir = pdir / series
            if not sdir.exists():
                continue
            files = [f for f in sdir.iterdir() if f.is_file() and not any(k in f.name.upper() for k in ("RTDOSE", "RTPLAN", "RTSS", "RTSTRUCT"))]
            if not files:
                continue
            ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True,
                                 specific_tags=TAGS + ["PixelSpacing"])
            row = {"Case_ID": cid, "Series": series, "N_Slices": len(files)}
            for t in TAGS:
                v = getattr(ds, t, None)
                row[t] = str(v) if v is not None else None
            ps = getattr(ds, "PixelSpacing", None)
            row["PixelSpacing_mm"] = f"{float(ps[0]):.3f}x{float(ps[1]):.3f}" if ps else None
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby("Series")[["Manufacturer", "ManufacturerModelName", "MagneticFieldStrength"]].value_counts().to_string())
    print(df.groupby(["Series", "PixelSpacing_mm", "SliceThickness"]).size().to_string())


if __name__ == "__main__":
    main()

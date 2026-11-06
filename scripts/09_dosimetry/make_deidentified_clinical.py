"""Create a de-identified treatment-parameter table from the institutional clinical sheet.

Keeps only: case number, fractions, prescription dose, isodose line, TPS coverage /
selectivity / gradient index / target volume, laterality. Drops names, free-text notes
and follow-up columns. Run once, privately; the output stays outside the public repo.

Usage: python make_deidentified_clinical.py --clinical-csv <private.csv> --out <rx_dose.csv>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEEP = {"UID": "UID", "Fr": "Fractions", "Dose": "Rx_Dose_Gy", "IDL": "Isodose_Line_pct",
        "Coverage": "TPS_Coverage_pct", "Selectivity": "TPS_Selectivity_pct", "GI": "TPS_GI",
        "Volume": "TPS_Volume_cc", "Laterality": "Laterality"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clinical-csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        df = pd.read_csv(args.clinical_csv)
    except UnicodeDecodeError:
        df = pd.read_csv(args.clinical_csv, encoding="utf-8-sig")
    out = df[[c for c in KEEP if c in df.columns]].rename(columns=KEEP)
    out.insert(0, "Case_ID", out["UID"].map(lambda u: f"VS_{int(u):03d}"))
    if "Laterality" in out:
        out["Laterality"] = out["Laterality"].astype(str).str.strip().str.upper().str[0].replace({"N": None})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} rows, columns {list(out.columns)} -> {args.out}")


if __name__ == "__main__":
    main()

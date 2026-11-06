"""Age and sex of the external cohort from the planning-MRI DICOM headers. PRIVATE INPUT.

Reads PatientSex, PatientAge and, if PatientAge is missing, PatientBirthDate + StudyDate to compute
age at the planning scan. Birth dates and names are never written. Output: Case_ID, Age_years,
Sex (private, de-identified), plus an aggregate summary for Table 1.

Usage: python demographics_from_dicom.py --dicom-root <private> --out <private/demographics.csv> \
          --summary <02_Results/cohort/Demographics_Summary.csv>
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pydicom


def age_years(ds) -> float | None:
    a = getattr(ds, "PatientAge", None)
    if a and re.fullmatch(r"\d{3}[DWMY]", str(a)):
        n, u = int(str(a)[:3]), str(a)[3]
        return {"Y": n, "M": n / 12, "W": n / 52.18, "D": n / 365.25}[u]
    b, s = getattr(ds, "PatientBirthDate", None), getattr(ds, "StudyDate", None) or getattr(ds, "SeriesDate", None)
    try:
        return (datetime.strptime(str(s), "%Y%m%d") - datetime.strptime(str(b), "%Y%m%d")).days / 365.25
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dicom-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--cases", nargs="*", default=None, help="restrict to these Case_IDs (e.g. the 105 imaged)")
    args = ap.parse_args(argv)
    rows = []
    for pdir in sorted(Path(args.dicom_root).iterdir()):
        m = re.match(r"\s*(\d+)", pdir.name) if pdir.is_dir() else None
        if not m:
            continue
        cid = f"VS_{int(m.group(1)):03d}"
        sdir = pdir / "T1+Gd"
        files = [f for f in sdir.iterdir() if f.is_file() and "RT" not in f.name.upper()] if sdir.exists() else []
        if not files:
            continue
        ds = pydicom.dcmread(str(files[0]), stop_before_pixels=True, force=True,
                             specific_tags=["PatientSex", "PatientAge", "PatientBirthDate", "StudyDate", "SeriesDate"])
        sex = str(getattr(ds, "PatientSex", "") or "").strip().upper()[:1] or None
        a = age_years(ds)
        rows.append({"Case_ID": cid, "Age_years": round(a, 1) if a is not None else None, "Sex": sex})
    df = pd.DataFrame(rows)
    if args.cases:
        df = df[df["Case_ID"].isin(set(args.cases))]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    a = df["Age_years"].dropna()
    summ = pd.DataFrame([{"N": len(df), "Age_n": len(a), "Age_mean": a.mean(), "Age_sd": a.std(), "Age_median": a.median(),
                          "Age_q1": a.quantile(.25), "Age_q3": a.quantile(.75), "Age_min": a.min(), "Age_max": a.max(),
                          "Female_n": int((df["Sex"] == "F").sum()), "Male_n": int((df["Sex"] == "M").sum()),
                          "Sex_missing_n": int(df["Sex"].isna().sum() + (~df["Sex"].isin(["F", "M"]) & df["Sex"].notna()).sum())}])
    summ.to_csv(args.summary, index=False)
    print(summ.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

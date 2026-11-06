"""Table 1 — characteristics of the external cohort (aggregates only; inputs are de-identified).

Inputs : --demographics (Case_ID, Age_years, Sex), --treatment (rx_dose.csv: Fractions, Rx_Dose_Gy,
         Isodose_Line_pct, Laterality, TPS_*), --grading-xlsx (Koos grade), --imaging
         (Imaging_Parameters_PerCase.csv), --ref-calibration (Reference_Calibration_Summary or
         GT_Correction_Audit_Summary: Old_Vol_cc / New_Vol_cc), --cases (the analysed case list)
Output : --out Table1_Cohort.csv (Characteristic, Value)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases  # noqa: E402


def med_iqr(s, nd=1, rng=True):
    s = pd.Series(s, dtype=float).dropna()
    txt = f"{s.median():.{nd}f} ({s.quantile(.25):.{nd}f}–{s.quantile(.75):.{nd}f})"
    return txt + (f"; range {s.min():.{nd}f}–{s.max():.{nd}f}" if rng else "")


def n_pct(k, n):
    return f"{k} ({100 * k / n:.1f} %)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--demographics", "--treatment", "--grading-xlsx", "--imaging", "--ref-calibration", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--hrt2-cases", type=int, default=104)
    args = ap.parse_args(argv)
    demo = pd.read_csv(args.demographics)
    tx = pd.read_csv(args.treatment)
    koos = pd.read_excel(args.grading_xlsx, sheet_name=0, header=1).iloc[:, [0, 5]]
    koos.columns = ["Case_ID", "Koos"]
    img = pd.read_csv(args.imaging)
    ref = pd.read_csv(args.ref_calibration)
    ids = list(ref["Case_ID"])
    n = len(ids)
    demo, tx, koos = (d[d["Case_ID"].isin(ids)] for d in (demo, tx, koos))
    t1 = img[(img["Series"] == "T1+Gd") & img["Case_ID"].isin(ids)]
    rows = [("Patients, n", n), ("hrT2 available, n", args.hrt2_cases),
            ("Age, years, median (IQR)", med_iqr(demo["Age_years"], 0)),
            ("Sex, female", n_pct(int((demo["Sex"] == "F").sum()), n)),
            ("Bilateral vestibular schwannoma", n_pct(sum(cases.is_bilateral(c) for c in ids), n))]
    lat = tx["Laterality"].value_counts()
    rows += [("Treated side: left / right / not recorded",
              f"{lat.get('L', 0)} / {lat.get('R', 0)} / {n - int(lat.get('L', 0)) - int(lat.get('R', 0))}")]
    for k in (1, 2, 3, 4):
        rows.append((f"Koos grade {k}", n_pct(int((koos["Koos"] == k).sum()), n)))
    rows += [("Reference volume (calibrated), cm³, median (IQR)", med_iqr(ref["New_Vol_cc"], 2)),
             ("Reference volume (RTSTRUCT rasterised), cm³, median (IQR)", med_iqr(ref["Old_Vol_cc"], 2))]
    fx = tx["Fractions"]
    single = tx[fx == 1]
    hypo = tx[fx > 1]
    rows += [("Treatment records available", n_pct(len(tx), n)),
             ("Single-fraction radiosurgery", n_pct(len(single), len(tx))),
             ("  Marginal dose, Gy, median (range)", f"{single['Rx_Dose_Gy'].median():.1f} ({single['Rx_Dose_Gy'].min():.1f}–{single['Rx_Dose_Gy'].max():.1f})"),
             ("Hypofractionated (3–8 fractions)", n_pct(len(hypo), len(tx))),
             ("  Total dose, Gy, median (range)", f"{hypo['Rx_Dose_Gy'].median():.1f} ({hypo['Rx_Dose_Gy'].min():.1f}–{hypo['Rx_Dose_Gy'].max():.1f})"),
             ("  Fractions: " + ", ".join(f"{int(k)}" for k in sorted(hypo['Fractions'].unique())),
              ", ".join(str(int((hypo['Fractions'] == k).sum())) for k in sorted(hypo['Fractions'].unique()))),
             ("Prescription isodose line, %, median (IQR)", med_iqr(tx["Isodose_Line_pct"], 0)),
             ("TPS coverage, %, median (IQR)", med_iqr(tx["TPS_Coverage_pct"], 0)),
             ("TPS selectivity, %, median (IQR)", med_iqr(tx["TPS_Selectivity_pct"], 0)),
             ("TPS gradient index, median (IQR)", med_iqr(tx["TPS_GI"], 2))]
    for (man, model), k in t1.groupby(["Manufacturer", "ManufacturerModelName"]).size().items():
        rows.append((f"ceT1 scanner: {man.title()} {model} (1.5 T)", n_pct(int(k), n)))
    for sp, k in t1.groupby("PixelSpacing_mm").size().sort_values(ascending=False).items():
        rows.append((f"ceT1 in-plane voxel {sp} mm", n_pct(int(k), n)))
    out = pd.DataFrame(rows, columns=["Characteristic", "Value"])
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

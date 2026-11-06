"""Summary statistics for every result reported in the paper.
Primary pipeline = gate + per-case rules ("Final"); 3D recovery ("Final_Rec", dosimetry "<model>_Rec")
is reported as a secondary analysis (decision 2026-11-03).

Summary statistics for every result reported in the paper -> 02_Results/summary + Key_Numbers.xlsx.

Reads the per-case outputs written by stages 06-10 (layout of 02_Results) and produces tidy tables:
  geometric_external_summary   per arm x subset x model x strategy: mean, SD, median, IQR, 95 % CI
  geometric_external_tests     paired Wilcoxon (Holm-adjusted within arm) for the key comparisons
  internal_cv_summary / tests  same for the development folds (incl. recovery effect)
  dosimetry_summary            per arm x model, anti-aliased (G75) endpoints
  dosimetry_agreement          paired vs reference: Wilcoxon, Bland-Altman, TOST equivalence
Usage: python summarize_results.py --results <02_Results>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, stats  # noqa: E402

GEO_METRICS = [("DSC", 100.0), ("HD95_mm", 1.0), ("ASSD_mm", 1.0), ("NSD_1mm_pct", 1.0), ("RVE_pct", 1.0)]
EXT_STRATS = ["Raw", "LCC", "M1_Tau020", "M1_Top1", "Final", "Final_Rec", "Final_RecNoAnchor"]
ARM_MODELS = {cases.ARM_A: ["Our_Model", "Kujawa"], cases.ARM_B: ["Our_Model", "Kujawa", "Ensemble_Max"]}
DOSE_METRICS = ["Vol_cc", "Coverage", "Selectivity", "PCI", "RTOG_CI", "GI", "Dmin", "Dmean", "D99", "D95", "D90", "D50"]
EQUIV_MARGINS = {"Coverage": 5.0, "D95": 1.0, "PCI": 0.10}   # clinical equivalence margins
N_BOOT = 2000


def _desc(x, scale, prefix=""):
    d = stats.describe(x, scale)
    lo, hi = stats.bootstrap_ci(pd.Series(x, dtype=float) * scale, n_boot=N_BOOT)
    return {f"{prefix}{k}": v for k, v in d.items()} | {f"{prefix}ci_low": lo, f"{prefix}ci_high": hi}


def geometric_external(res: Path):
    geo = pd.read_csv(res / "external_geometric" / "All_Strategies_Full_Metrics.csv")
    bench = pd.read_csv(res / "external_geometric" / "Master_All_Cases_Benchmark.csv")[["Arm", "Case_ID", "Is_Bilateral_7"]]
    geo = geo.merge(bench, on=["Arm", "Case_ID"])
    rows, tests = [], []
    for arm, models in ARM_MODELS.items():
        a = geo[geo["Arm"] == arm]
        for subset, s in (("All", a), ("Unilateral", a[a["Is_Bilateral_7"] == 0]), ("Bilateral", a[a["Is_Bilateral_7"] == 1])):
            for m in models:
                for st in EXT_STRATS:
                    if f"{m}_{st}_DSC" not in s:
                        continue
                    for met, sc in GEO_METRICS:
                        rows.append({"Arm": arm, "Subset": subset, "Model": m, "Strategy": st, "Metric": met,
                                     **_desc(s[f"{m}_{st}_{met}"], sc)})
        fam = []
        pairs = [(m, "Final_Rec", m, "Final", "recovery effect") for m in models]
        pairs += [(m, "M1_Top1", m, "Raw", "gate Top-1 vs raw") for m in models]
        pairs += [(m, "M1_Top1", m, "LCC", "gate Top-1 vs LCC") for m in models]
        pairs += [("Our_Model", "Final", "Kujawa", "Final", "ours vs Kujawa (final)")]
        pairs += [(m, "Final", m, "M1_Top1", "rules vs plain Top-1") for m in models]
        if arm == cases.ARM_B:
            pairs += [("Ensemble_Max", "Final", "Our_Model", "Final", "Ensemble vs ours (final)"),
                      ("Ensemble_Max", "Final", "Kujawa", "Final", "Ensemble vs Kujawa (final)")]
        for m1, s1, m2, s2, label in pairs:
            for met, sc in GEO_METRICS[:3]:
                c1, c2 = f"{m1}_{s1}_{met}", f"{m2}_{s2}_{met}"
                if c1 in a and c2 in a:
                    r = stats.paired_wilcoxon(a[c1] * sc, a[c2] * sc)
                    fam.append({"Arm": arm, "Comparison": label, "A": f"{m1} {s1}", "B": f"{m2} {s2}",
                                "Metric": met, **r})
        if fam:
            f = pd.DataFrame(fam)
            f["p_holm"] = stats.holm(f["p"].fillna(1.0))
            tests.append(f)
    return pd.DataFrame(rows), pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()


def internal_cv(res: Path):
    df = pd.read_csv(res / "internal_cv" / "Internal_CV_PerCase.csv")
    t = df[df["Has_Tumor"] == 1]
    strats = ["Raw", "LCC", "M1_Tau020", "M1_Top1", "M1_Top1_Rec"]
    rows = []
    for subset, s in (("All", t), *((ds, t[t["Dataset"] == ds]) for ds in sorted(t["Dataset"].unique()))):
        for st in strats:
            for met, sc in GEO_METRICS:
                rows.append({"Subset": subset, "Strategy": st, "Metric": met, **_desc(s[f"{st}_{met}"], sc)})
    nt = df[df["Has_Tumor"] == 0]
    for st in strats:
        rows.append({"Subset": "Tumour-free scans", "Strategy": st, "Metric": "Any_FP_pct",
                     "n": len(nt), "mean": 100 * nt[f"{st}_Any_FP"].mean() if len(nt) else np.nan})
    tests = []
    for a, b, label in (("M1_Top1_Rec", "M1_Top1", "recovery effect"), ("M1_Top1", "Raw", "Top-1 vs raw"),
                        ("M1_Top1", "LCC", "Top-1 vs LCC"), ("M1_Tau020", "Raw", "tau 0.20 vs raw")):
        for met, sc in GEO_METRICS[:3]:
            tests.append({"Comparison": label, "Metric": met, **stats.paired_wilcoxon(t[f"{a}_{met}"] * sc, t[f"{b}_{met}"] * sc)})
    tests = pd.DataFrame(tests)
    tests["p_holm"] = stats.holm(tests["p"].fillna(1.0))
    return pd.DataFrame(rows), tests


def dosimetry(res: Path):
    df = pd.read_csv(res / "dosimetry" / "Dosimetry_PerCase_Included.csv")
    rows, agree = [], []
    for arm, models in ARM_MODELS.items():
        a = df[df["Arm"] == arm]
        names = ["GT"] + models + [f"{m}_Rec" for m in models]
        for m in names:
            for k in DOSE_METRICS:
                c = f"{m}_G75_{k}"
                if c in a:
                    rows.append({"Arm": arm, "Model": m, "Metric": k, **_desc(a[c], 1.0)})
        fam = []
        for m in models + [f"{m}_Rec" for m in models]:
            for k in ("Vol_cc", "Coverage", "Selectivity", "PCI", "D95", "Dmean", "Dmin"):
                cm, cg = f"{m}_G75_{k}", f"GT_G75_{k}"
                if cm not in a:
                    continue
                row = {"Arm": arm, "Model": m, "Metric": k, **stats.paired_wilcoxon(a[cm], a[cg])}
                row.update({f"BA_{x}": v for x, v in stats.bland_altman(a[cm], a[cg]).items() if x != "n"})
                if k in EQUIV_MARGINS:
                    row.update({f"TOST_{x}": v for x, v in stats.tost_paired(a[cm], a[cg], EQUIV_MARGINS[k]).items()
                                if x != "n"})
                if k == "Coverage":
                    row["Pct_cov_ge95"] = 100 * (a[cm] >= 95).mean()
                    row["Pct_within_5pp_of_GT"] = 100 * ((a[cm] - a[cg]).abs() <= 5).mean()
                fam.append(row)
        if fam:
            f = pd.DataFrame(fam)
            f["p_holm"] = stats.holm(f["p"].fillna(1.0))
            agree.append(f)
    return pd.DataFrame(rows), pd.concat(agree, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    args = ap.parse_args(argv)
    res = Path(args.results)
    out = res / "summary"
    out.mkdir(parents=True, exist_ok=True)
    sheets = {}
    for name, fn in (("geometric_external", geometric_external), ("internal_cv", internal_cv), ("dosimetry", dosimetry)):
        try:
            summary, tests = fn(res)
        except FileNotFoundError as exc:
            print(f"skip {name}: {exc}")
            continue
        summary.to_csv(out / f"{name}_summary.csv", index=False)
        tests.to_csv(out / f"{name}_tests.csv", index=False)
        sheets[f"{name}_summary"[:31]], sheets[f"{name}_tests"[:31]] = summary, tests
        print(f"{name}: {len(summary)} summary rows, {len(tests)} tests")
    for sub, fname in (("triage", "Dual_Model_Gate_Tier_Detailed_Statistics.csv"),
                       ("triage/metalearner", "MetaLearner_CV_Model_Selection.csv"),
                       ("triage/metalearner", "MetaLearner_Tier_Statistics.csv"),
                       ("triage/metalearner", "MetaLearner_Feature_Importance.csv"),
                       ("expert_review", "Expert_Grade_Distribution.csv"),
                       ("expert_review", "Expert_Paired_Tests.csv"),
                       ("expert_review", "Expert_by_Triage_Tier.csv"),
                       ("expert_review", "Expert_by_Koos.csv"),
                       ("dosimetry", "Dosimetry_By_Gate_Tier.csv")):
        p = res / sub / fname
        if p.exists():
            sheets[fname.replace(".csv", "")[:31]] = pd.read_csv(p)
    with pd.ExcelWriter(res / "Key_Numbers.xlsx") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
    print(f"Key_Numbers.xlsx: {len(sheets)} sheets")


if __name__ == "__main__":
    main()

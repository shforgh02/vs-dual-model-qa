"""Main manuscript tables (CSV) assembled from the final result files — one source for every number.

Table 2  Geometric accuracy, external cohort: raw prediction vs final pipeline, both sequences
Table 3  QA triage against the expert: tiers, acceptability, rejects, threshold-free discrimination
Table 4  Dosimetry: fixed clinical plan vs plan conformed to the AI contour (surrogate), and margins
Output : 03_Manuscript/Tables/Table{2,3,4}_*.csv

Usage: python make_manuscript_tables.py --results <02_Results> --out-dir <03_Manuscript/Tables>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import stats  # noqa: E402

LAB = {("Arm A (ceT1 MRI)", "Kujawa"): "ceT1 · Kujawa et al.", ("Arm A (ceT1 MRI)", "Our_Model"): "ceT1 · Our model",
       ("Arm B (T2 MRI)", "Our_Model"): "hrT2 · Our model", ("Arm B (T2 MRI)", "Kujawa"): "hrT2 · Kujawa et al.",
       ("Arm B (T2 MRI)", "Ensemble_Max"): "hrT2 · Ensemble Max"}
ORDER4 = ["ceT1 · Kujawa et al.", "ceT1 · Our model", "hrT2 · Our model", "hrT2 · Ensemble Max"]


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def table2(R: Path) -> pd.DataFrame:
    s = pd.read_csv(R / "summary/geometric_external_summary.csv")
    t = pd.read_csv(R / "summary/geometric_external_tests.csv")
    s = s[s.Subset == "All"]
    rows = []
    for (arm, model), lab in LAB.items():
        for strat, sname in (("Raw", "Raw (P ≥ 0.5)"), ("Final", "Final (blob gate Top-1, treated side)")):
            g = s[(s.Arm == arm) & (s.Model == model) & (s.Strategy == strat)].set_index("Metric")
            if g.empty or (model == "Ensemble_Max" and strat == "Raw" and "DSC" not in g.index):
                continue
            d, h, n_, r = g.loc["DSC"], g.loc["HD95_mm"], g.loc["NSD_1mm_pct"], g.loc["RVE_pct"]
            rows.append({"Sequence · model": lab, "Stage": sname, "n": int(d.n),
                         "DSC % mean ± SD": f"{d['mean']:.1f} ± {d['sd']:.1f}",
                         "DSC % mean (95 % CI)": f"{d['mean']:.1f} ({d.ci_low:.1f}–{d.ci_high:.1f})",
                         "DSC % median [IQR]": f"{d['median']:.1f} [{d.q1:.1f}–{d.q3:.1f}]",
                         "HD95 mm median [IQR]": f"{h['median']:.2f} [{h.q1:.2f}–{h.q3:.2f}]",
                         "HD95 mm mean": f"{h['mean']:.2f}",
                         "NSD@1 mm % median": f"{n_['median']:.1f}", "RVE % median": f"{r['median']:.1f}"})
    out = pd.DataFrame(rows)
    tests = []
    for arm, comp, a, b in [("Arm A (ceT1 MRI)", "gate Top-1 vs raw", "Our_Model M1_Top1", "Our_Model Raw"),
                            ("Arm A (ceT1 MRI)", "gate Top-1 vs raw", "Kujawa M1_Top1", "Kujawa Raw"),
                            ("Arm A (ceT1 MRI)", "ours vs Kujawa (final)", "Our_Model Final", "Kujawa Final"),
                            ("Arm B (T2 MRI)", "gate Top-1 vs raw", "Our_Model M1_Top1", "Our_Model Raw"),
                            ("Arm B (T2 MRI)", "ours vs Kujawa (final)", "Our_Model Final", "Kujawa Final"),
                            ("Arm B (T2 MRI)", "Ensemble vs ours (final)", "Ensemble_Max Final", "Our_Model Final"),
                            ("Arm B (T2 MRI)", "Ensemble vs Kujawa (final)", "Ensemble_Max Final", "Kujawa Final")]:
        for metric in ("DSC", "HD95_mm"):
            r = t[(t.Arm == arm) & (t.Comparison == comp) & (t.A == a) & (t.B == b) & (t.Metric == metric)]
            if len(r):
                r = r.iloc[0]
                tests.append({"Sequence": arm, "Comparison": f"{a} vs {b}", "Metric": metric,
                              "Mean difference": f"{r.mean_diff:+.2f}", "Median difference": f"{r.median_diff:+.2f}",
                              "p (Wilcoxon, Holm)": fmt_p(r.p_holm)})
    return out, pd.DataFrame(tests)


def table3(R: Path) -> pd.DataFrame:
    tier = pd.read_csv(R / "expert_review/Expert_by_Triage_Tier.csv")
    tier = tier[tier.Triage.str.contains("Dual")]
    diag = pd.read_csv(R / "extra/Triage_Diagnostic_Accuracy.csv")
    rc = pd.read_csv(R / "extra/QA_RiskCoverage_Summary.csv")
    rows = []
    for lab in ORDER4:
        t = tier[tier.Label == lab].set_index("Tier")
        g = diag[(diag.Label == lab) & (diag.Test == "Green tier")].iloc[0]
        red = diag[(diag.Label == lab) & (diag.Test == "Red tier") & diag.Target.str.startswith("reject")].iloc[0]
        r = {"Output contours": lab}
        for k, nm in (("Tier 1: Green", "Green"), ("Tier 2: Yellow", "Yellow"), ("Tier 3: Red", "Red")):
            r[f"{nm} n (acceptable %)"] = f"{int(t.loc[k, 'N'])} ({t.loc[k, 'Acceptable_pct']:.0f} %)"
        r["Rejects in Green (95 % upper bound)"] = f"{int(g.Green_reject_n)} (≤ {g.Green_reject_pct_upper95:.1f} %)"
        r["Red tier → reject: sensitivity / specificity"] = f"{red.Sensitivity:.0f} / {red.Specificity:.0f} %"
        for sc, nm in (("Concordance", "concordance"), ("Single-model conf.", "single-model confidence"),
                       ("Meta-learner", "meta-learner")):
            x = rc[(rc.Setting == lab) & (rc.Score == sc)].iloc[0]
            r[f"AUROC needs editing / reject — {nm}"] = f"{x.AUROC_unacceptable:.2f} / {x.AUROC_reject:.2f}"
            r[f"Max accepted with 0 rejects — {nm}"] = f"{x.MaxAccepted_zero_rejects_pct:.0f} %"
        rows.append(r)
    return pd.DataFrame(rows)


def table4(R: Path) -> pd.DataFrame:
    tier = pd.read_csv(R / "dosimetry/Tier_Dosimetric_Equivalence.csv") if (R / "dosimetry/Tier_Dosimetric_Equivalence.csv").exists() \
        else pd.read_csv(R / "extra/Tier_Dosimetric_Equivalence.csv")
    fx = pd.read_csv(R / "dosimetry/Dosimetry_PerCase_Included.csv")
    tiers = pd.read_csv(R / "triage/Dual_Model_Gate_Tiers_PerCase.csv")[["Arm", "Case_ID", "Gate_Tier"]]
    fx = fx.merge(tiers, on=["Arm", "Case_ID"])
    marg = pd.read_csv(R / "dosimetry/Surrogate_Replan_Margins.csv")
    rows = []
    for (arm, model), lab in LAB.items():
        if lab not in ORDER4:
            continue
        for tname in ("Tier 1: Green", "Tier 2: Yellow", "Tier 3: Red", "ALL"):
            s = fx[(fx.Arm == arm)] if tname == "ALL" else fx[(fx.Arm == arm) & (fx.Gate_Tier == tname)]
            e = tier[(tier.Arm == arm) & (tier.Model == model) & (tier.Tier == tname) & (tier.Metric == "Coverage")]
            m0 = marg[(marg.Arm == arm) & (marg.Model == model) & (marg.Tier == tname)].set_index("Margin_mm")
            if m0.empty:
                continue
            r = {"Output contours": lab, "Tier": tname.replace("Tier 1: ", "").replace("Tier 2: ", "").replace("Tier 3: ", "")
                 .replace("ALL", "All"), "n": len(s),
                 "Fixed plan: coverage of AI contour, median %": f"{s[f'{model}_G75_Coverage'].median():.1f}",
                 "Fixed plan: reference coverage, median %": f"{s['GT_G75_Coverage'].median():.1f}",
                 "Fixed plan: equivalent (± 5 pts)": "yes" if stats.tost_paired(s[f"{model}_G75_Coverage"],
                                                                                 s["GT_G75_Coverage"], 5.0)["equivalent"] else "no",
                 "Plan on AI contour: true coverage, median % (≥ 95 %)":
                     f"{m0.loc[0.0, 'TrueCov_median']:.1f} ({m0.loc[0.0, 'Pct_TrueCov_ge95']:.0f} %)",
                 "Plan on AI contour: coverage loss, mean (90 % CI)":
                     f"{m0.loc[0.0, 'dTrueCov_mean']:+.1f} ({m0.loc[0.0, 'dTrueCov_CI90_low']:+.1f} to {m0.loc[0.0, 'dTrueCov_CI90_high']:+.1f})",
                 "Brainstem Dmax change, mean Gy": f"{m0.loc[0.0, 'dBrainstem_Dmax_mean_Gy']:+.1f}"}
            for mg in (0.5, 1.0):
                r[f"+{mg:g} mm margin: true coverage median % (≥ 95 %)"] = \
                    f"{m0.loc[mg, 'TrueCov_median']:.1f} ({m0.loc[mg, 'Pct_TrueCov_ge95']:.0f} %)"
                r[f"+{mg:g} mm margin: equivalent (± 5 pts) / brainstem Δ Gy / PCI"] = \
                    f"{'yes' if m0.loc[mg, 'TrueCov_equivalent_5pts'] else 'no'} / {m0.loc[mg, 'dBrainstem_Dmax_mean_Gy']:+.1f} / {m0.loc[mg, 'TruePCI_median']:.2f}"
            rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    R, out = Path(args.results), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t2, t2tests = table2(R)
    t2.to_csv(out / "Table2_Geometry.csv", index=False)
    t2tests.to_csv(out / "Table2b_Geometry_Tests.csv", index=False)
    table3(R).to_csv(out / "Table3_QA_Triage.csv", index=False)
    table4(R).to_csv(out / "Table4_Dosimetry.csv", index=False)
    pd.read_csv(R / "cohort/Table1_Cohort.csv").to_csv(out / "Table1_Cohort.csv", index=False)
    print("tables ->", out)


if __name__ == "__main__":
    main()

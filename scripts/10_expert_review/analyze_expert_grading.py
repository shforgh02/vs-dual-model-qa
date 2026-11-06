"""Expert clinical grading of automated contours (single radiation oncologist, unblinded).

Scale: 1 accept as is | 2 minor edits (< 2 min) | 3 major edits (> 2 min) | 4 reject.
Graded: ceT1 (Arm A) Kujawa et al. and our model; hrT2 (Arm B) our model and Ensemble Max.

Analyses
  1. Grade distribution, median [IQR], % clinically acceptable (grade <= 2), % reject
  2. Paired Wilcoxon signed-rank: ceT1 ours vs Kujawa; hrT2 ours vs Ensemble; ours ceT1 vs hrT2
  3. Spearman correlation of grade with DSC, HD95, ASSD, NSD, RVE
  4. Do QA triage tiers predict the grade? (dual-model gate and meta-learner): grade by tier,
     % acceptable per tier, Spearman, Kruskal-Wallis, AUC of the continuous scores
  5. Grades and DSC by Koos grade

Inputs : --grading-xlsx, --qa-csv (final Master_Full_Geometric_QA_Report.csv),
         --gate-csv (Dual_Model_Gate_Tiers_PerCase.csv), --meta-dir (meta-learner outputs, optional)
Output : CSV tables in --out-dir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, stats, triage  # noqa: E402

GRADED = [  # (column in sheet, arm, model in result tables, label)
    ("T1_Kujawa", cases.ARM_A, "Kujawa", "ceT1 · Kujawa et al."),
    ("T1_Our", cases.ARM_A, "Our_Model", "ceT1 · Our model"),
    ("T2_Our", cases.ARM_B, "Our_Model", "hrT2 · Our model"),
    ("T2_Ensemble", cases.ARM_B, "Ensemble_Max", "hrT2 · Ensemble Max"),
]
METRICS = ["DSC", "HD95_mm", "ASSD_mm", "NSD_1mm_pct", "RVE_pct"]
TIER_RANK = {triage.GREEN: 1, triage.YELLOW: 2, triage.RED: 3}


def load_grades(path) -> pd.DataFrame:
    g = pd.read_excel(path, sheet_name=0, header=1).iloc[:, :6]
    g.columns = ["Case_ID", "T1_Kujawa", "T1_Our", "T2_Ensemble", "T2_Our", "Koos"]
    return g


def tidy(g, qa, gate, meta) -> pd.DataFrame:
    rows = []
    for col, arm, model, label in GRADED:
        q = qa[qa["Arm"] == arm].set_index("Case_ID")
        t = gate[gate["Arm"] == arm].set_index("Case_ID") if gate is not None else None
        for _, r in g.iterrows():
            if pd.isna(r[col]) or r["Case_ID"] not in q.index:
                continue
            row = {"Case_ID": r["Case_ID"], "Arm": arm, "Model": model, "Label": label, "Grade": int(r[col]),
                   "Koos": int(r["Koos"]), "Is_Bilateral": int(cases.is_bilateral(r["Case_ID"]))}
            for m in METRICS:
                row[m] = q.loc[r["Case_ID"], f"{model}_{m}"]
            if t is not None:
                row["Gate_Tier"] = t.loc[r["Case_ID"], "Gate_Tier"]
                row["DSC_inter"] = t.loc[r["Case_ID"], "DualModel_DSC_inter"]
            if meta is not None:
                mm = meta[(meta["Arm"] == arm) & (meta["Model"] == model) & (meta["case_id"] == r["Case_ID"])]
                if len(mm):
                    row["Meta_Tier"], row["Meta_Prob"] = mm["Triage_Tier"].iloc[0], mm["Pred_Prob"].iloc[0]
            rows.append(row)
    df = pd.DataFrame(rows)
    df["Acceptable"] = (df["Grade"] <= 2).astype(int)
    return df


def auc(y, s):
    from sklearn.metrics import roc_auc_score

    ok = pd.notna(s)
    y, s = np.asarray(y)[ok], np.asarray(s)[ok]
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grading-xlsx", required=True)
    ap.add_argument("--qa-csv", required=True)
    ap.add_argument("--gate-csv", default=None)
    ap.add_argument("--meta-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grade-override", nargs="*", default=[],
                    help="CASE:COLUMN:GRADE:reason, e.g. VS_002:T1_Our:3:graded mask had both fragments")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    g = load_grades(args.grading_xlsx)
    # Grades given for a mask that differs from the reported final mask are replaced (documented)
    ov_rows = []
    for spec in args.grade_override:
        cid, col, grade, why = spec.split(":", 3)
        old = g.loc[g["Case_ID"] == cid, col].iloc[0]
        g.loc[g["Case_ID"] == cid, col] = int(grade)
        ov_rows.append({"Case_ID": cid, "Column": col, "Graded": old, "Used": int(grade), "Reason": why})
    pd.DataFrame(ov_rows, columns=["Case_ID", "Column", "Graded", "Used", "Reason"]).to_csv(
        out / "Grade_Overrides.csv", index=False)
    qa = pd.read_csv(args.qa_csv)
    gate = pd.read_csv(args.gate_csv) if args.gate_csv else None
    meta = None
    if args.meta_dir:
        parts = [pd.read_csv(p) for p in Path(args.meta_dir).glob("external_*_triage_results.csv")]
        meta = pd.concat(parts, ignore_index=True) if parts else None
    df = tidy(g, qa, gate, meta)
    df.to_csv(out / "Expert_Grading_Long.csv", index=False)

    # 1. distributions --------------------------------------------------------------------
    dist = []
    for label, s in df.groupby("Label", sort=False):
        d = stats.describe(s["Grade"])
        row = {"Label": label, "N": len(s), "Median": d["median"], "Q1": d["q1"], "Q3": d["q3"],
               "Mean": d["mean"], "SD": d["sd"]}
        for k in (1, 2, 3, 4):
            row[f"Grade{k}_n"] = int((s["Grade"] == k).sum())
            row[f"Grade{k}_pct"] = 100.0 * (s["Grade"] == k).mean()
        row["Acceptable_pct"] = 100.0 * s["Acceptable"].mean()
        lo, hi = stats.bootstrap_ci(s["Acceptable"] * 100.0)
        row["Acceptable_CI95"] = f"{lo:.1f}–{hi:.1f}"
        dist.append(row)
    pd.DataFrame(dist).to_csv(out / "Expert_Grade_Distribution.csv", index=False)

    # 2. paired comparisons ---------------------------------------------------------------
    wide = g.set_index("Case_ID")
    pairs = [("T1_Our", "T1_Kujawa", "ceT1: ours vs Kujawa"), ("T2_Our", "T2_Ensemble", "hrT2: ours vs Ensemble Max"),
             ("T1_Our", "T2_Our", "Ours: ceT1 vs hrT2")]
    tests = []
    for a, b, name in pairs:
        r = stats.paired_wilcoxon(wide[a], wide[b])
        both = wide[[a, b]].dropna()
        tests.append({"Comparison": name, **r, "Better_A": int((both[a] < both[b]).sum()),
                      "Tie": int((both[a] == both[b]).sum()), "Better_B": int((both[a] > both[b]).sum())})
    t = pd.DataFrame(tests)
    t["p_holm"] = stats.holm(t["p"].fillna(1.0))
    t.to_csv(out / "Expert_Paired_Tests.csv", index=False)

    # 3. grade vs geometry ----------------------------------------------------------------
    corr = []
    for label, s in df.groupby("Label", sort=False):
        for m in METRICS:
            rho, p = spearmanr(s["Grade"], s[m], nan_policy="omit")
            corr.append({"Label": label, "Metric": m, "Spearman_rho": rho, "p": p, "N": int(s[m].notna().sum())})
        for g_ in (1, 2, 3, 4):
            sub = s[s["Grade"] == g_]
            corr.append({"Label": label, "Metric": f"DSC|grade={g_}", "Spearman_rho": np.nan, "p": np.nan,
                         "N": len(sub), "DSC_median": sub["DSC"].median() * 100 if len(sub) else np.nan,
                         "HD95_median": sub["HD95_mm"].median() if len(sub) else np.nan})
    pd.DataFrame(corr).to_csv(out / "Expert_vs_Metrics.csv", index=False)

    # 4. triage tiers vs grade ------------------------------------------------------------
    tier_rows = []
    for tier_col, score_col, name in (("Gate_Tier", "DSC_inter", "Dual-model gate"),
                                      ("Meta_Tier", "Meta_Prob", "Meta-learner")):
        if tier_col not in df:
            continue
        for label, s in df.groupby("Label", sort=False):
            s = s.dropna(subset=[tier_col])
            for tier in triage.TIERS:
                sub = s[s[tier_col] == tier]
                tier_rows.append({"Triage": name, "Label": label, "Tier": tier, "N": len(sub),
                                  "Grade_median": sub["Grade"].median() if len(sub) else np.nan,
                                  "Acceptable_pct": 100 * sub["Acceptable"].mean() if len(sub) else np.nan,
                                  "Reject_pct": 100 * (sub["Grade"] == 4).mean() if len(sub) else np.nan})
            groups = [s[s[tier_col] == t_]["Grade"] for t_ in triage.TIERS if (s[tier_col] == t_).sum() > 0]
            kw_p = kruskal(*groups).pvalue if len(groups) > 1 else np.nan
            rho, p = spearmanr(s[tier_col].map(TIER_RANK), s["Grade"])
            tier_rows.append({"Triage": name, "Label": label, "Tier": "ALL", "N": len(s),
                              "Spearman_tier_vs_grade": rho, "Spearman_p": p, "KruskalWallis_p": kw_p,
                              "AUC_score_for_acceptable": auc(s["Acceptable"], s[score_col])})
    pd.DataFrame(tier_rows).to_csv(out / "Expert_by_Triage_Tier.csv", index=False)

    # 5. Koos -----------------------------------------------------------------------------
    koos = []
    for label, s in df.groupby("Label", sort=False):
        for k, sub in s.groupby("Koos"):
            koos.append({"Label": label, "Koos": k, "N": len(sub), "Grade_median": sub["Grade"].median(),
                         "Acceptable_pct": 100 * sub["Acceptable"].mean(), "DSC_median": 100 * sub["DSC"].median(),
                         "HD95_median": sub["HD95_mm"].median()})
        koos.append({"Label": label, "Koos": "KW_p", "N": len(s),
                     "Grade_median": kruskal(*[x["Grade"] for _, x in s.groupby("Koos")]).pvalue})
    pd.DataFrame(koos).to_csv(out / "Expert_by_Koos.csv", index=False)

    print(pd.DataFrame(dist)[["Label", "N", "Median", "Grade1_n", "Grade2_n", "Grade3_n", "Grade4_n",
                              "Acceptable_pct", "Acceptable_CI95"]].to_string(index=False))
    print(t.round(4).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

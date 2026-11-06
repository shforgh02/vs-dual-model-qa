"""High-value secondary analyses (external cohort). Writes CSVs to 02_Results/extra/.

1. Triage_Diagnostic_Accuracy   concordance tiers as a test for expert-judged editing need
2. Volumetric_Agreement         ICC(2,1), Bland-Altman for volume and maximum diameters
3. Reference_Sensitivity        metrics against the raw (uncalibrated) RTSTRUCT vs calibrated reference
4. Subgroup_Robustness /        performance by vendor, voxel size, tumour volume, Koos, NF2;
   Failure_Risk_Factors         univariable odds ratios for an unacceptable contour (expert grade >= 3)
5. Tier_Dosimetric_Equivalence  equivalence of plan-quality metrics within each concordance tier
6. Koos_From_Contours           Koos staging from reference- vs AI-derived morphometry (repeated CV)

Usage: python extra_analyses.py --results <02_Results> --grading-xlsx <private Expert_Grading.xlsx>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, stats  # noqa: E402

GRADED = [("ceT1 · Kujawa et al.", cases.ARM_A, "Kujawa"), ("ceT1 · Our model", cases.ARM_A, "Our_Model"),
          ("hrT2 · Our model", cases.ARM_B, "Our_Model"), ("hrT2 · Ensemble Max", cases.ARM_B, "Ensemble_Max")]
ARM_MODELS = {cases.ARM_A: ["Our_Model", "Kujawa"], cases.ARM_B: ["Our_Model", "Kujawa", "Ensemble_Max"]}
RNG = np.random.default_rng(42)


# ----------------------------------------------------------------------------- helpers
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return 100 * p, 100 * max(0, c - h), 100 * min(1, c + h)


def binary_test(test, truth):
    test, truth = np.asarray(test, bool), np.asarray(truth, bool)
    tp, fp = int(np.sum(test & truth)), int(np.sum(test & ~truth))
    fn, tn = int(np.sum(~test & truth)), int(np.sum(~test & ~truth))
    out = {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
    for name, k, n in (("Sensitivity", tp, tp + fn), ("Specificity", tn, tn + fp), ("PPV", tp, tp + fp), ("NPV", tn, tn + fn)):
        v, lo, hi = wilson(k, n)
        out.update({name: v, f"{name}_lo": lo, f"{name}_hi": hi})
    return out


def auc_ci(y, s, n_boot=2000):
    from sklearn.metrics import roc_auc_score

    y, s = np.asarray(y), np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(set(y)) < 2:
        return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s)
    bs = []
    for _ in range(n_boot):
        i = RNG.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            bs.append(roc_auc_score(y[i], s[i]))
    return a, np.quantile(bs, .025), np.quantile(bs, .975)


def icc_a1(x, y):
    """ICC(2,1): two-way random effects, absolute agreement, single measurement."""
    m = np.column_stack([x, y]).astype(float)
    m = m[~np.isnan(m).any(1)]
    n, k = m.shape
    g = m.mean()
    ssr = k * ((m.mean(1) - g) ** 2).sum()
    ssc = n * ((m.mean(0) - g) ** 2).sum()
    sse = ((m - g) ** 2).sum() - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def icc_ci(x, y, n_boot=2000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    est = icc_a1(x, y)
    bs = [icc_a1(x[i], y[i]) for i in (RNG.integers(0, len(x), len(x)) for _ in range(n_boot))]
    return est, np.quantile(bs, .025), np.quantile(bs, .975)


# ----------------------------------------------------------------------------- 1
def triage_accuracy(long):
    rows = []
    for label, s in long.groupby("Label", sort=False):
        need_edit, reject = s["Grade"] >= 3, s["Grade"] == 4
        tiers = s["Gate_Tier"]
        for test_name, test, target_name, target in (
            ("Red tier", tiers == "Tier 3: Red", "reject (grade 4)", reject),
            ("Red tier", tiers == "Tier 3: Red", "needs editing (grade 3-4)", need_edit),
            ("Not Green (Yellow or Red)", tiers != "Tier 1: Green", "needs editing (grade 3-4)", need_edit),
            ("Not Green (Yellow or Red)", tiers != "Tier 1: Green", "reject (grade 4)", reject),
        ):
            rows.append({"Label": label, "Test": test_name, "Target": target_name, "N": len(s),
                         "Prevalence_pct": 100 * target.mean(), **binary_test(test, target)})
        green = s[tiers == "Tier 1: Green"]
        k_rej = int((green["Grade"] == 4).sum())
        v, lo, hi = wilson(k_rej, len(green))
        a, alo, ahi = auc_ci(need_edit.astype(int), -s["DSC_inter"])
        rows.append({"Label": label, "Test": "Green tier", "Target": "summary", "N": len(s),
                     "Green_n": len(green), "Green_pct_of_cases": 100 * len(green) / len(s),
                     "Green_acceptable_pct": 100 * (green["Grade"] <= 2).mean(),
                     "Green_reject_n": k_rej, "Green_reject_pct_upper95": hi,
                     "Rejects_captured_by_Red_pct": 100 * ((s["Grade"] == 4) & (tiers == "Tier 3: Red")).sum()
                     / max(int((s["Grade"] == 4).sum()), 1),
                     "AUC_DSCinter_for_needs_editing": a, "AUC_lo": alo, "AUC_hi": ahi})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 2
def volumetric_agreement(morph):
    rows = []
    for arm, models in ARM_MODELS.items():
        a = morph[morph["Arm"] == arm]
        for m in models:
            for q, unit in (("Vol_cc", "cc"), ("MaxDiam3D_mm", "mm"), ("MaxAxialDiam_mm", "mm")):
                x, y = a[f"{m}_{q}"].values, a[f"GT_{q}"].values
                icc, lo, hi = icc_ci(x, y)
                ba = stats.bland_altman(x, y)
                rel = 100 * (x - y) / np.where(y > 0, y, np.nan)
                rows.append({"Arm": arm, "Model": m, "Quantity": q, "Unit": unit, "N": ba["n"], "ICC_A1": icc,
                             "ICC_lo": lo, "ICC_hi": hi, "Bias": ba["bias"], "LoA_low": ba["loa_low"],
                             "LoA_high": ba["loa_high"], "Median_rel_diff_pct": np.nanmedian(rel),
                             "IQR_rel_low": np.nanpercentile(rel, 25), "IQR_rel_high": np.nanpercentile(rel, 75),
                             "Spearman_rho": pd.Series(x).corr(pd.Series(y), method="spearman")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3
def reference_sensitivity(morph, qa):
    rows = []
    for arm, models in ARM_MODELS.items():
        q = qa[qa["Arm"] == arm]
        q = q.drop(columns=[c for c in q.columns if c in morph.columns and c not in ("Arm", "Case_ID")])
        a = morph[morph["Arm"] == arm].merge(q, on=["Arm", "Case_ID"])
        rows.append({"Arm": arm, "Model": "Reference", "Metric": "Volume_cc",
                     "Calibrated_median": a["GT_Vol_cc"].median(), "Raw_median": a["GTraw_Vol_cc"].median()})
        for m in models:
            for met, sc in (("DSC", 100), ("HD95_mm", 1), ("NSD_1mm_pct", 1), ("RVE_pct", 1)):
                cal, raw = a[f"{m}_{met}"] * sc, a[f"{m}_vsRaw_{met}"] * sc
                w = stats.paired_wilcoxon(raw, cal)
                rows.append({"Arm": arm, "Model": m, "Metric": met, "Calibrated_mean": cal.mean(), "Calibrated_median": cal.median(),
                             "Raw_mean": raw.mean(), "Raw_median": raw.median(), "Diff_mean": w["mean_diff"], "p": w["p"]})
        if len(models) > 1:
            for ref in ("", "vsRaw_"):
                d = a[f"Our_Model_{ref}DSC"] - a[f"Kujawa_{ref}DSC"]
                rows.append({"Arm": arm, "Model": "Our - Kujawa", "Metric": f"DSC difference ({'raw' if ref else 'calibrated'} reference)",
                             "Calibrated_mean": 100 * d.mean() if not ref else np.nan, "Raw_mean": 100 * d.mean() if ref else np.nan,
                             "p": stats.paired_wilcoxon(a[f"Our_Model_{ref}DSC"], a[f"Kujawa_{ref}DSC"])["p"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4
def subgroups(qa, morph, imaging, koos, long):
    base = qa.drop(columns=["GT_Vol_cc"], errors="ignore").merge(
        morph[["Arm", "Case_ID", "GT_Vol_cc", "GT_MedialDist_mm"]], on=["Arm", "Case_ID"])
    t1 = imaging[imaging["Series"] == "T1+Gd"][["Case_ID", "Manufacturer", "PixelSpacing_mm"]]
    base = base.merge(t1, on="Case_ID", how="left").merge(koos, on="Case_ID", how="left")
    base["Vendor"] = np.where(base["Manufacturer"].str.contains("GE", na=False), "GE", "Siemens/Philips")
    base["Resolution"] = np.where(base["PixelSpacing_mm"].str.startswith(("0.5", "0.4", "0.2"), na=False),
                                  "≤0.5 mm in-plane", "≈1 mm in-plane")
    base["Volume_group"] = pd.cut(base["GT_Vol_cc"], [0, 0.5, 2.0, 5.0, 1e9],
                                  labels=["<0.5 cc", "0.5–2 cc", "2–5 cc", ">5 cc"], right=False)
    base["NF2_bilateral"] = np.where(base["Is_Bilateral_7"] == 1, "Bilateral (NF2)", "Unilateral")
    rows, ors = [], []
    for label, arm, m in GRADED:
        s = base[base["Arm"] == arm].copy()
        g = long[long["Label"] == label][["Case_ID", "Grade"]]
        s = s.merge(g, on="Case_ID", how="left")
        s["Unacceptable"] = (s["Grade"] >= 3).astype(float)
        for factor in ("Vendor", "Resolution", "Volume_group", "Koos", "NF2_bilateral"):
            groups = []
            for lev, sub in s.groupby(factor, observed=True):
                d = sub[f"{m}_DSC"] * 100
                groups.append(d.dropna())
                rows.append({"Label": label, "Factor": factor, "Level": lev, "N": len(sub),
                             "DSC_median": d.median(), "DSC_q1": d.quantile(.25), "DSC_q3": d.quantile(.75),
                             "HD95_median": sub[f"{m}_HD95_mm"].median(), "Fail_DSC_lt_0.5_n": int((d < 50).sum()),
                             "Unacceptable_pct": 100 * sub["Unacceptable"].mean()})
            if len(groups) > 1:
                rows.append({"Label": label, "Factor": factor, "Level": "Kruskal-Wallis p (DSC)",
                             "N": len(s), "DSC_median": kruskal(*groups).pvalue})
        # univariable logistic regression: unacceptable contour
        import statsmodels.api as sm

        preds = {"log2(reference volume)": np.log2(s["GT_Vol_cc"].clip(lower=0.01)),
                 "Vendor non-GE": (s["Vendor"] != "GE").astype(float),
                 "≈1 mm in-plane": (s["Resolution"] == "≈1 mm in-plane").astype(float),
                 "Koos (per grade)": s["Koos"].astype(float),
                 "Bilateral (NF2)": (s["NF2_bilateral"] != "Unilateral").astype(float)}
        for name, x in preds.items():
            ok = x.notna() & s["Unacceptable"].notna()
            try:
                fit = sm.Logit(s.loc[ok, "Unacceptable"], sm.add_constant(x[ok])).fit(disp=0)
                b, se = fit.params.iloc[1], fit.bse.iloc[1]
                ors.append({"Label": label, "Predictor": name, "Events": int(s.loc[ok, "Unacceptable"].sum()), "N": int(ok.sum()),
                            "OR": np.exp(b), "OR_lo": np.exp(b - 1.96 * se), "OR_hi": np.exp(b + 1.96 * se),
                            "p": fit.pvalues.iloc[1]})
            except Exception as exc:  # perfect separation etc.
                ors.append({"Label": label, "Predictor": name, "Note": f"not estimable ({type(exc).__name__})"})
    return pd.DataFrame(rows), pd.DataFrame(ors)


# ----------------------------------------------------------------------------- 5
def tier_equivalence(dos, tiers):
    df = dos.merge(tiers[["Arm", "Case_ID", "Gate_Tier"]], on=["Arm", "Case_ID"])
    rows = []
    for arm, models in ARM_MODELS.items():
        for tier in ("Tier 1: Green", "Tier 2: Yellow", "Tier 3: Red"):
            s = df[(df["Arm"] == arm) & (df["Gate_Tier"] == tier)]
            for m in models:
                for k, margin in (("Coverage", 5.0), ("D95", 1.0), ("PCI", 0.10)):
                    t = stats.tost_paired(s[f"{m}_G75_{k}"], s[f"GT_G75_{k}"], margin)
                    rows.append({"Arm": arm, "Tier": tier, "Model": m, "Metric": k, "N": t["n"], "Margin": margin,
                                 "Mean_diff": t["mean_diff"], "CI90_low": t["ci_low"], "CI90_high": t["ci_high"],
                                 "Equivalent": t["equivalent"],
                                 "Model_mean": s[f"{m}_G75_{k}"].mean(), "Reference_mean": s[f"GT_G75_{k}"].mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 6
def koos_from_contours(morph, koos, n_repeats=20):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = ["Vol_cc", "MaxDiam3D_mm", "MaxAxialDiam_mm", "MedialDist_mm"]
    sources = [("Reference contour", cases.ARM_A, "GT"), ("ceT1 · Our model", cases.ARM_A, "Our_Model"),
               ("ceT1 · Kujawa et al.", cases.ARM_A, "Kujawa"), ("hrT2 · Our model", cases.ARM_B, "Our_Model"),
               ("hrT2 · Ensemble Max", cases.ARM_B, "Ensemble_Max")]

    def X_of(df, pref):
        X = df[[f"{pref}_{f}" for f in feats]].copy()
        X.columns = feats
        X["Vol_cc"] = np.log(X["Vol_cc"].clip(lower=0.005))
        return X.fillna(X.median())

    ref = morph[morph["Arm"] == cases.ARM_A].merge(koos, on="Case_ID").dropna(subset=["Koos"])
    y = ref["Koos"].astype(int).values
    preds = {name: [] for name, _, _ in sources}
    probs34 = {name: [] for name, _, _ in sources}
    truths = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
        for tr, te in skf.split(ref, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            clf.fit(X_of(ref.iloc[tr], "GT"), y[tr])
            test_ids = ref.iloc[te]["Case_ID"]
            truths.append(pd.Series(y[te], index=test_ids.values))
            for name, arm, pref in sources:
                src = morph[(morph["Arm"] == arm) & morph["Case_ID"].isin(test_ids)].set_index("Case_ID").reindex(test_ids)
                Xt = X_of(src.reset_index(), pref)
                preds[name].append(pd.Series(clf.predict(Xt), index=test_ids.values))
                p = clf.predict_proba(Xt)
                probs34[name].append(pd.Series(p[:, list(clf.classes_).index(3):].sum(1), index=test_ids.values))
    truth = pd.concat(truths)
    rows = []
    for name, _, _ in sources:
        pr = pd.concat(preds[name])
        ok = pr.index.isin(truth.index)
        t, p = truth.values, pr.reindex(truth.index).values
        valid = ~pd.isna(p)
        pb = pd.concat(probs34[name]).reindex(truth.index).values
        rows.append({"Features_from": name, "Evaluations": int(valid.sum()),
                     "Accuracy_pct": 100 * np.mean(t[valid] == p[valid]),
                     "Quadratic_kappa": cohen_kappa_score(t[valid], p[valid].astype(int), weights="quadratic"),
                     "Within_one_grade_pct": 100 * np.mean(np.abs(t[valid] - p[valid]) <= 1),
                     "AUC_Koos_3_4": roc_auc_score((t[valid] >= 3).astype(int), pb[valid])})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--grading-xlsx", required=True,
                    help="private expert-grading workbook (first column: case ID; sixth column: Koos grade)")
    args = ap.parse_args(argv)
    R = Path(args.results)
    out = R / "extra"
    out.mkdir(parents=True, exist_ok=True)
    long = pd.read_csv(R / "expert_review" / "Expert_Grading_Long.csv")
    morph = pd.read_csv(out / "Case_Morphometry.csv")
    qa = pd.read_csv(R / "external_geometric" / "Master_Full_Geometric_QA_Report.csv")
    imaging = pd.read_csv(R / "cohort" / "Imaging_Parameters_PerCase.csv")
    tiers = pd.read_csv(R / "triage" / "Dual_Model_Gate_Tiers_PerCase.csv")
    dos = pd.read_csv(R / "dosimetry" / "Dosimetry_PerCase_Included.csv")
    g = pd.read_excel(args.grading_xlsx, sheet_name=0, header=1).iloc[:, [0, 5]]
    g.columns = ["Case_ID", "Koos"]

    results = {
        "Triage_Diagnostic_Accuracy": triage_accuracy(long),
        "Volumetric_Agreement": volumetric_agreement(morph),
        "Reference_Sensitivity": reference_sensitivity(morph, qa),
        "Tier_Dosimetric_Equivalence": tier_equivalence(dos, tiers),
        "Koos_From_Contours": koos_from_contours(morph, g),
    }
    results["Subgroup_Robustness"], results["Failure_Risk_Factors"] = subgroups(qa, morph, imaging, g, long)
    for name, df in results.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()

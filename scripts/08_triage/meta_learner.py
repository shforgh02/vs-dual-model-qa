"""Radiomic / uncertainty meta-learner for automated QA triage.

1. Internal 5-fold CV (folds = nnU-Net folds) on true-positive tumour components of the
   development data; four classifiers compared by AUPRC / AUROC / Brier score.
2. The best classifier (by AUPRC) is calibrated on the out-of-fold predictions:
   tau_green = lowest threshold with >= 95 % precision for "acceptable"
   (DSC >= 0.85 and HD95 <= 2.5 mm); tau_red = 0.30.
3. Zero-shot external application: mean probability of the 5 fold models.

Input : --train-csv  training_true_blobs_features.csv (24 features + fold + targets)
        --qa-csv     Master_Full_Geometric_QA_Report.csv (external, from run_external_pipeline.py)
Output: MetaLearner_CV_Model_Selection.csv, MetaLearner_Feature_Importance.csv,
        MetaLearner_Thresholds.json, internal_oof_triage_results.csv,
        external_<arm>_triage_results.csv, MetaLearner_Tier_Statistics.csv

--legacy reproduces Script.ipynb cell 3 (external NaNs filled with the external median).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, triage  # noqa: E402
from vsseg.features import FEATURES  # noqa: E402

warnings.filterwarnings("ignore")
EXT_MODELS = ["Our_Model", "Kujawa", "Ensemble_Max"]


def reshape_external(qa: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for _, row in qa.iterrows():
        for m in EXT_MODELS:
            if f"{m}_DSC" not in row or pd.isna(row[f"{m}_DSC"]):
                continue
            rec = {"case_id": row["Case_ID"], "Arm": row["Arm"], "Model": m,
                   "target_dice": row[f"{m}_DSC"], "target_hd95": row[f"{m}_HD95_mm"],
                   "Is_Bilateral_7": row.get("Is_Bilateral_7", np.nan)}
            for f in FEATURES:
                rec[f] = row.get(f"{m}_feat_{f}", np.nan)
            recs.append(rec)
    df = pd.DataFrame(recs)
    df["Target_Green"] = triage.acceptable_label(df["target_dice"], df["target_hd95"])
    return df


def tier_stats(df: pd.DataFrame, cohort: str) -> list[dict]:
    rows = []
    for tier in triage.TIERS:
        sub = df[df["Triage_Tier"] == tier]
        rows.append({"Cohort": cohort, "Tier": tier, "N": len(sub), "Pct": 100.0 * len(sub) / max(len(df), 1),
                     "DSC_Mean": sub["target_dice"].mean() * 100, "DSC_SD": sub["target_dice"].std() * 100,
                     "DSC_Median": sub["target_dice"].median() * 100,
                     "HD95_Mean": sub["target_hd95"].mean(), "HD95_SD": sub["target_hd95"].std(),
                     "HD95_Median": sub["target_hd95"].median(),
                     "Pct_Acceptable": 100.0 * sub["Target_Green"].mean() if len(sub) else np.nan})
    return rows


def main(argv=None):
    from sklearn.metrics import average_precision_score, roc_auc_score

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--qa-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--train-recovered", type=int, choices=[0, 1], default=None,
                    help="if the training table has a `recovered` column, keep only rows with this value")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train_csv)
    if args.train_recovered is not None and "recovered" in train.columns:
        train = train[train["recovered"] == args.train_recovered].reset_index(drop=True)
    train["Target_Green"] = triage.acceptable_label(train["target_dice"], train["target_hd95"])
    ext = reshape_external(pd.read_csv(args.qa_csv))
    feats = sorted(set(FEATURES) & set(train.columns) & set(ext.columns))
    train_median = train[feats].median()
    train[feats] = train[feats].fillna(train_median)
    ext[feats] = ext[feats].fillna(ext[feats].median() if args.legacy else train_median)
    print(f"{len(train)} training components, {len(ext)} external rows, {len(feats)} features")

    # ---- 1. internal CV model selection --------------------------------------------
    names = list(triage.candidate_models().keys())
    oof = {n: np.zeros(len(train)) for n in names}
    fold_models = {n: [] for n in names}
    for k in sorted(train["fold"].unique()):
        tr, va = train["fold"] != k, train["fold"] == k
        for n, clf in triage.candidate_models().items():
            clf.fit(train.loc[tr, feats], train.loc[tr, "Target_Green"])
            oof[n][va.values] = clf.predict_proba(train.loc[va, feats])[:, 1]
            fold_models[n].append(clf)
    y = train["Target_Green"].values
    cv = pd.DataFrame([{"Model": n, "AUROC": roc_auc_score(y, oof[n]), "AUPRC": average_precision_score(y, oof[n]),
                        "Brier": float(np.mean((oof[n] - y) ** 2))} for n in names])
    best = cv.loc[cv["AUPRC"].idxmax(), "Model"]
    cv["Selected"] = cv["Model"] == best
    cv.to_csv(out / "MetaLearner_CV_Model_Selection.csv", index=False)
    print(cv.round(4).to_string(index=False))

    # ---- 2. feature importance (RF impurity, as in the draft; XGBoost gain, the chosen model)
    imp = pd.DataFrame({"Feature": feats,
                        "RF_Impurity": np.mean([m.feature_importances_ for m in fold_models["Random_Forest"]], 0),
                        "XGB_Gain": np.mean([m.feature_importances_ for m in fold_models["XGBoost"]], 0)})
    imp.sort_values("RF_Impurity", ascending=False).to_csv(out / "MetaLearner_Feature_Importance.csv", index=False)

    # ---- 3. calibration on OOF -----------------------------------------------------------
    tau_g = triage.green_threshold(y, oof[best])
    thresholds = {"best_model": best, "tau_green": tau_g, "tau_red": triage.META_TAU_RED,
                  "precision_target": triage.META_PRECISION_TARGET,
                  "label": f"DSC >= {triage.ACCEPT_DSC} and HD95 <= {triage.ACCEPT_HD95} mm"}
    with open(out / "MetaLearner_Thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    train["Pred_Prob"] = oof[best]
    train["Triage_Tier"] = [triage.meta_tier(p, tau_g) for p in oof[best]]
    train.to_csv(out / "internal_oof_triage_results.csv", index=False)
    stats = tier_stats(train, "Internal OOF")
    print(f"best = {best}, tau_green = {tau_g:.3f}")

    # ---- 4. external, zero-shot -----------------------------------------------------------
    ext["Pred_Prob"] = np.mean([m.predict_proba(ext[feats])[:, 1] for m in fold_models[best]], axis=0)
    ext["Triage_Tier"] = [triage.meta_tier(p, tau_g) for p in ext["Pred_Prob"]]
    for arm in ext["Arm"].unique():
        a = ext[ext["Arm"] == arm]
        a.to_csv(out / f"external_{arm.replace(' ', '_').replace('(', '').replace(')', '')}_triage_results.csv",
                 index=False)
        for m in EXT_MODELS:
            sub = a[a["Model"] == m]
            if len(sub):
                stats += tier_stats(sub, f"{arm} | {m}")
                c = sub["Triage_Tier"].value_counts()
                print(f"{arm:18s} {m:13s} " + "  ".join(f"{t.split(': ')[1]}={c.get(t, 0)}" for t in triage.TIERS))
    pd.DataFrame(stats).to_csv(out / "MetaLearner_Tier_Statistics.csv", index=False)


if __name__ == "__main__":
    main()

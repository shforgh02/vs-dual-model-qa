"""Quality-assurance triage: dual-model concordance gate and radiomic meta-learner."""
from __future__ import annotations

import numpy as np
import pandas as pd

GREEN, YELLOW, RED = "Tier 1: Green", "Tier 2: Yellow", "Tier 3: Red"
TIERS = [GREEN, YELLOW, RED]
TIER_ACTION = {GREEN: "Minimal Review", YELLOW: "Moderate Review", RED: "Major Review"}

# ---------------------------------------------------------------------------
# Dual-model spatial concordance gate (training-free)
# ---------------------------------------------------------------------------
GATE_GREEN_DSC, GATE_GREEN_HD = 0.90, 1.5
GATE_RED_DSC, GATE_RED_HD = 0.70, 3.5


def concordance_tier(dsc_inter, hd_inter, green_dsc=GATE_GREEN_DSC, green_hd=GATE_GREEN_HD,
                     red_dsc=GATE_RED_DSC, red_hd=GATE_RED_HD) -> str:
    """Methods rule: Red if DSC < 0.70 or HD95 > 3.5 mm; Green if DSC >= 0.90 and HD95 <= 1.5 mm."""
    if pd.isna(dsc_inter) or pd.isna(hd_inter):
        return RED
    if dsc_inter < red_dsc or hd_inter > red_hd:
        return RED
    if dsc_inter >= green_dsc and hd_inter <= green_hd:
        return GREEN
    return YELLOW


def concordance_tier_legacy_cell1(dsc_inter, hd_inter) -> str:
    """Rule stored by Script.ipynb cell 1 (Yellow tested before Red). Regression check only."""
    if dsc_inter == 0.0 and hd_inter >= 50.0:
        return RED
    if dsc_inter >= 0.90 and hd_inter <= 1.5:
        return GREEN
    if (0.70 <= dsc_inter < 0.90) or (1.5 < hd_inter <= 3.5):
        return YELLOW
    return RED


# ---------------------------------------------------------------------------
# Meta-learner
# ---------------------------------------------------------------------------
ACCEPT_DSC, ACCEPT_HD95 = 0.85, 2.5      # label: contour acceptable without major edits
META_TAU_RED = 0.30
META_PRECISION_TARGET = 0.95


def acceptable_label(dice: pd.Series, hd95: pd.Series) -> pd.Series:
    return ((dice >= ACCEPT_DSC) & (hd95 <= ACCEPT_HD95)).astype(int)


def candidate_models(seed: int = 42) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    return {
        "Logistic_Regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))]),
        "Random_Forest": RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5,
                                                random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, random_state=seed, eval_metric="logloss"),
        "MLP": Pipeline([("scaler", StandardScaler()),
                         ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=500,
                                               random_state=seed, early_stopping=True))]),
    }


def green_threshold(y_true, probs, precision_target: float = META_PRECISION_TARGET) -> float:
    """Lowest threshold whose out-of-fold precision for 'acceptable' is >= target."""
    from sklearn.metrics import precision_recall_curve

    precision, _, thresholds = precision_recall_curve(y_true, probs)
    ok = np.where(precision[:-1] >= precision_target)[0]
    return float(thresholds[ok[0]]) if len(ok) else 0.50


def meta_tier(p: float, tau_green: float, tau_red: float = META_TAU_RED) -> str:
    if p >= tau_green:
        return GREEN
    if p >= tau_red:
        return YELLOW
    return RED

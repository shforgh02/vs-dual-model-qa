"""Descriptive statistics and paired tests used in the paper."""
from __future__ import annotations

import numpy as np
import pandas as pd


def describe(x, scale: float = 1.0) -> dict:
    """mean, SD (ddof=1), median, IQR, min, max, n of a 1-D sample (NaNs dropped)."""
    s = pd.Series(x, dtype=float).dropna() * scale
    if len(s) == 0:
        return {k: np.nan for k in ("n", "mean", "sd", "median", "q1", "q3", "min", "max")} | {"n": 0}
    return {"n": int(len(s)), "mean": float(s.mean()), "sd": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "median": float(s.median()), "q1": float(s.quantile(0.25)), "q3": float(s.quantile(0.75)),
            "min": float(s.min()), "max": float(s.max())}


def fmt_mean_sd(d: dict, nd: int = 2) -> str:
    return f"{d['mean']:.{nd}f} ± {d['sd']:.{nd}f}"


def fmt_median_iqr(d: dict, nd: int = 2) -> str:
    return f"{d['median']:.{nd}f} [{d['q1']:.{nd}f}–{d['q3']:.{nd}f}]"


def bootstrap_ci(x, stat=np.mean, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap CI for a statistic of one sample."""
    x = np.asarray(pd.Series(x, dtype=float).dropna())
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_wilcoxon(a, b) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired samples (pairs with a NaN dropped)."""
    from scipy.stats import wilcoxon

    df = pd.DataFrame({"a": a, "b": b}).dropna()
    diff = df["a"] - df["b"]
    out = {"n": len(df), "median_diff": float(diff.median()) if len(df) else np.nan,
           "mean_diff": float(diff.mean()) if len(df) else np.nan}
    if len(df) < 2 or np.allclose(diff, 0):
        return out | {"W": np.nan, "p": 1.0 if len(df) else np.nan}
    res = wilcoxon(df["a"], df["b"], zero_method="wilcox", alternative="two-sided")
    return out | {"W": float(res.statistic), "p": float(res.pvalue)}


def bland_altman(a, b) -> dict:
    """Bias (mean of a - b), SD of differences and 95 % limits of agreement."""
    df = pd.DataFrame({"a": a, "b": b}).dropna()
    d = df["a"] - df["b"]
    sd = float(d.std(ddof=1)) if len(d) > 1 else np.nan
    bias = float(d.mean()) if len(d) else np.nan
    return {"n": len(d), "bias": bias, "sd_diff": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}


def tost_paired(a, b, margin: float, alpha: float = 0.05, n_boot: int = 10_000, seed: int = 42) -> dict:
    """Equivalence of paired samples within ±margin on the MEAN difference (TOST at level alpha).

    Equivalent if the bootstrap (1 - 2*alpha) percentile CI of the mean difference lies inside
    (-margin, +margin). A rank-based TOST was not used: it tests the pseudo-median and declares
    equivalence despite a few catastrophic failures that drive the mean bias. The Hodges-Lehmann
    estimate (median of Walsh averages) is reported alongside for the typical case.
    """
    df = pd.DataFrame({"a": a, "b": b}).dropna()
    d = (df["a"] - df["b"]).values
    if len(d) < 5:
        return {"n": len(d), "margin": margin, "mean_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "hodges_lehmann": np.nan, "equivalent": False}
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    walsh = (d[:, None] + d[None, :])[np.triu_indices(len(d))] / 2.0
    return {"n": len(d), "margin": margin, "mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "hodges_lehmann": float(np.median(walsh)), "equivalent": bool(lo > -margin and hi < margin)}


def holm(pvals) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj

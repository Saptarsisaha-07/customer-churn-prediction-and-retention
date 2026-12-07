"""Metrics, repeated cross-validation, bootstrap CIs and calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

METRICS = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "brier": brier_score_loss,
    "log_loss": log_loss,
}
HIGHER_IS_BETTER = {"roc_auc": True, "pr_auc": True, "brier": False, "log_loss": False}


def score_all(y, p) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {name: float(fn(y, p)) for name, fn in METRICS.items()}


# --------------------------------------------------------------------------- CV
def repeated_cv(pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5,
                n_repeats: int = 3, seed: int = 0):
    """Repeated stratified K-fold.

    Returns
    -------
    oof   : array [n_repeats, n_samples] of out-of-fold probabilities
    folds : DataFrame, one row per (repeat, fold) with all metrics
    """
    y_arr = np.asarray(y)
    oof = np.zeros((n_repeats, len(y_arr)))
    rows = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
        for k, (tr, va) in enumerate(skf.split(X, y_arr)):
            model = clone(pipeline).fit(X.iloc[tr], y_arr[tr])
            p = model.predict_proba(X.iloc[va])[:, 1]
            oof[r, va] = p
            rows.append({"repeat": r, "fold": k, **score_all(y_arr[va], p)})
    return oof, pd.DataFrame(rows)


def summarise_folds(folds: pd.DataFrame) -> dict:
    out = {}
    for m in METRICS:
        out[f"{m}_mean"] = folds[m].mean()
        out[f"{m}_sd"] = folds[m].std(ddof=1)
    return out


def paired_fold_comparison(folds_a: pd.DataFrame, folds_b: pd.DataFrame, metric: str = "pr_auc") -> dict:
    """A minus B on identical folds (same seeds => same splits).  The paired SE is far
    smaller than the unpaired one because fold difficulty cancels out."""
    d = folds_a[metric].to_numpy() - folds_b[metric].to_numpy()
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"mean_diff": float(d.mean()), "paired_se": float(se),
            "folds_a_better": int((d > 0).sum()), "n_folds": int(len(d))}


# --------------------------------------------------------------- operating point
def threshold_report(y, p, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_contacted": tp + fp, "share_contacted": (tp + fp) / len(y),
            "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else float("nan"),
            "accuracy": (tp + tn) / len(y)}


def recall_at_precision(y, p, target_precision: float) -> dict:
    """Highest recall achievable while precision >= target (the 'recall at chosen precision'
    metric from the project brief)."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    ok = precision[:-1] >= target_precision
    if not ok.any():
        return {"target_precision": target_precision, "recall": 0.0, "threshold": float("nan")}
    i = np.argmax(np.where(ok, recall[:-1], -1))
    return {"target_precision": target_precision, "recall": float(recall[i]),
            "threshold": float(thresholds[i])}


# --------------------------------------------------------------------- bootstrap
def bootstrap_ci(y, p, fn, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for any metric fn(y, p) -> float."""
    y = np.asarray(y); p = np.asarray(p)
    rng = np.random.default_rng(seed)
    n = len(y); stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        stats.append(fn(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(fn(y, p)), float(lo), float(hi)


def paired_bootstrap_diff(y, p_a, p_b, fn, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Bootstrap the metric difference (A - B) on the SAME resamples."""
    y = np.asarray(y); p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    rng = np.random.default_rng(seed)
    n = len(y); diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx]))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(fn(y, p_a) - fn(y, p_b)), "ci_low": float(lo), "ci_high": float(hi),
            "prob_a_better": float((np.asarray(diffs) > 0).mean())}


# -------------------------------------------------------------------- calibration
def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Quantile-binned reliability table: mean predicted vs observed churn rate."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"], n_bins, duplicates="drop")
    t = df.groupby("bin", observed=True).agg(n=("y", "size"), mean_predicted=("p", "mean"),
                                             observed_rate=("y", "mean")).reset_index(drop=True)
    return t


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    t = calibration_table(y, p, n_bins)
    return float((t["n"] * (t["mean_predicted"] - t["observed_rate"]).abs()).sum() / t["n"].sum())

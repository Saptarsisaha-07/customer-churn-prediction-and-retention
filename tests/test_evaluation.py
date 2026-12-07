import numpy as np
import pytest

from churn_ml import evaluation as ev


def _calibrated(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=n)
    return (rng.uniform(size=n) < p).astype(int), p


def test_threshold_report_hand_example():
    y = np.array([1, 1, 0, 0, 1]); p = np.array([0.9, 0.4, 0.8, 0.1, 0.7])
    r = ev.threshold_report(y, p, 0.5)       # predicted positive: rows 0, 2, 4
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)
    assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == len(y)


def test_recall_at_precision_matches_analytic_value():
    y, p = _calibrated(40000)                # uniform calibrated scores: precision(t)=(1+t)/2, recall(t)=1-t^2
    r = ev.recall_at_precision(y, p, 0.7)
    assert r["recall"] == pytest.approx(1 - 0.4 ** 2, abs=0.03)


def test_calibration_error_detects_miscalibration():
    y, p = _calibrated()
    assert ev.expected_calibration_error(y, p) < 0.03
    assert ev.expected_calibration_error(y, p ** 3) > 0.10     # a deliberately distorted score


def test_bootstrap_ci_contains_point_estimate():
    y, p = _calibrated(2000)
    pt, lo, hi = ev.bootstrap_ci(y, p, ev.METRICS["roc_auc"], n_boot=300)
    assert lo <= pt <= hi and hi - lo < 0.1


def test_paired_bootstrap_detects_a_real_difference():
    y, p = _calibrated(3000)
    noisy = np.clip(p + np.random.default_rng(1).normal(0, 0.3, len(p)), 0.001, 0.999)
    d = ev.paired_bootstrap_diff(y, p, noisy, ev.METRICS["roc_auc"], n_boot=300)
    assert d["ci_low"] > 0 and d["prob_a_better"] == 1.0


def test_paired_fold_comparison_of_identical_results_is_zero():
    import pandas as pd
    f = pd.DataFrame({"pr_auc": [0.6, 0.65, 0.7, 0.62, 0.66]})
    c = ev.paired_fold_comparison(f, f.copy())
    assert c["mean_diff"] == 0 and c["folds_a_better"] == 0

"""Tests for PSI drift detection, decile calibration, and lift/gains math."""
import numpy as np
import pandas as pd

from churn_ml import monitoring


def test_psi_is_near_zero_for_identical_distributions():
    s = pd.Series(np.linspace(1, 72, 500))
    assert monitoring.compute_numeric_psi(s, s) < 1e-6
    cat = pd.Series(["Month-to-month"] * 300 + ["One year"] * 100 + ["Two year"] * 100)
    assert monitoring.compute_categorical_psi(cat, cat) < 1e-6


def test_psi_flags_large_distribution_shift():
    ref = pd.Series(np.concatenate([np.zeros(800), np.ones(200) * 50]))
    cur = pd.Series(np.concatenate([np.zeros(200), np.ones(800) * 50]))
    psi = monitoring.compute_numeric_psi(ref, cur)
    assert psi > monitoring.PSI_HIGH
    assert monitoring.psi_status(psi) == "alert_shift"


def test_decile_lift_and_gains_invariants():
    rng = np.random.default_rng(7)
    p = np.linspace(0.05, 0.95, 1000)
    y = rng.binomial(1, p)
    tbl = monitoring.decile_lift_and_calibration(y, p)
    assert len(tbl) == 10
    assert tbl["decile"].tolist() == list(range(1, 11))
    assert tbl["cum_capture_rate"].iloc[-1] == 1.0
    assert tbl["decile_lift"].iloc[0] > tbl["decile_lift"].iloc[-1]
    assert tbl["cum_lift"].iloc[-1] == 1.0

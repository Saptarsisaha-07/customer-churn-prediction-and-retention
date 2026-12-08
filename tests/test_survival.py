"""Tests for Kaplan-Meier survival, log-rank, Cox PH, and synthetic pilot uplift."""
import numpy as np
import pandas as pd

from churn_ml import survival


def test_kaplan_meier_and_rmst_known_values():
    durations = np.array([2, 4, 6, 8, 10])
    events = np.array([1, 0, 1, 0, 1])
    km = survival.kaplan_meier(durations, events)
    assert km["survival"].iloc[0] == 1.0
    # At t=2: 1 event / 5 at risk -> S = 0.8
    assert np.isclose(km.loc[km["time"] == 2, "survival"].iloc[0], 0.8)
    # At t=6: 1 event / 3 at risk -> S = 0.8 * (2/3) = 0.5333...
    assert np.isclose(km.loc[km["time"] == 6, "survival"].iloc[0], 0.8 * (2 / 3))
    r10 = survival.rmst(km, 10.0)
    assert 4.0 < r10 < 10.0


def test_conditional_expected_months_bounded_by_horizon():
    durations = np.array([1, 3, 6, 12, 24, 36, 48])
    events = np.array([1, 1, 0, 1, 0, 0, 0])
    km = survival.kaplan_meier(durations, events)
    m = survival.conditional_expected_months(km, t0=6.0, horizon=12.0)
    assert 0.0 < m <= 12.0


def test_contract_logrank_and_cox_ph_on_telco(clean_df):
    lr = survival.logrank_test(clean_df["tenure"], clean_df["ChurnFlag"], clean_df["Contract"])
    assert lr["p_value"] < 1e-10
    cox = survival.fit_cox_ph(clean_df.iloc[:1500], clean_df.iloc[1500:2200])
    assert 0.65 < cox["c_index_test"] < 0.95
    assert "hazard_ratio" in cox["hazard_ratios"].columns
    assert "reference" in cox["hazard_ratios"].columns

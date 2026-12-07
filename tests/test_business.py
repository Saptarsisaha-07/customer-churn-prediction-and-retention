"""The cost layer must reproduce hand calculations and the closed-form theory."""
import numpy as np
import pandas as pd
import pytest

from churn_ml import business as b

A = b.BusinessAssumptions(offer_cost=25, save_rate=0.25, gross_margin=0.5, horizon_months=12)


def test_customer_value_formula():
    assert b.BusinessAssumptions().customer_value(100.0) == pytest.approx(600.0)     # 100 x 0.5 x 12
    assert np.allclose(A.customer_value([50, 80]), [300, 480])


def test_realised_net_benefit_hand_computed():
    # contact two customers worth $300: churner -> 0.25*300 - 25 = +50 ; stayer -> -25 ; third not contacted
    v = np.array([300.0, 300.0, 300.0]); y = np.array([1, 0, 1]); m = np.array([True, True, False])
    assert b.realised_net_benefit(y, v, m, A) == pytest.approx(25.0)


def test_break_even_probability():
    assert b.break_even_probability(300.0, A) == pytest.approx(25 / (0.25 * 300))   # 0.3333


def test_optimal_threshold_matches_closed_form_on_calibrated_scores():
    """With calibrated p and constant V, the best threshold is C / (s V). This is THE theory behind
    'do not use 0.5'."""
    rng = np.random.default_rng(1); n = 200_000
    p = rng.uniform(size=n); y = (rng.uniform(size=n) < p).astype(int)
    V = np.full(n, 300.0)
    choice = b.choose_threshold(b.net_benefit_curve(y, p, V, A))
    assert choice["threshold"] == pytest.approx(b.break_even_probability(300.0, A), abs=0.04)
    assert choice["plateau_low"] <= choice["threshold"] <= choice["plateau_high"]


def test_expected_and_realised_benefit_agree_when_calibrated():
    rng = np.random.default_rng(2); n = 100_000
    p = rng.uniform(size=n); y = (rng.uniform(size=n) < p).astype(int); V = np.full(n, 300.0)
    row = b.net_benefit_curve(y, p, V, A, thresholds=[0.33]).iloc[0]
    assert row["expected_net_benefit_per_1000"] == pytest.approx(row["net_benefit_per_1000"], rel=0.03)


def test_higher_offer_cost_raises_threshold_and_lowers_benefit():
    rng = np.random.default_rng(3); n = 60_000
    p = rng.uniform(size=n); y = (rng.uniform(size=n) < p).astype(int); mc = np.full(n, 50.0)
    grid = b.sensitivity_grid(y, p, mc, A, offer_costs=(15, 25, 40), save_rates=(0.25,))
    assert grid["optimal_threshold"].is_monotonic_increasing
    assert grid["net_benefit_per_1000"].is_monotonic_decreasing


def test_higher_save_rate_lowers_threshold_and_raises_benefit():
    rng = np.random.default_rng(4); n = 60_000
    p = rng.uniform(size=n); y = (rng.uniform(size=n) < p).astype(int); mc = np.full(n, 50.0)
    grid = b.sensitivity_grid(y, p, mc, A, offer_costs=(25,), save_rates=(0.15, 0.25, 0.40))
    assert grid["optimal_threshold"].is_monotonic_decreasing
    assert grid["net_benefit_per_1000"].is_monotonic_increasing


def test_breakeven_save_rate_closed_form():
    # contact only certain churners (p=1): s*V - C = 0  ->  s = C/V = 25/300 = 0.083
    rng = np.random.default_rng(5); n = 100_000
    p = rng.uniform(size=n); y = (rng.uniform(size=n) < p).astype(int); mc = np.full(n, 300 / (0.5 * 12))
    assert b.breakeven_save_rate(y, p, mc, A) == pytest.approx(25 / 300, abs=0.015)


def test_strategy_comparison_orders_sensibly():
    rng = np.random.default_rng(6); n = 4000
    p = rng.uniform(size=n); y = (rng.uniform(size=n) < p).astype(int)
    df = pd.DataFrame({"Contract": rng.choice(["Month-to-month", "One year"], n), "tenure": rng.integers(0, 72, n),
                       "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], n), "MonthlyCharges": rng.uniform(30, 110, n)})
    s = b.strategy_comparison(df, y, p, A, threshold=0.3).set_index("strategy")
    assert s.loc["Do nothing", "net_benefit"] == 0
    oracle = s.loc["Oracle (contact exactly the churners)", "net_benefit"]
    assert (s["net_benefit"] <= oracle + 1e-9).all()                         # nothing beats perfect foresight
    assert s.loc["Model @ cost-optimal threshold (0.30)", "net_benefit"] > s.loc["Contact everyone", "net_benefit"]
    # 'contact everyone' hand-check: sum over churners of (sV - C) minus C for each non-churner
    V = A.customer_value(df["MonthlyCharges"])
    expect = float(np.where(y == 1, A.save_rate * V - A.offer_cost, -A.offer_cost).sum())
    assert s.loc["Contact everyone", "net_benefit"] == pytest.approx(expect)


def test_value_aware_rule_contacts_only_positive_expected_value():
    # break-even p* = C / (s V) = 25 / (0.25 V)
    #   V=100  -> p* = 1.00 : p=0.2 is below it                      -> don't contact
    #   V=1000 -> p* = 0.10 : p=0.2 is above it                      -> contact
    #   V=50   -> p* = 2.00 : unreachable. Even a CERTAIN churner is worth only s*V = $12.50 < the $25 offer,
    #                         so a very likely churner (p=0.9) is still not worth contacting.
    p = np.array([0.2, 0.2, 0.9]); v = np.array([100.0, 1000.0, 50.0])
    assert b.value_aware_mask(p, v, A).tolist() == [False, True, False]


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(7); n = 1500
    p = rng.uniform(size=n); y = (rng.uniform(size=n) < p).astype(int); V = np.full(n, 300.0)
    pt, lo, hi = b.bootstrap_net_benefit(y, V, p >= 0.33, A, n_boot=400)
    assert lo < pt < hi
    d = b.paired_bootstrap_net_benefit_diff(y, V, p >= 0.33, p >= 0.9, A, n_boot=400)
    assert d["ci_low"] < d["diff_per_1000"] < d["ci_high"] and d["prob_a_better"] > 0.95

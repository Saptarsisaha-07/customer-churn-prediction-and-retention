"""The saved model + scoring API (needs `python run_ml.py` to have been run)."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from churn_ml import config
from churn_ml.predict import load_model, score_customers, validate_input

pytestmark = pytest.mark.artifact


@pytest.fixture(scope="module")
def artifact():
    if not (config.MODELS_DIR / "churn_model.joblib").exists():
        pytest.skip("run `python run_ml.py` first")
    return load_model()


def test_metadata_is_complete_and_consistent(artifact):
    _, meta = artifact
    for key in ["model", "hyperparameters", "features_used", "decision_threshold", "business_assumptions", "versions"]:
        assert key in meta
    assert 0.02 <= meta["decision_threshold"] <= 0.95
    assert meta["threshold_plateau"][0] <= meta["decision_threshold"] <= meta["threshold_plateau"][1]
    assert set(meta["features_used"]).isdisjoint(config.DEFAULT_DROP)


def test_scores_have_expected_columns_and_ranges(clean_df, artifact):
    model, meta = artifact
    out = score_customers(clean_df.head(200), model, meta)
    assert len(out) == 200
    for c in ["customerID", "churn_probability", "risk_tier", "expected_net_benefit_usd", "contact_recommended",
              "risk_driver_1", "risk_driver_2", "risk_driver_3", "main_protective_factor"]:
        assert c in out.columns
    assert out["churn_probability"].between(0, 1).all()
    assert set(out["risk_tier"]) <= {"Low", "Medium", "High"}


def test_risk_tier_is_monotone_in_probability(clean_df, artifact):
    model, meta = artifact
    out = score_customers(clean_df.head(1500), model, meta, explain=False)
    rank = {"Low": 0, "Medium": 1, "High": 2}
    s = out.sort_values("churn_probability")
    assert s["risk_tier"].map(rank).is_monotonic_increasing


def test_contact_flag_matches_break_even_rule(clean_df, artifact):
    model, meta = artifact
    a = meta["business_assumptions"]
    out = score_customers(clean_df.head(500), model, meta, explain=False)
    value = clean_df.head(500)["MonthlyCharges"] * a["gross_margin"] * a["horizon_months"]
    break_even = a["offer_cost"] / (a["save_rate"] * value)
    assert ((out["churn_probability"] > break_even + 1e-3) <= out["contact_recommended"]).all()   # clearly above -> contact
    assert not (out["contact_recommended"] & (out["churn_probability"] < break_even - 1e-3)).any() # clearly below -> don't


def test_scoring_is_deterministic(clean_df, artifact):
    model, meta = artifact
    a = score_customers(clean_df.head(100), model, meta)
    b = score_customers(clean_df.head(100), model, meta)
    pd.testing.assert_frame_equal(a, b)


def test_model_ranks_customers_well(clean_df, artifact):
    model, meta = artifact
    p = model.predict_proba(clean_df)[:, 1]
    assert roc_auc_score(clean_df[config.TARGET], p) > 0.83         # sanity check: artifact is not broken


def test_missing_column_raises_and_unseen_category_warns(clean_df, artifact):
    model, meta = artifact
    with pytest.raises(ValueError, match="Contract"):
        score_customers(clean_df.head(5).drop(columns=["Contract"]), model, meta)
    odd = clean_df.head(5).copy(); odd.loc[odd.index[0], "Contract"] = "Weekly"
    assert any("unseen categories" in n for n in validate_input(odd, model))
    with pytest.warns(UserWarning, match="unseen categories"):
        score_customers(odd, model, meta, explain=False)


def test_scoring_works_without_optional_columns(clean_df, artifact):
    model, meta = artifact
    need = model.named_steps["features"].required_columns_
    out = score_customers(clean_df[need].head(20), model, meta)       # no ID, no MonthlyCharges
    assert "churn_probability" in out and "expected_net_benefit_usd" not in out

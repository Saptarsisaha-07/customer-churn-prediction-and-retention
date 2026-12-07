"""SHAP: exact additivity, the linear-model identity, and the per-customer driver text."""
import numpy as np
import pandas as pd
import pytest

from churn_ml import config, explain as ex, models


@pytest.fixture(scope="module")
def fitted(sample_df):
    y = sample_df[config.TARGET]
    return {"logreg": models.make_pipeline("logreg_log_tenure").fit(sample_df, y),
            "xgb": models.make_pipeline("xgboost", {"n_estimators": 60}).fit(sample_df, y)}


@pytest.mark.parametrize("key", ["logreg", "xgb"])
def test_grouped_shap_is_exactly_additive(fitted, sample_df, key):
    g, base, _ = ex.explain_grouped(fitted[key], sample_df.head(300), background=sample_df)
    assert ex.additivity_error(fitted[key], sample_df.head(300), g, base) < 1e-3
    assert list(g.columns) == list(fitted[key].named_steps["features"].get_feature_names_out())


def test_linear_shap_equals_coefficient_times_centred_value(fitted, sample_df):
    pipe = fitted["logreg"]
    g, _, _ = ex.explain_grouped(pipe, sample_df.head(200), background=sample_df)
    Xt = ex.encoded_matrix(pipe, sample_df)
    manual = (Xt.head(200) - Xt.mean()) * pipe.named_steps["model"].coef_[0]
    assert np.allclose(manual.sum(axis=1), g.sum(axis=1), atol=1e-8)


def test_grouping_preserves_total_shap(fitted, sample_df):
    values, _, _ = ex.shap_encoded(fitted["xgb"], sample_df.head(100))
    g, _, _ = ex.explain_grouped(fitted["xgb"], sample_df.head(100))
    assert np.allclose(values.sum(axis=1), g.sum(axis=1))


def test_top_drivers_text_and_empty_slots():
    g = pd.DataFrame({"Contract": [0.9, -0.3], "tenure": [0.5, -0.2], "InternetService": [0.1, -0.1],
                      "Partner": [0.0, -0.05]})
    raw = pd.DataFrame({"Contract": ["Month-to-month", "Two year"], "tenure": [2, 60],
                        "InternetService": ["Fiber optic", "No"], "Partner": ["No", "Yes"]})
    d = ex.top_drivers(g, raw, k=3)
    assert d.loc[0, "risk_driver_1"].startswith("Contract type: Month-to-month (+0.90)")
    assert d.loc[0, "risk_driver_2"].startswith("Tenure: 2 months")
    assert d.loc[1, "risk_driver_1"] == ""                       # no feature raises this customer's risk
    assert d.loc[1, "main_protective_factor"].startswith("Contract type: Two year")

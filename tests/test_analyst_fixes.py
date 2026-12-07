"""Regression tests for each defect found when reviewing the original analyst project."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from churn_analysis import (
    churn_driver_model as cdm,
    kpi_calculations as kpi,
    statistical_tests as st,
)

ROOT = Path(__file__).resolve().parents[1]


# --- defect 1: MonthlyCharges is collinear with the service columns ------------------------------
def test_driver_model_excludes_collinear_price_columns(clean_df):
    x, _ = cdm.build_feature_matrix(clean_df)
    assert "MonthlyCharges" not in x.columns and "TotalCharges" not in x.columns
    assert cdm.compute_vif(x)["vif"].max() < cdm.MAX_ACCEPTABLE_VIF


def test_collinearity_evidence_is_measured_not_asserted(clean_df):
    t = cdm.price_collinearity_check(clean_df).set_index("check")["value"]
    assert t["R^2 of MonthlyCharges explained by the service columns"] > 0.99
    assert t["VIF of MonthlyCharges when included"] > 100
    # excluding it costs nothing in predictive power ...
    assert abs(t["Test ROC-AUC with MonthlyCharges"] - t["Test ROC-AUC without MonthlyCharges"]) < 0.005
    # ... but it distorts the fibre coefficient (the old chart overstated fibre optic's effect)
    assert t["Fibre-optic coefficient with MonthlyCharges"] > t["Fibre-optic coefficient without MonthlyCharges"] + 0.2


def test_vif_function_on_known_cases():
    rng = np.random.default_rng(0)
    a = rng.normal(size=2000)
    x = pd.DataFrame({"a": a, "b": 2 * a + rng.normal(scale=0.05, size=2000), "c": rng.normal(size=2000)})
    v = cdm.compute_vif(x).set_index("feature")["vif"]
    assert v["a"] > 100 and v["b"] > 100 and v["c"] < 1.1


# --- defect 2: the CLV formula implied a 3.8-month lifetime --------------------------------------
def test_clv_replaced_by_observed_metric(clean_df):
    k = kpi.compute_kpis(clean_df)
    assert "clv_estimate_usd" not in k
    assert k["avg_revenue_per_customer_to_date_usd"] == pytest.approx(clean_df["TotalCharges"].mean(), abs=0.01)


def test_retired_clv_formula_contradicted_the_data(clean_df):
    implied_lifetime_months = 1 / clean_df["ChurnFlag"].mean()
    assert implied_lifetime_months < 4 < 30 < clean_df["tenure"].mean()      # 3.8 months vs 32 observed


# --- defect 3: dashboard what-if drifted ~$140 from the README figure ----------------------------
def test_what_if_arithmetic_and_dashboard_payload_agree(clean_df):
    k = kpi.compute_kpis(clean_df)
    exact = len(clean_df) * 0.05 * clean_df.loc[clean_df["Churn"] == "Yes", "MonthlyCharges"].mean() * 12
    assert k["annual_revenue_saved_at_scenario_cut"] == pytest.approx(exact, abs=0.01)
    html = (ROOT / "dashboards" / "web" / "index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA = (\{[\s\S]*?\});\nconst reducedMotion", html).group(1))
    from_dashboard = data["total_customers"] * 0.05 * data["avg_monthly_charge_churned"] * 12     # what the JS computes
    assert from_dashboard == pytest.approx(k["annual_revenue_saved_at_scenario_cut"], abs=0.01)


# --- defect 4: untested features / no multiple-comparison correction -----------------------------
def test_holm_adjustment_known_values():
    assert st.holm_adjust([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert st.holm_adjust([0.5]).tolist() == [0.5]
    assert (st.holm_adjust([0.2, 0.9, 0.001]) <= 1).all()


def test_chi_square_battery_covers_every_modelled_categorical(clean_df):
    res = st.run_chi_square_tests(clean_df)
    for feature in ["gender", "PhoneService", "MultipleLines", "StreamingTV", "StreamingMovies"]:
        assert feature in set(res["feature"])
    assert (res["p_value_holm"] >= res["p_value"] - 1e-15).all()
    # the newly tested features that carry no signal are correctly reported as not significant
    nonsig = set(res.loc[~res["significant_after_holm"], "feature"])
    assert {"gender", "PhoneService"} <= nonsig


# --- terminology: 'lost' (already left) vs 'at risk' (forward-looking) ---------------------------
def test_no_stale_terminology_in_analysis_code():
    for path in list((ROOT / "src" / "churn_analysis").glob("*.py")) + [ROOT / "dashboards" / "web" / "template.html"]:
        text = path.read_text(encoding="utf-8")
        assert "clv_estimate" not in text, path
        assert "Revenue at Risk by" not in text, path

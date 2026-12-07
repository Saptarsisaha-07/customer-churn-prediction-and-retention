"""Feature selection / engineering: whitelist, hand-checked engineered values, column mapping."""
import numpy as np
import pandas as pd
import pytest

from churn_ml import config, models
from churn_ml.features import ENGINEERED, FeatureEngineer, feature_groups, original_feature


def test_lean_feature_set_drops_documented_columns(clean_df):
    fe = FeatureEngineer().fit(clean_df)
    out = fe.transform(clean_df)
    for dropped in config.DEFAULT_DROP:
        assert dropped not in out.columns
    assert out.shape[1] == 15


def test_whitelist_blocks_label_and_id(clean_df):
    out = FeatureEngineer().fit(clean_df).transform(clean_df)
    for forbidden in ["customerID", "Churn", "ChurnFlag", "TenureBucket", "SeniorCitizenLabel"]:
        assert forbidden not in out.columns


def test_missing_required_column_raises_clear_error(clean_df):
    with pytest.raises(ValueError, match="Contract"):
        FeatureEngineer().fit(clean_df.drop(columns=["Contract"]))


def test_engineered_features_hand_checked():
    row = {  # customer A: 3 add-ons incl. both support services, auto-pay, one-year contract, tenure 10
        "OnlineSecurity": "Yes", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "Yes",
        "StreamingTV": "Yes", "StreamingMovies": "No", "PaymentMethod": "Credit card (automatic)",
        "Contract": "One year", "tenure": 10, "MonthlyCharges": 80.0, "TotalCharges": 700.0}
    b = dict(row, OnlineSecurity="No", TechSupport="No", StreamingTV="No", PaymentMethod="Electronic check",
             Contract="Month-to-month", tenure=0, TotalCharges=0.0)   # customer B: nothing, e-check, brand new
    d = pd.DataFrame([row, b])
    assert ENGINEERED["n_addon_services"](d).tolist() == [3, 0]
    assert ENGINEERED["n_protective_services"](d).tolist() == [2, 0]
    assert ENGINEERED["has_support_bundle"](d).tolist() == [1, 0]
    assert ENGINEERED["auto_pay"](d).tolist() == [1, 0]
    assert ENGINEERED["m2m_echeck"](d).tolist() == [0, 1]
    # billing-history charge per month: 700/10 = 70 ; brand-new customer falls back to MonthlyCharges
    assert ENGINEERED["hist_avg_charge"](d).tolist() == [70.0, 80.0]


def test_encoded_column_to_original_feature_mapping():
    originals = ["Contract", "InternetService", "tenure", "StreamingTV", "Partner"]
    assert original_feature("Contract_Two year", originals) == "Contract"
    assert original_feature("InternetService_Fiber optic", originals) == "InternetService"
    assert original_feature("tenure", originals) == "tenure"
    assert original_feature("Partner_Yes", originals) == "Partner"
    with pytest.raises(KeyError):
        original_feature("Mystery_Column", originals)


@pytest.mark.parametrize("name", ["logreg_log_tenure", "xgboost"])
def test_every_encoded_column_maps_to_one_of_the_15_features(sample_df, name):
    pipe = models.make_pipeline(name, {"n_estimators": 20} if name == "xgboost" else None).fit(sample_df, sample_df[config.TARGET])
    groups = feature_groups(pipe)
    assert len(groups) == len(pipe.named_steps["prep"].get_feature_names_out())
    assert set(groups) == set(pipe.named_steps["features"].get_feature_names_out())

"""Leakage guards: the things that would silently inflate a churn model's score."""
import numpy as np
import pandas as pd

from churn_ml import config, diagnostics, models
from churn_ml.evaluation import repeated_cv


def test_predictions_do_not_depend_on_other_rows_in_the_batch(sample_df):
    """No batch statistics (scaling, imputation, encoding) may be recomputed at predict time."""
    y = sample_df[config.TARGET]
    pipe = models.make_pipeline("logreg_log_tenure").fit(sample_df.iloc[:900], y.iloc[:900])
    alone = pipe.predict_proba(sample_df.iloc[900:905])[:, 1]
    in_batch = pipe.predict_proba(sample_df.iloc[900:])[:, 1][:5]
    assert np.allclose(alone, in_batch)


def test_scaler_is_fitted_on_training_rows_only(sample_df):
    train = sample_df.iloc[:700]
    pipe = models.make_pipeline("logreg_log_tenure").fit(train, train[config.TARGET])
    scaler = pipe.named_steps["prep"].named_transformers_["tenure"].named_steps["scale"]
    assert np.isclose(scaler.mean_[0], np.log1p(train["tenure"]).mean())
    assert not np.isclose(scaler.mean_[0], np.log1p(sample_df["tenure"]).mean(), atol=1e-6)


def test_label_shuffle_gives_chance_level_auc(sample_df):
    res = diagnostics.label_shuffle_check(models.make_pipeline("logreg_log_tenure"), sample_df,
                                          sample_df[config.TARGET], n_shuffles=2, seed=1)
    assert res["max_auc_shuffled"] < 0.58


def test_model_input_never_contains_label_or_id(sample_df):
    pipe = models.make_pipeline("logreg_log_tenure").fit(sample_df, sample_df[config.TARGET])
    names = " ".join(pipe.named_steps["prep"].get_feature_names_out())
    for bad in ["Churn", "customerID", "gender", "SeniorCitizen", "TotalCharges", "MonthlyCharges"]:
        assert bad not in names


def test_total_charges_is_redundant_not_leaky(clean_df):
    r = diagnostics.total_charges_vs_tenure(clean_df)
    assert r["corr_total_vs_tenure_x_monthly"] > 0.999
    assert abs(r["ratio_mean_churned"] - r["ratio_mean_retained"]) < 0.01     # same for both classes


def test_no_single_feature_is_suspiciously_predictive(clean_df):
    sfa = diagnostics.single_feature_auc(clean_df)
    assert sfa["oof_auc"].max() < 0.80      # a leaked column would be >0.9


def test_unseen_category_and_missing_values_do_not_crash(sample_df):
    pipe = models.make_pipeline("xgboost", {"n_estimators": 20}).fit(sample_df, sample_df[config.TARGET])
    x = sample_df.head(4).copy()
    x.loc[0, "tenure"] = np.nan
    x.loc[1, "Contract"] = np.nan
    x.loc[2, "Contract"] = "Weekly"
    p = pipe.predict_proba(x)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_hash_split_is_invariant_to_row_order(clean_df):
    from churn_ml.pipeline import split_data
    tr1, te1 = split_data(clean_df)
    shuffled = clean_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    tr2, te2 = split_data(shuffled)
    assert tr1[config.ID_COL].tolist() == tr2[config.ID_COL].tolist()
    assert te1[config.ID_COL].tolist() == te2[config.ID_COL].tolist()
    assert set(tr1[config.ID_COL]).isdisjoint(set(te1[config.ID_COL]))

"""Model factories.  One entry per model family, each with sensible defaults.

Imbalance policy: models are trained UNWEIGHTED.  At 26.5% positives the classes
are only moderately imbalanced; class weights did not improve AUC / PR-AUC but
inflated predicted probabilities (see outputs/ml/tables/class_weight_experiment.csv),
and the business decision below needs honest probabilities.  Imbalance is handled
where it matters -- in the decision threshold.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from . import config
from .features import FeatureEngineer, make_preprocessor

N_JOBS = 1  # raise on a multi-core machine; results are the same up to float noise

# name -> (preprocessing kind, human label)
MODEL_SPECS = {
    "logreg_naive": ("linear", "Logistic regression (naive baseline)"),
    "logreg_log_tenure": ("linear_log_tenure", "Logistic regression (log-tenure baseline)"),
    "random_forest": ("tree", "Random Forest"),
    "xgboost": ("tree", "XGBoost"),
    "lightgbm": ("tree", "LightGBM"),
}
MODEL_LABELS = {k: v[1] for k, v in MODEL_SPECS.items()}
# Names for figures / reports where the model is the *answer* rather than a baseline.
DISPLAY_NAMES = {"logreg_naive": "Logistic regression (naive)", "logreg_log_tenure": "Logistic regression with log-tenure",
                 "random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
TUNABLE = ["logreg_log_tenure", "random_forest", "xgboost", "lightgbm"]


def make_estimator(name: str, **params):
    seed = config.RANDOM_STATE
    if name in ("logreg_naive", "logreg_log_tenure"):
        base = dict(C=1.0, max_iter=5000)
        return LogisticRegression(**{**base, **params})
    if name == "random_forest":
        base = dict(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                    n_jobs=N_JOBS, random_state=seed)
        return RandomForestClassifier(**{**base, **params})
    if name == "xgboost":
        base = dict(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
                    colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                    tree_method="hist", eval_metric="logloss", n_jobs=N_JOBS,
                    random_state=seed, verbosity=0)
        return XGBClassifier(**{**base, **params})
    if name == "lightgbm":
        base = dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    n_jobs=N_JOBS, random_state=seed, verbose=-1)
        return LGBMClassifier(**{**base, **params})
    raise ValueError(f"unknown model: {name!r}")


def make_pipeline(name: str, params: dict | None = None, drop=tuple(config.DEFAULT_DROP),
                  add=()) -> Pipeline:
    kind = MODEL_SPECS[name][0]
    return Pipeline([
        ("features", FeatureEngineer(drop=drop, add=add)),
        ("prep", make_preprocessor(kind)),
        ("model", make_estimator(name, **(params or {}))),
    ])

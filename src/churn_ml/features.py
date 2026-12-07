"""Leakage-safe feature selection / engineering and preprocessing.

Design rules
------------
* ``FeatureEngineer`` selects model inputs from a WHITELIST (``RAW_MODEL_COLUMNS``),
  so ``customerID``, ``Churn`` / ``ChurnFlag`` or any other stray column can never
  reach the model, even if the caller passes the full table.
* Every engineered feature is row-level (a function of that customer's own columns
  only).  Anything that needs a statistic of the dataset -- imputation values,
  scaling, one-hot categories -- is learned inside the sklearn Pipeline, i.e. on
  training folds only.
* Engineered features are OPT-IN.  The CV ablation (outputs/ml/tables/feature_ablation.csv)
  shows none of them beats the lean set beyond noise, so the final model ships lean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies"]
PROTECTIVE_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
_CAT_SET = frozenset(config.CATEGORICAL_COLUMNS)

# --- candidate engineered features (row-level only) -------------------------
ENGINEERED = {
    "n_addon_services": lambda d: (d[ADDON_COLS] == "Yes").sum(axis=1),
    "n_protective_services": lambda d: (d[PROTECTIVE_COLS] == "Yes").sum(axis=1),
    "has_support_bundle": lambda d: ((d["TechSupport"] == "Yes") & (d["OnlineSecurity"] == "Yes")).astype(int),
    "auto_pay": lambda d: d["PaymentMethod"].str.contains("automatic").astype(int),
    "m2m_echeck": lambda d: ((d["Contract"] == "Month-to-month") & (d["PaymentMethod"] == "Electronic check")).astype(int),
    # billing-history "charge per month": average amount billed per month of tenure
    "hist_avg_charge": lambda d: np.where(d["tenure"] > 0, d["TotalCharges"] / d["tenure"].replace(0, np.nan), d["MonthlyCharges"]),
}


# raw columns each engineered feature reads (so callers only have to supply what is used)
ENGINEERED_REQUIRES = {
    "n_addon_services": ADDON_COLS,
    "n_protective_services": PROTECTIVE_COLS,
    "has_support_bundle": ["TechSupport", "OnlineSecurity"],
    "auto_pay": ["PaymentMethod"],
    "m2m_echeck": ["Contract", "PaymentMethod"],
    "hist_avg_charge": ["tenure", "TotalCharges", "MonthlyCharges"],
}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Whitelist selection + optional engineered columns.

    Parameters
    ----------
    drop : columns removed from the raw model columns (default = the documented drops).
    add  : names from ``ENGINEERED`` to append.
    """

    def __init__(self, drop=tuple(config.DEFAULT_DROP), add=()):
        self.drop = drop
        self.add = add

    def fit(self, X: pd.DataFrame, y=None):
        unknown = [a for a in self.add if a not in ENGINEERED]
        if unknown:
            raise ValueError(f"Unknown engineered features: {unknown}")
        self.categorical_ = [c for c in config.CATEGORICAL_COLUMNS if c not in self.drop]
        self.numeric_ = [c for c in config.NUMERIC_COLUMNS if c not in self.drop]
        self.engineered_ = list(self.add)
        needed = self.categorical_ + self.numeric_ + [c for a in self.engineered_ for c in ENGINEERED_REQUIRES[a]]
        self.required_columns_ = list(dict.fromkeys(needed))   # de-duplicated, ordered
        self._check_columns(X)
        return self

    def _check_columns(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.required_columns_ if c not in X.columns]
        if missing:
            raise ValueError(f"Input is missing required columns: {missing}")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_columns(X)
        out = X[self.categorical_ + self.numeric_].copy()
        for name in self.engineered_:
            out[name] = ENGINEERED[name](X).astype(float)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.categorical_ + self.numeric_ + self.engineered_, dtype=object)


# --- column selectors (module-level so pipelines stay picklable) ---------------
def _categorical_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c in _CAT_SET]


def _numeric_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in _CAT_SET]


def _numeric_cols_excl_tenure(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in _CAT_SET and c != "tenure"]


def _tenure_col(X: pd.DataFrame) -> list[str]:
    return ["tenure"] if "tenure" in X.columns else []


def _cat_branch() -> Pipeline:
    # most-frequent imputation (fitted on training data only), then one-hot.
    # drop="if_binary": Yes/No columns become one 0/1 column; unseen categories at
    # serving time become all-zeros instead of crashing.
    return Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])


def _num_branch(scale: bool) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def make_preprocessor(kind: str) -> ColumnTransformer:
    """Model-family specific preprocessing.

    kind:
      'tree'              impute + one-hot categoricals; numerics imputed, not scaled
      'linear'            impute + one-hot + standardised numerics
      'linear_log_tenure' as 'linear' but tenure -> log1p -> standardise.  Churn hazard is
                          front-loaded (it falls steeply in the first months), which a
                          straight-line tenure term cannot express; this is what makes the
                          logistic baseline fair.
    """
    if kind == "tree":
        return ColumnTransformer(
            [("cat", _cat_branch(), _categorical_cols), ("num", _num_branch(scale=False), _numeric_cols)],
            verbose_feature_names_out=False,
        )
    if kind == "linear":
        return ColumnTransformer(
            [("cat", _cat_branch(), _categorical_cols), ("num", _num_branch(scale=True), _numeric_cols)],
            verbose_feature_names_out=False,
        )
    if kind == "linear_log_tenure":
        log_tenure = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
        return ColumnTransformer(
            [("cat", _cat_branch(), _categorical_cols),
             ("tenure", log_tenure, _tenure_col),
             ("num", _num_branch(scale=True), _numeric_cols_excl_tenure)],
            verbose_feature_names_out=False,
        )
    raise ValueError(f"unknown preprocessing kind: {kind!r}")


def original_feature(encoded_name: str, originals) -> str:
    """Map an encoded column ('Contract_Two year') back to its source feature ('Contract')."""
    if encoded_name in originals:
        return encoded_name
    matches = [o for o in originals if encoded_name.startswith(o + "_")]
    if not matches:
        raise KeyError(f"cannot map encoded column {encoded_name!r} to an original feature")
    return max(matches, key=len)


def feature_groups(pipeline: Pipeline) -> list[str]:
    """For every column the model sees, the original feature it came from."""
    originals = list(pipeline.named_steps["features"].get_feature_names_out())
    names = pipeline.named_steps["prep"].get_feature_names_out()
    return [original_feature(n, originals) for n in names]

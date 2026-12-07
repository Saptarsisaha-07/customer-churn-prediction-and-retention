"""SHAP explanations: global importance, grouped-by-feature importance, and the
top-3 churn drivers for every individual customer.

Why GROUPED SHAP?  One-hot encoding splits a feature like Contract into several
columns, and correlated columns (e.g. fibre vs no-internet vs the add-ons) share
credit between them.  Summing SHAP values over the columns that come from the same
original feature gives one number per business concept ("Contract type"), which is
both what stakeholders ask about and robust to how the feature was encoded.
Values are in log-odds of churn: positive = pushes toward churn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from . import config
from .features import feature_groups


def encoded_matrix(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Run everything before the final estimator; returns a named DataFrame."""
    Xt = pipeline[:-1].transform(X)
    cols = pipeline.named_steps["prep"].get_feature_names_out()
    return pd.DataFrame(np.asarray(Xt, dtype=float), columns=cols, index=X.index)


def _as_2d(sv, n_features: int) -> np.ndarray:
    """Normalise the different shapes SHAP returns across model types to (n, f) for class 1."""
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., -1]
    assert sv.shape[1] == n_features, sv.shape
    return sv


def shap_encoded(pipeline: Pipeline, X: pd.DataFrame, background: pd.DataFrame | None = None):
    """SHAP values on the encoded matrix.  Returns (values [n, f], base_value, Xt)."""
    model = pipeline.named_steps["model"]
    Xt = encoded_matrix(pipeline, X)
    if isinstance(model, LogisticRegression):
        bg = encoded_matrix(pipeline, background if background is not None else X).to_numpy()
        # Independent masker with max_samples=len(bg): SHAP's default quietly subsamples the
        # background to 100 rows, which would make LR explanations depend on a random draw.
        explainer = shap.LinearExplainer(model, shap.maskers.Independent(bg, max_samples=len(bg)))
        values = _as_2d(explainer.shap_values(Xt.to_numpy()), Xt.shape[1])
        base = float(np.ravel(explainer.expected_value)[-1])
    else:
        explainer = shap.TreeExplainer(model)
        values = _as_2d(explainer.shap_values(Xt), Xt.shape[1])
        base = float(np.ravel(explainer.expected_value)[-1])
    return values, base, Xt


def group_shap(values: np.ndarray, groups: list[str], order: list[str]) -> pd.DataFrame:
    """Sum SHAP values over the encoded columns that share an original feature."""
    df = pd.DataFrame(values)
    df.columns = groups
    return df.T.groupby(level=0, sort=False).sum().T[order]


def explain_grouped(pipeline: Pipeline, X: pd.DataFrame, background: pd.DataFrame | None = None):
    """Grouped SHAP for rows of X.  Returns (group_df [n, original features], base_value, encoded SHAP)."""
    values, base, _ = shap_encoded(pipeline, X, background)
    order = list(pipeline.named_steps["features"].get_feature_names_out())
    return group_shap(values, feature_groups(pipeline), order).set_index(X.index), base, values


def additivity_error(pipeline: Pipeline, X: pd.DataFrame, group_df: pd.DataFrame, base: float) -> float:
    """base + sum(SHAP) must reproduce the model output.  Max abs error.

    Units: log-odds for logistic regression / XGBoost / LightGBM; probability for Random
    Forest (SHAP's tree explainer averages leaf probabilities)."""
    p = np.clip(pipeline.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
    target = p if type(pipeline.named_steps["model"]).__name__ == "RandomForestClassifier" \
        else np.log(p / (1 - p))
    return float(np.abs(base + group_df.sum(axis=1).to_numpy() - target).max())


def global_importance(group_df: pd.DataFrame) -> pd.DataFrame:
    imp = group_df.abs().mean().sort_values(ascending=False)
    out = imp.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    out["share_of_total"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    out["label"] = out["feature"].map(lambda f: config.FEATURE_LABELS.get(f, f))
    return out


def _display_value(feature: str, value) -> str:
    if feature == "SeniorCitizen":
        return "Yes" if int(value) == 1 else "No"
    if feature == "tenure":
        n = int(value)
        return f"{n} month" if n == 1 else f"{n} months"
    if feature == "InternetService" and str(value) == "No":
        return "No internet"
    return str(value)


def top_drivers(group_df: pd.DataFrame, X_raw: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """For every customer: the k features pushing churn risk UP the most (the 'why is this
    customer at risk' answer) and the single biggest protective feature."""
    feats = list(group_df.columns)
    vals = group_df.to_numpy()
    rows = []
    for i in range(len(group_df)):
        order = np.argsort(-vals[i])
        row = {}
        for j in range(k):
            f = feats[order[j]]; v = vals[i, order[j]]
            if v > 0:
                row[f"risk_driver_{j+1}"] = f"{config.FEATURE_LABELS.get(f, f)}: {_display_value(f, X_raw.iloc[i][f])} (+{v:.2f})"
            else:
                row[f"risk_driver_{j+1}"] = ""
        p = int(np.argmin(vals[i])); f = feats[p]
        row["main_protective_factor"] = (
            f"{config.FEATURE_LABELS.get(f, f)}: {_display_value(f, X_raw.iloc[i][f])} ({vals[i, p]:.2f})"
            if vals[i, p] < 0 else "")
        rows.append(row)
    return pd.DataFrame(rows, index=group_df.index)


def cross_fit_explanations(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, n_splits: int = 5,
                           seed: int = config.EVAL_CV_SEED):
    """Out-of-fold probability AND out-of-fold grouped SHAP for every customer.

    Each customer is scored by a model that never saw them, and explained by that same
    model -- so the call list is not flattered by in-sample fitting."""
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    prob = pd.Series(np.nan, index=X.index)
    parts, bases = [], []
    for tr, va in skf.split(X, y):
        model = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
        prob.iloc[va] = model.predict_proba(X.iloc[va])[:, 1]
        g, base, _ = explain_grouped(model, X.iloc[va], background=X.iloc[tr])
        parts.append(g); bases.append(base)
    return prob, pd.concat(parts).loc[X.index], float(np.mean(bases))

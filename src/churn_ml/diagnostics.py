"""Leakage, collinearity and data-quality checks.

The project brief asks to "check for leakage (for example total charges vs tenure)".
Each check below returns plain numbers so the README can quote them and the tests
can assert on them -- nothing here is a hand-written verdict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config
from .evaluation import repeated_cv


def total_charges_vs_tenure(df: pd.DataFrame) -> dict:
    """Is TotalCharges a leaky/derived column?  It is ~ tenure x MonthlyCharges (redundant),
    and the ratio is the same for churners and non-churners (so it carries no label info)."""
    m = df["tenure"] > 0
    implied = df.loc[m, "tenure"] * df.loc[m, "MonthlyCharges"]
    ratio = df.loc[m, "TotalCharges"] / implied
    by = ratio.groupby(df.loc[m, config.TARGET]).mean()
    return {"corr_total_vs_tenure_x_monthly": float(df.loc[m, "TotalCharges"].corr(implied)),
            "ratio_mean_churned": float(by.loc[1]), "ratio_mean_retained": float(by.loc[0]),
            "ratio_sd": float(ratio.std())}


def single_feature_auc(df: pd.DataFrame, features=None, seed: int = 0) -> pd.DataFrame:
    """Out-of-fold ROC-AUC of each raw feature ALONE.  A leaked column shows up as an AUC
    far above what any honest single feature can reach (here the best is ~0.74)."""
    features = features or config.RAW_MODEL_COLUMNS
    y = df[config.TARGET]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows = []
    for f in features:
        cat = f in config.CATEGORICAL_COLUMNS
        pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), [f])]) if cat \
            else ColumnTransformer([("n", "passthrough", [f])])
        pipe = Pipeline([("p", pre), ("m", LogisticRegression(max_iter=2000))])
        p = cross_val_predict(pipe, df[[f]], y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, p)
        rows.append({"feature": f, "oof_auc": max(auc, 1 - auc)})
    return pd.DataFrame(rows).sort_values("oof_auc", ascending=False).reset_index(drop=True)


def label_shuffle_check(pipeline, X: pd.DataFrame, y: pd.Series, n_shuffles: int = 3, seed: int = 0) -> dict:
    """Permute the labels: a leak-free pipeline must score ~0.5 AUC.  Anything clearly above
    means information about the label is reaching the model through the preprocessing."""
    rng = np.random.default_rng(seed)
    aucs = []
    for i in range(n_shuffles):
        y_perm = pd.Series(rng.permutation(np.asarray(y)), index=y.index)
        _, folds = repeated_cv(pipeline, X, y_perm, n_splits=5, n_repeats=1, seed=seed + i)
        aucs.append(float(folds["roc_auc"].mean()))
    return {"mean_auc_shuffled": float(np.mean(aucs)), "max_auc_shuffled": float(np.max(aucs)),
            "n_shuffles": n_shuffles}


def duplicate_feature_rows(df: pd.DataFrame) -> dict:
    """Customers sharing identical features (could straddle CV folds and flatter the score)."""
    feats = df[config.RAW_MODEL_COLUMNS]
    dup = feats.duplicated(keep=False)
    grp = feats[dup].assign(y=df.loc[dup, config.TARGET]).groupby(config.RAW_MODEL_COLUMNS)["y"].nunique()
    return {"n_rows_in_duplicate_groups": int(dup.sum()),
            "share_of_rows": float(dup.mean()),
            "n_groups_with_conflicting_labels": int((grp > 1).sum())}

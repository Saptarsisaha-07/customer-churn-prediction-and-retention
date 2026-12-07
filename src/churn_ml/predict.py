"""Score customers with the saved model.

    from churn_ml.predict import load_model, score_customers
    model, meta = load_model()
    scored = score_customers(customers_df, model, meta)

Input: the CLEANED customer schema (see data_cleaning.py).  Only the columns the model
uses are required (``model.named_steps['features'].required_columns_``); extras such as
customerID are ignored (and carried through to the output).  Missing values are imputed and
unseen categories are treated as 'no information' -- both are reported as warnings, never
silently.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config, explain as ex
from .business import BusinessAssumptions


def load_model(models_dir: Path = config.MODELS_DIR):
    models_dir = Path(models_dir)
    model = joblib.load(models_dir / "churn_model.joblib")
    meta = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    return model, meta


def validate_input(df: pd.DataFrame, model) -> list[str]:
    """Raise on missing columns; return human-readable notes for data-quality issues."""
    feats = model.named_steps["features"]
    missing = [c for c in feats.required_columns_ if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    notes: list[str] = []
    nan_counts = df[feats.required_columns_].isna().sum()
    for col, n in nan_counts[nan_counts > 0].items():
        notes.append(f"{col}: {n} missing value(s) imputed with the training median / most frequent value")
    prep = model.named_steps["prep"]
    cat_cols = {name: cols for name, _, cols in prep.transformers_}["cat"]      # resolved column names
    onehot = prep.named_transformers_["cat"].named_steps["onehot"]
    for col, known in zip(cat_cols, onehot.categories_):
        unseen = set(df[col].dropna().unique()) - set(known)
        if unseen:
            notes.append(f"{col}: unseen categories {sorted(unseen)} treated as 'no information'")
    return notes


def _risk_tier(p: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(p >= max(0.5, threshold), "High", np.where(p >= threshold, "Medium", "Low"))


def score_customers(df: pd.DataFrame, model=None, meta: dict | None = None,
                    assumptions: BusinessAssumptions | None = None, explain: bool = True,
                    models_dir: Path = config.MODELS_DIR) -> pd.DataFrame:
    """Churn probability, risk tier, expected retention value and the top-3 risk drivers."""
    if model is None or meta is None:
        model, meta = load_model(models_dir)
    for note in validate_input(df, model):
        warnings.warn(note, stacklevel=2)
    a = assumptions or BusinessAssumptions(**meta["business_assumptions"])
    p = model.predict_proba(df)[:, 1]
    out = pd.DataFrame(index=df.index)
    if config.ID_COL in df.columns:
        out[config.ID_COL] = df[config.ID_COL]
    out["churn_probability"] = np.round(p, 4)
    out["risk_tier"] = _risk_tier(p, meta["decision_threshold"])
    out["above_decision_threshold"] = p >= meta["decision_threshold"]
    if "MonthlyCharges" in df.columns:
        value = a.customer_value(df["MonthlyCharges"])
        exp_nb = p * a.save_rate * value - a.offer_cost
        out["customer_value_usd"] = np.round(value, 2)
        out["expected_net_benefit_usd"] = np.round(exp_nb, 2)
        out["contact_recommended"] = exp_nb > 0
    if explain:
        bg_path = Path(models_dir) / "shap_background.csv"
        background = pd.read_csv(bg_path) if bg_path.exists() else df
        groups, _, _ = ex.explain_grouped(model, df, background=background)
        out = out.join(ex.top_drivers(groups, df))
    return out

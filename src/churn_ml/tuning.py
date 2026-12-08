"""Optuna hyper-parameter search (TPE sampler), cached to disk so re-runs are instant.

Objective = mean PR-AUC (average precision) over repeated stratified 5-fold CV on the
TRAINING split only.  PR-AUC is the primary metric because the business problem is a
precision/recall trade-off on the minority class; ROC-AUC is reported alongside.
The tuning CV seeds differ from the evaluation seeds (config.TUNING_CV_SEED vs
EVAL_CV_SEED), so the CV scores we report are not inflated by the search.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import optuna
import pandas as pd

from . import config
from .evaluation import repeated_cv
from .models import make_pipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)

DEFAULT_TRIALS = {"logreg_log_tenure": 25, "random_forest": 12, "xgboost": 50, "lightgbm": 50}
DEFAULT_REPEATS = {"logreg_log_tenure": 3, "random_forest": 1, "xgboost": 2, "lightgbm": 2}


def suggest_params(trial: optuna.Trial, name: str) -> dict:
    if name == "logreg_log_tenure":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
    if name == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 150, 350, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 14),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 40),
                "max_features": trial.suggest_float("max_features", 0.2, 0.6)}
    if name == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0)}
    if name == "lightgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 32),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0)}
    raise ValueError(f"no search space for {name!r}")


def _cache_key(name: str, X: pd.DataFrame, y: pd.Series, n_trials: int, n_repeats: int) -> str:
    id_src = X[config.ID_COL] if config.ID_COL in X.columns else X.index
    payload = json.dumps({"m": name, "n": len(y), "pos": int(y.sum()), "cols": list(X.columns),
                          "trials": n_trials, "rep": n_repeats, "seed": config.TUNING_CV_SEED,
                          "rs": config.RANDOM_STATE, "drop": sorted(config.DEFAULT_DROP),
                          "idsum": int(pd.util.hash_pandas_object(id_src, index=False).sum() % 10**9)})
    return hashlib.md5(payload.encode()).hexdigest()[:12]


def tune_model(name: str, X: pd.DataFrame, y: pd.Series, n_trials: int | None = None,
               n_repeats: int | None = None, cache_dir: Path = config.ML_CACHE,
               force: bool = False, verbose: bool = True) -> dict:
    """Returns {'best_params', 'best_value', 'trials' (DataFrame), 'cache_key', ...}."""
    n_trials = n_trials or DEFAULT_TRIALS[name]
    n_repeats = n_repeats or DEFAULT_REPEATS[name]
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(name, X, y, n_trials, n_repeats)
    meta_path, trials_path = cache_dir / f"tuning_{name}.json", cache_dir / f"tuning_{name}_trials.csv"
    if meta_path.exists() and trials_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("cache_key") == key:
            meta["trials"] = pd.read_csv(trials_path)
            meta["from_cache"] = True
            return meta

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, name)
        _, folds = repeated_cv(make_pipeline(name, params), X, y, n_splits=config.CV_FOLDS,
                               n_repeats=n_repeats, seed=config.TUNING_CV_SEED)
        return float(folds["pr_auc"].mean())

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE, n_startup_trials=min(10, n_trials // 3))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    trials = study.trials_dataframe(attrs=("number", "value", "params", "duration")).rename(columns={"value": "cv_pr_auc"})
    trials["duration"] = trials["duration"].dt.total_seconds().round(2)
    trials["best_so_far"] = trials["cv_pr_auc"].cummax()
    meta = {"model": name, "best_params": study.best_params, "best_value": float(study.best_value),
            "n_trials": n_trials, "n_repeats": n_repeats, "cache_key": key,
            "total_seconds": float(trials["duration"].sum()), "from_cache": False}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    trials.to_csv(trials_path, index=False)
    meta["trials"] = trials
    if verbose:
        print(f"  tuned {name}: best CV PR-AUC {study.best_value:.4f} in {n_trials} trials ({meta['total_seconds']:.0f}s)")
    return meta

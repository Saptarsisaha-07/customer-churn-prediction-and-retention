"""The pre-declared model-selection rule, tested on synthetic fold tables."""
import numpy as np
import pandas as pd

from churn_ml.pipeline import select_final_model

BASE = "logreg_log_tenure"


def _folds(values):
    return pd.DataFrame({"pr_auc": values})


def test_baseline_wins_when_it_has_the_best_score():
    r = select_final_model({BASE: _folds([0.70] * 15), "xgboost": _folds([0.66] * 15),
                            "lightgbm": _folds([0.65] * 15), "random_forest": _folds([0.64] * 15)})
    assert r["final"] == BASE and r["challenger"] == "xgboost"


def test_challenger_must_beat_baseline_by_more_than_one_paired_se():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.02, 15)
    base = 0.670 + noise
    tiny = 0.671 + noise + rng.normal(0, 0.01, 15)            # +0.001 on average, paired SE ~0.003
    r = select_final_model({BASE: _folds(base), "xgboost": _folds(tiny),
                            "lightgbm": _folds(base - 0.01), "random_forest": _folds(base - 0.01)})
    assert r["final"] == BASE and "parsimony" in r["rationale"]


def test_clear_winner_is_selected():
    rng = np.random.default_rng(1)
    base = 0.670 + rng.normal(0, 0.02, 15)
    r = select_final_model({BASE: _folds(base), "xgboost": _folds(base + 0.03 + rng.normal(0, 0.003, 15)),
                            "lightgbm": _folds(base - 0.01), "random_forest": _folds(base - 0.01)})
    assert r["final"] == "xgboost" and r["mode"] == "rule"


def test_manual_override_is_recorded():
    base = _folds([0.70] * 15)
    r = select_final_model({BASE: base, "xgboost": _folds([0.66] * 15), "lightgbm": _folds([0.65] * 15),
                            "random_forest": _folds([0.64] * 15)}, override="xgboost")
    assert r["final"] == "xgboost" and r["mode"] == "override" and "OVERRIDE" in r["rationale"]
    assert r["challenger"] == "lightgbm"                       # best OTHER tree model

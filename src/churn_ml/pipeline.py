"""End-to-end ML pipeline:  python run_ml.py   (add --quick for a fast smoke run).

Protocol (decided BEFORE looking at any test-set number)
--------------------------------------------------------
1. Hold out a deterministic customerID-hash 20% test set.  Nothing below uses it to choose anything; it is only used for reporting (step 9).
2. Leakage / collinearity diagnostics and a feature ablation, on the training split only.
3. Baselines first (naive + fair logistic regression), then Random Forest, XGBoost, LightGBM.
4. Tune with Optuna (CV seeds differ from the reporting seeds).
5. Select the final model with a PRE-DECLARED rule (see ``select_final_model``).
6. Choose the decision threshold from out-of-fold predictions + the business cost matrix.
7. Report on the held-out test set (bootstrap CIs) and compare against simple rules.
8. SHAP explanations, per-customer top-3 drivers, out-of-fold scoring of every customer.
9. Refit on all data and save the model + metadata.

Every number the README / business summary quotes is written to outputs/ml/metrics.json.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import optuna
import pandas as pd
import shap
import sklearn
import xgboost
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LinearRegression

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from churn_analysis import data_cleaning  # noqa: E402  (analysis-phase module, reused)
from churn_analysis.churn_driver_model import SERVICE_COLUMNS, compute_vif  # noqa: E402

from . import business as biz  # noqa: E402
from . import config, diagnostics as dg, evaluation as ev, explain as ex, plots, sql_features, tuning  # noqa: E402
from .features import ENGINEERED  # noqa: E402
from .models import MODEL_LABELS, MODEL_SPECS, TUNABLE, make_pipeline  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
ENG5 = ("n_addon_services", "n_protective_services", "has_support_bundle", "auto_pay", "m2m_echeck")


# ------------------------------------------------------------------- helpers
def _section(title: str) -> None:
    print("\n" + "=" * 76 + f"\n[{time.time() - T0:6.0f}s] {title}\n" + "=" * 76, flush=True)


def _log(msg: str) -> None:
    print(f"  {msg}", flush=True)


def _save_table(df: pd.DataFrame, name: str) -> None:
    config.ML_TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.ML_TABLES / name, index=False, float_format="%.6g")


def _f(x, nd=6):
    # 6 decimals: documents format these to 3-4 d.p., so rounding here to fewer digits would
    # double-round (e.g. a CI bound printed as 0.826 in the log but 0.827 in the README).
    return None if x is None else round(float(x), nd)


def _cv_row(model: str, stage: str, folds: pd.DataFrame) -> dict:
    return {"model": model, "stage": stage, **{k: _f(v, 6) for k, v in ev.summarise_folds(folds).items()}}


# ----------------------------------------------------------------- step 0/1
def load_data() -> pd.DataFrame:
    if not config.CLEAN_CSV.exists():
        data_cleaning.run()
    df_clean = pd.read_csv(config.CLEAN_CSV)
    table = sql_features.get_model_table(df_clean)
    ref = df_clean[table.columns].sort_values("customerID").reset_index(drop=True)
    assert ref.astype(str).equals(table.astype(str)), "SQL JOIN result differs from the cleaned flat file"
    return table


def _hash_is_test(customer_id: str, seed: int = config.RANDOM_STATE, test_size: float = config.TEST_SIZE) -> bool:
    """Deterministic per-customer split membership invariant to row order and dataset edits."""
    digest = hashlib.sha256(f"{seed}:{customer_id}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") / (1 << 64)) < test_size


def split_data(df: pd.DataFrame):
    is_test = df[config.ID_COL].astype(str).map(lambda cid: _hash_is_test(cid)).to_numpy()
    train = df.loc[~is_test].sort_values(config.ID_COL).reset_index(drop=True)
    test = df.loc[is_test].sort_values(config.ID_COL).reset_index(drop=True)
    assign = pd.concat([train[[config.ID_COL]].assign(split="train"), test[[config.ID_COL]].assign(split="test")])
    _save_table(assign, "split_assignment.csv")
    return train, test


# --------------------------------------------------------------------- step 2
def run_diagnostics(train: pd.DataFrame, quick: bool) -> dict:
    y = train[config.TARGET]
    tc = dg.total_charges_vs_tenure(train)
    sfa = dg.single_feature_auc(train)
    shuffle = dg.label_shuffle_check(make_pipeline("logreg_log_tenure"), train, y, n_shuffles=2 if quick else 3)
    dup = dg.duplicate_feature_rows(train)
    svc = pd.get_dummies(train[SERVICE_COLUMNS], drop_first=True).astype(int)
    r2 = LinearRegression().fit(svc, train["MonthlyCharges"]).score(svc, train["MonthlyCharges"])
    cats = [c for c in config.CATEGORICAL_COLUMNS if c != "gender"]
    x_with = pd.concat([train[["SeniorCitizen", "tenure", "MonthlyCharges"]],
                        pd.get_dummies(train[cats], drop_first=True).astype(int)], axis=1)
    vif_mc = float(compute_vif(x_with).set_index("feature").loc["MonthlyCharges", "vif"])
    ct = pd.crosstab(train["gender"], y)
    gender_p = float(stats.chi2_contingency(ct)[1])
    best = sfa.iloc[0]
    rows = [
        ("corr(TotalCharges, tenure x MonthlyCharges)", tc["corr_total_vs_tenure_x_monthly"], "redundant (collinear) -> dropped; not a leak"),
        ("TotalCharges / (tenure x MonthlyCharges): churned", tc["ratio_mean_churned"], "same as retained -> carries no label information"),
        ("TotalCharges / (tenure x MonthlyCharges): retained", tc["ratio_mean_retained"], ""),
        (f"Best single-feature out-of-fold AUC ({best['feature']})", best["oof_auc"], "PASS: far below the >0.9 a leaked column would show" if best["oof_auc"] < 0.85 else "INVESTIGATE: possible leak"),
        ("Mean AUC with shuffled labels (should be ~0.5)", shuffle["mean_auc_shuffled"], "PASS: no label information leaks through preprocessing" if shuffle["max_auc_shuffled"] < 0.55 else "INVESTIGATE"),
        ("Rows in duplicate-feature groups", dup["n_rows_in_duplicate_groups"], f"{dup['share_of_rows']:.1%} of rows; negligible effect on CV"),
        ("R^2 of MonthlyCharges explained by service columns", r2, "a price list -> dropped (adds no information)"),
        ("VIF of MonthlyCharges when included", vif_mc, "severe collinearity (rule of thumb: >10)"),
        ("gender vs churn: chi-square p-value (training split)", gender_p, "no association -> dropped (also a protected attribute)"),
    ]
    _save_table(pd.DataFrame(rows, columns=["check", "result", "verdict"]), "diagnostics.csv")
    _save_table(sfa, "single_feature_auc.csv")
    return {"corr_total_vs_tenure_x_monthly": tc["corr_total_vs_tenure_x_monthly"],
            "ratio_churned": tc["ratio_mean_churned"], "ratio_retained": tc["ratio_mean_retained"],
            "best_single_feature": best["feature"], "best_single_feature_auc": float(best["oof_auc"]),
            "shuffled_label_auc": shuffle["mean_auc_shuffled"], "duplicate_rows": dup["n_rows_in_duplicate_groups"],
            "duplicate_share": dup["share_of_rows"], "r2_price_from_services": float(r2),
            "vif_monthly_charges": vif_mc, "gender_p_value": gender_p}


# --------------------------------------------------------------------- step 3
def run_ablation(train: pd.DataFrame, quick: bool) -> pd.DataFrame:
    y = train[config.TARGET]
    drop_d = ("gender", "TotalCharges", "MonthlyCharges")
    drop_final = tuple(config.DEFAULT_DROP)            # = drop_d + SeniorCitizen
    sets = [
        ("A. all raw columns", dict(drop=(), add=())),
        ("B. A minus gender", dict(drop=("gender",), add=())),
        ("C. B minus TotalCharges", dict(drop=("gender", "TotalCharges"), add=())),
        ("D. C minus MonthlyCharges", dict(drop=drop_d, add=())),
        ("E. C + 5 engineered features", dict(drop=("gender", "TotalCharges"), add=ENG5)),
        ("F. D + 5 engineered features", dict(drop=drop_d, add=ENG5)),
        ("G. C + engineered + billing-history charge/month", dict(drop=("gender", "TotalCharges"), add=ENG5 + ("hist_avg_charge",))),
        ("H. D minus SeniorCitizen  [chosen: 'lean']", dict(drop=drop_final, add=())),
    ]
    rows = []
    for label, kw in sets:
        for model in ("logreg_log_tenure", "xgboost"):
            _, folds = ev.repeated_cv(make_pipeline(model, **kw), train, y, 5, 1 if quick else 2, config.EVAL_CV_SEED)
            n_feat = len(make_pipeline(model, **kw).named_steps["features"].fit(train).get_feature_names_out())
            rows.append({"feature_set": label, "model": MODEL_LABELS[model], "n_features": n_feat,
                         "pr_auc_mean": folds["pr_auc"].mean(), "pr_auc_sd": folds["pr_auc"].std(ddof=1),
                         "roc_auc_mean": folds["roc_auc"].mean(), "roc_auc_sd": folds["roc_auc"].std(ddof=1)})
    out = pd.DataFrame(rows)
    out["within_1sd_of_best"] = False
    for m, g in out.groupby("model"):
        best = g.loc[g["pr_auc_mean"].idxmax()]
        out.loc[g.index, "within_1sd_of_best"] = g["pr_auc_mean"] >= best["pr_auc_mean"] - best["pr_auc_sd"]
    chosen = out[out["feature_set"].str.startswith("H.")]
    if not chosen["within_1sd_of_best"].all():
        warnings.warn("Lean feature set is NOT within 1 SD of the best set; revisit the feature decision.")
    _save_table(out.round(5), "feature_ablation.csv")
    return out


def run_class_weight_experiment(train: pd.DataFrame, quick: bool) -> pd.DataFrame:
    y = train[config.TARGET]; spw = float((y == 0).sum() / (y == 1).sum())
    configs = [("logreg_log_tenure", "none", {}), ("logreg_log_tenure", "balanced", {"class_weight": "balanced"}),
               ("xgboost", "none", {}), ("xgboost", "scale_pos_weight = neg/pos", {"scale_pos_weight": spw})]
    rows = []
    for model, label, params in configs:
        oof, folds = ev.repeated_cv(make_pipeline(model, params), train, y, 5, 1 if quick else 2, config.EVAL_CV_SEED)
        s = ev.summarise_folds(folds)
        rows.append({"model": MODEL_LABELS[model], "class_weighting": label, "roc_auc": s["roc_auc_mean"],
                     "pr_auc": s["pr_auc_mean"], "brier": s["brier_mean"], "log_loss": s["log_loss_mean"],
                     "mean_predicted_probability": float(oof.mean()), "observed_prevalence": float(y.mean()),
                     "ece": float(np.mean([ev.expected_calibration_error(y, o) for o in oof]))})
    out = pd.DataFrame(rows)
    _save_table(out.round(5), "class_weight_experiment.csv")
    return out


# --------------------------------------------------------------- steps 4 to 6
def select_final_model(tuned_folds: dict, baseline: str = "logreg_log_tenure", override: str | None = None) -> dict:
    """PRE-DECLARED rule.  Primary metric = mean PR-AUC over repeated CV (fresh seeds).
    Take the best tuned model; if it beats the tuned log-tenure logistic baseline by less than
    ONE paired standard error, prefer the simpler, better-calibrated logistic model."""
    means = {m: float(f["pr_auc"].mean()) for m, f in tuned_folds.items()}
    best = max(means, key=means.get)
    rows = []
    for m, f in tuned_folds.items():
        c = ev.paired_fold_comparison(f, tuned_folds[baseline], "pr_auc")
        rows.append({"model": MODEL_LABELS[m], "mean_pr_auc": means[m], "vs_baseline_mean_diff": c["mean_diff"],
                     "paired_se": c["paired_se"], "folds_better_than_baseline": f"{c['folds_a_better']}/{c['n_folds']}"})
    table = pd.DataFrame(rows)
    if best == baseline:
        final, why = baseline, "the tuned log-tenure logistic regression has the highest CV PR-AUC"
    else:
        c = ev.paired_fold_comparison(tuned_folds[best], tuned_folds[baseline], "pr_auc")
        if c["mean_diff"] < c["paired_se"]:
            final = baseline
            why = (f"{MODEL_LABELS[best]} scored highest, but only +{c['mean_diff']:.4f} PR-AUC over the logistic baseline "
                   f"(< 1 paired SE = {c['paired_se']:.4f}); parsimony rule selects the simpler, better-calibrated model")
        else:
            final = best
            why = (f"{MODEL_LABELS[best]} beats the logistic baseline by {c['mean_diff']:.4f} PR-AUC "
                   f"(> 1 paired SE = {c['paired_se']:.4f}) and wins on {c['folds_a_better']}/{c['n_folds']} folds")
    mode = "rule"
    if override:
        if override not in tuned_folds:
            raise ValueError(f"--final-model must be one of {list(tuned_folds)}")
        why = (f"MANUAL OVERRIDE to {MODEL_LABELS[override]}. (The pre-declared rule had selected "
               f"{MODEL_LABELS[final]}: {why}.)")
        final, mode = override, "override"
    trees = {m: v for m, v in means.items() if m in ("random_forest", "xgboost", "lightgbm")}
    challenger = max((m for m in trees if m != final), key=trees.get)
    return {"final": final, "challenger": challenger, "rationale": why, "table": table, "means": means, "mode": mode}


def calibration_check(final: str, params: dict, train: pd.DataFrame, oof_final: np.ndarray) -> pd.DataFrame:
    y = train[config.TARGET]
    rows = [{"variant": "as trained (raw probabilities)",
             "brier": float(np.mean([ev.score_all(y, o)["brier"] for o in oof_final])),
             "log_loss": float(np.mean([ev.score_all(y, o)["log_loss"] for o in oof_final])),
             "ece": float(np.mean([ev.expected_calibration_error(y, o) for o in oof_final]))}]
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(make_pipeline(final, params), method=method, cv=5)
        oof, _ = ev.repeated_cv(cal, train, y, 5, 1, config.EVAL_CV_SEED)
        s = ev.score_all(y, oof[0])
        rows.append({"variant": f"+ {method} calibration", "brier": s["brier"], "log_loss": s["log_loss"],
                     "ece": ev.expected_calibration_error(y, oof[0])})
    out = pd.DataFrame(rows)
    _save_table(out.round(5), "calibration_check.csv")
    return out


def group_check(test: pd.DataFrame, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """Flag rate / recall / precision / false-positive rate by customer group at the chosen threshold.
    `gender` is NOT a model input; it is checked anyway because a retention-offer model should not
    flag one group much more often than another for reasons unrelated to churn.  Subgroups are small
    (a few hundred customers), so treat differences as indicative only."""
    rows = []
    labels = {"gender": {}, "SeniorCitizen": {0: "Not senior", 1: "Senior citizen"}}
    for col, names in labels.items():
        for val, g in test.groupby(col):
            r = ev.threshold_report(g[config.TARGET].to_numpy(), p[g.index.to_numpy()], threshold)
            rows.append({"attribute": col, "group": names.get(val, val), "n": len(g),
                         "churn_rate": float(g[config.TARGET].mean()), "flagged_share": r["share_contacted"],
                         "recall": r["recall"], "precision": r["precision"], "false_positive_rate": r["false_positive_rate"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run
def run(quick: bool = False, force_tuning: bool = False, final_model: str | None = None,
        assumptions: biz.BusinessAssumptions = biz.DEFAULT_ASSUMPTIONS) -> dict:
    n_boot = 300 if quick else 2000
    reps = 1 if quick else 3
    for d in (config.ML_TABLES, config.ML_FIGURES, config.ML_CACHE, config.MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"quick_mode": quick, "assumptions": assumptions.as_dict()}

    _section("[0/12] Data: cleaned file -> SQL warehouse -> JOIN -> modelling table")
    df = load_data()
    y_all = df[config.TARGET]
    train, test = split_data(df)
    ytr, yte = train[config.TARGET], test[config.TARGET]
    metrics["data"] = {"n_customers": len(df), "n_churned": int(y_all.sum()), "prevalence": _f(y_all.mean(), 5),
                       "n_train": len(train), "n_test": len(test), "test_prevalence": _f(yte.mean(), 5)}
    _log(f"{len(df):,} customers | prevalence {y_all.mean():.1%} | train {len(train):,} / held-out test {len(test):,}")
    plots.plot_tenure_shape(df); plots.plot_price_collinearity(df)

    _section("[1/12] Leakage + collinearity diagnostics (training split only)")
    metrics["diagnostics"] = {k: (_f(v, 5) if isinstance(v, float) else v) for k, v in run_diagnostics(train, quick).items()}
    _log(f"corr(TotalCharges, tenure x charge) = {metrics['diagnostics']['corr_total_vs_tenure_x_monthly']}; "
         f"best single-feature AUC = {metrics['diagnostics']['best_single_feature_auc']} ({metrics['diagnostics']['best_single_feature']}); "
         f"shuffled-label AUC = {metrics['diagnostics']['shuffled_label_auc']}")

    _section("[2/12] Feature ablation (does feature engineering help?)")
    abl = run_ablation(train, quick)
    metrics["ablation"] = abl.round(5).to_dict("records")
    _log(abl[["feature_set", "model", "pr_auc_mean", "pr_auc_sd"]].round(4).to_string(index=False))

    _section("[3/12] Class weights vs honest probabilities")
    cw = run_class_weight_experiment(train, quick)
    metrics["class_weights"] = cw.round(5).to_dict("records")
    _log(cw[["model", "class_weighting", "pr_auc", "brier", "mean_predicted_probability"]].round(4).to_string(index=False))

    _section("[4/12] Baselines + default-parameter models (repeated 5-fold CV)")
    default_folds, default_oof, comp_rows = {}, {}, []
    for name in MODEL_SPECS:
        oof, folds = ev.repeated_cv(make_pipeline(name), train, ytr, config.CV_FOLDS, reps, config.EVAL_CV_SEED)
        default_folds[name], default_oof[name] = folds, oof
        comp_rows.append(_cv_row(name, "default", folds))
        _log(f"{MODEL_LABELS[name]:42s} PR-AUC {folds['pr_auc'].mean():.4f} +/- {folds['pr_auc'].std():.4f} | ROC-AUC {folds['roc_auc'].mean():.4f}")

    _section("[5/12] Hyper-parameter tuning (Optuna, training split only)")
    best_params, tuned_trials, tune_rows = {}, {}, []
    quick_trials = {"logreg_log_tenure": 6, "random_forest": 4, "xgboost": 8, "lightgbm": 8}
    for name in TUNABLE:
        r = tuning.tune_model(name, train, ytr, n_trials=quick_trials[name] if quick else None,
                              n_repeats=1 if quick else None, force=force_tuning or quick,
                              cache_dir=config.ML_CACHE / "quick" if quick else config.ML_CACHE)
        best_params[name] = r["best_params"]; tuned_trials[name] = r["trials"]
        tune_rows.append({"model": MODEL_LABELS[name], "n_trials": r["n_trials"], "best_cv_pr_auc": r["best_value"],
                          "search_seconds": r["total_seconds"], "best_params": json.dumps(r["best_params"], sort_keys=True)})
        if r.get("from_cache"):
            _log(f"{name}: loaded cached search (best CV PR-AUC {r['best_value']:.4f})")
    _save_table(pd.DataFrame(tune_rows), "tuning_summary.csv")
    (config.ML_TABLES / "best_params.json").write_text(json.dumps(best_params, indent=2, sort_keys=True), encoding="utf-8")
    plots.plot_optuna_history(tuned_trials)
    metrics["tuning"] = {k: {"params": v, "n_trials": int(len(tuned_trials[k]))} for k, v in best_params.items()}

    _section("[6/12] Re-evaluate tuned models on FRESH CV folds + pre-declared selection rule")
    tuned_folds, tuned_oof = {}, {}
    for name in TUNABLE:
        oof, folds = ev.repeated_cv(make_pipeline(name, best_params[name]), train, ytr, config.CV_FOLDS, reps, config.EVAL_CV_SEED)
        tuned_folds[name], tuned_oof[name] = folds, oof
        comp_rows.append(_cv_row(name, "tuned", folds))
        _log(f"{MODEL_LABELS[name]:42s} PR-AUC {folds['pr_auc'].mean():.4f} +/- {folds['pr_auc'].std():.4f} | ROC-AUC {folds['roc_auc'].mean():.4f}")
    comp = pd.DataFrame(comp_rows)
    _save_table(comp, "cv_model_comparison.csv")
    plots.plot_model_comparison(comp)
    sel = select_final_model(tuned_folds, override=final_model)
    _save_table(sel["table"].round(5), "model_selection.csv")
    final, challenger = sel["final"], sel["challenger"]
    final_params = best_params[final]
    _log(f"FINAL MODEL: {MODEL_LABELS[final]}  --  {sel['rationale']}")
    _log(f"Challenger (best tree model): {MODEL_LABELS[challenger]}")
    naive_vs_strong = ev.paired_fold_comparison(default_folds["logreg_log_tenure"], default_folds["logreg_naive"], "pr_auc")
    metrics["cv"] = {"table": comp.to_dict("records"), "final": final, "challenger": challenger,
                     "selection_rationale": sel["rationale"], "selection_mode": sel["mode"], "selection_table": sel["table"].round(5).to_dict("records"),
                     "log_tenure_vs_naive_logreg_pr_auc_gain": _f(naive_vs_strong["mean_diff"], 5),
                     "log_tenure_vs_naive_folds_better": f"{naive_vs_strong['folds_a_better']}/{naive_vs_strong['n_folds']}"}

    _section("[7/12] Calibration check of the final model")
    cal = calibration_check(final, final_params, train, tuned_oof[final])
    raw_ece = float(cal.iloc[0]["ece"])
    metrics["calibration"] = {"rows": cal.round(5).to_dict("records"), "raw_ece": _f(raw_ece, 5),
                              "needs_calibration": bool(raw_ece > 0.03)}
    _log(cal.round(4).to_string(index=False))
    if raw_ece > 0.03:
        warnings.warn(f"Final model ECE {raw_ece:.3f} > 0.03: probabilities are mis-calibrated; "
                      "expected-value figures should be treated with caution.")

    _section("[8/12] Business threshold from OUT-OF-FOLD predictions + cost matrix")
    a = assumptions
    value_tr = a.customer_value(train["MonthlyCharges"])
    curve = biz.mean_curve(ytr, tuned_oof[final], value_tr, a)
    choice = biz.choose_threshold(curve)
    t = choice["threshold"]
    _save_table(curve.round(5), "threshold_curve_oof.csv")
    plots.plot_threshold(curve, choice, a)
    plots.plot_calibration(ytr, {m: tuned_oof[m][0] for m in TUNABLE})
    d05 = curve.iloc[(curve["threshold"] - 0.5).abs().argmin()]
    metrics["threshold"] = {**{k: _f(v, 4) if isinstance(v, float) else v for k, v in choice.items()},
                            "break_even_prob_avg_churner_value": _f(biz.break_even_probability(
                                a.customer_value(train.loc[ytr == 1, "MonthlyCharges"].mean()), a), 4),
                            "oof_precision_at_threshold": _f(curve.loc[curve["threshold"] == t, "precision"].iloc[0], 4),
                            "oof_recall_at_threshold": _f(curve.loc[curve["threshold"] == t, "recall"].iloc[0], 4),
                            "oof_net_benefit_per_1000_at_0.50": _f(d05["net_benefit_per_1000"], 1)}
    _log(f"chosen threshold {t:.2f} (plateau {choice['plateau_low']:.2f}-{choice['plateau_high']:.2f}); "
         f"OOF net benefit ${choice['net_benefit_per_1000_raw']:,.0f} per 1,000 vs ${d05['net_benefit_per_1000']:,.0f} at the default 0.50")

    _section("[9/12] Held-out test set: reporting only (all models fitted on train only)")
    fitted, p_test = {}, {}
    for name in MODEL_SPECS:
        fitted[name] = make_pipeline(name, best_params.get(name, {})).fit(train, ytr)
        p_test[name] = fitted[name].predict_proba(test)[:, 1]
    pf = p_test[final]
    value_te = a.customer_value(test["MonthlyCharges"])
    auc_pt, auc_lo, auc_hi = ev.bootstrap_ci(yte, pf, ev.METRICS["roc_auc"], n_boot, 1)
    ap_pt, ap_lo, ap_hi = ev.bootstrap_ci(yte, pf, ev.METRICS["pr_auc"], n_boot, 2)
    br_pt, br_lo, br_hi = ev.bootstrap_ci(yte, pf, ev.METRICS["brier"], n_boot, 3)
    rep = ev.threshold_report(yte, pf, t)
    prec_ci = ev.bootstrap_ci(yte, pf, lambda yy, pp: ev.threshold_report(yy, pp, t)["precision"], n_boot, 4)
    rec_ci = ev.bootstrap_ci(yte, pf, lambda yy, pp: ev.threshold_report(yy, pp, t)["recall"], n_boot, 5)
    f1_ci = ev.bootstrap_ci(yte, pf, lambda yy, pp: ev.threshold_report(yy, pp, t)["f1"], n_boot, 6)
    rep05 = ev.threshold_report(yte, pf, 0.5)
    rap = {str(k): ev.recall_at_precision(yte, pf, k) for k in (0.5, 0.6, 0.7)}
    test_rows = []
    for name in MODEL_SPECS:
        s = ev.score_all(yte, p_test[name])
        test_rows.append({"model": MODEL_LABELS[name] + (" [final]" if name == final else ""), **{k: _f(v, 5) for k, v in s.items()}})
    _save_table(pd.DataFrame(test_rows), "test_metrics_all_models.csv")
    paired = {}
    for other in dict.fromkeys(["logreg_naive", "logreg_log_tenure", challenger]):
        if other == final:
            continue
        paired[other] = {"roc_auc": ev.paired_bootstrap_diff(yte, pf, p_test[other], ev.METRICS["roc_auc"], n_boot, 7),
                         "pr_auc": ev.paired_bootstrap_diff(yte, pf, p_test[other], ev.METRICS["pr_auc"], n_boot, 8)}
    _save_table(pd.DataFrame([{"final_vs": MODEL_LABELS[o], "metric": m, **{k: _f(v, 5) for k, v in d.items()}}
                              for o, ms in paired.items() for m, d in ms.items()]), "test_paired_bootstrap.csv")
    plots.plot_roc_pr(yte, p_test, highlight=final)
    metrics["test"] = {
        "roc_auc": [_f(auc_pt), _f(auc_lo), _f(auc_hi)], "pr_auc": [_f(ap_pt), _f(ap_lo), _f(ap_hi)],
        "brier": [_f(br_pt, 5), _f(br_lo, 5), _f(br_hi, 5)],
        "at_threshold": {"threshold": t, "precision": [_f(v) for v in prec_ci], "recall": [_f(v) for v in rec_ci],
                         "f1": [_f(v) for v in f1_ci], "n_contacted": rep["n_contacted"],
                         "share_contacted": _f(rep["share_contacted"]), "accuracy": _f(rep["accuracy"]),
                         "majority_class_accuracy": _f(1 - yte.mean()), "tp": rep["tp"], "fp": rep["fp"], "fn": rep["fn"], "tn": rep["tn"]},
        "at_default_0.50": {"precision": _f(rep05["precision"]), "recall": _f(rep05["recall"]), "f1": _f(rep05["f1"]),
                            "accuracy": _f(rep05["accuracy"]),
                            "n_contacted": rep05["n_contacted"]},
        "recall_at_precision": {k: {kk: _f(vv) for kk, vv in v.items()} for k, v in rap.items()},
        "all_models": test_rows, "paired_vs": {o: {m: {k: _f(v, 5) for k, v in d.items()} for m, d in ms.items()} for o, ms in paired.items()}}
    _log(f"ROC-AUC {auc_pt:.3f} [{auc_lo:.3f}, {auc_hi:.3f}] | PR-AUC {ap_pt:.3f} [{ap_lo:.3f}, {ap_hi:.3f}] | Brier {br_pt:.4f}")
    _log(f"@threshold {t:.2f}: precision {prec_ci[0]:.1%} [{prec_ci[1]:.1%}, {prec_ci[2]:.1%}], recall {rec_ci[0]:.1%} [{rec_ci[1]:.1%}, {rec_ci[2]:.1%}], "
         f"F1 {f1_ci[0]:.3f}; contacting {rep['share_contacted']:.0%} of customers")
    for o, ms in paired.items():
        d = ms["pr_auc"]; _log(f"final minus {MODEL_LABELS[o]}: dPR-AUC {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]")

    strat = biz.strategy_comparison(test, yte, pf, a, t)
    mask_model = pf >= t
    _, nb_lo, nb_hi = biz.bootstrap_net_benefit(yte, value_te, mask_model, a, n_boot, 11)
    # ONE source of truth for the point estimate (the strategy table); the bootstrap supplies only the CI.
    # (Two float computations of the same number can straddle a rounding boundary and print $1 apart.)
    nb_pt = float(strat.loc[strat["strategy"].str.startswith("Model @ cost-optimal"), "net_benefit_per_1000"].iloc[0])
    strat["net_benefit_ci_low"] = np.nan; strat["net_benefit_ci_high"] = np.nan
    cmp_rows = []
    masks = {r: m for r, m in zip(strat["strategy"], [
        np.zeros(len(test), bool), np.ones(len(test), bool), (test["Contract"] == "Month-to-month").to_numpy(),
        ((test["Contract"] == "Month-to-month") & (test["PaymentMethod"] == "Electronic check")).to_numpy(),
        ((test["Contract"] == "Month-to-month") & (test["tenure"] <= 12)).to_numpy(), pf >= 0.5, mask_model,
        biz.value_aware_mask(pf, value_te, a), (yte == 1).to_numpy()])}
    for i, r in strat.iterrows():
        _, lo, hi = biz.bootstrap_net_benefit(yte, value_te, masks[r["strategy"]], a, n_boot, 12 + i)
        strat.loc[i, ["net_benefit_ci_low", "net_benefit_ci_high"]] = [lo, hi]
    model_key = [s for s in masks if s.startswith("Model @ cost-optimal")][0]
    for s, m in masks.items():
        if s.startswith(("Rule", "Contact everyone", "Model @ default", "Do nothing")):
            d = biz.paired_bootstrap_net_benefit_diff(yte, value_te, mask_model, m, a, n_boot, 31)
            cmp_rows.append({"model_minus": s, **{k: _f(v, 3) for k, v in d.items()}})
    va_key = "Model, value-aware (per-customer break-even)"
    va_vs_global = biz.paired_bootstrap_net_benefit_diff(yte, value_te, masks[va_key], mask_model, a, n_boot, 32)
    _save_table(pd.DataFrame([{"comparison": "value-aware policy minus single global threshold",
                               **{k: _f(v, 3) for k, v in va_vs_global.items()}}]), "value_aware_vs_global_threshold.csv")
    _save_table(strat.round(4), "strategy_comparison_test.csv")
    _save_table(pd.DataFrame(cmp_rows), "strategy_paired_bootstrap.csv")
    plots.plot_strategies(strat)
    scale = len(df) / len(test)
    metrics["business_test"] = {
        "net_benefit_per_1000": [_f(nb_pt, 3), _f(nb_lo, 3), _f(nb_hi, 3)],
        "net_benefit_test_set": _f(nb_pt * len(test) / 1000, 0),
        "net_benefit_full_base_scaled": _f(nb_pt * len(df) / 1000, 0),
        "strategies": strat.round(4).to_dict("records"), "model_vs": cmp_rows,
        "value_aware_minus_global": {k: _f(v, 3) for k, v in va_vs_global.items()},
        "oracle_net_benefit_per_1000": _f(strat.loc[strat["strategy"].str.startswith("Oracle"), "net_benefit_per_1000"].iloc[0], 1),
        "scale_factor_to_full_base": _f(scale, 3)}
    _log(strat[["strategy", "n_contacted", "net_benefit_per_1000", "pct_of_oracle"]].round(3).to_string(index=False))
    _log(f"MODEL net benefit ${nb_pt:,.0f} per 1,000 customers [95% CI ${nb_lo:,.0f}, ${nb_hi:,.0f}]")

    grp = group_check(test, pf, t)
    _save_table(grp.round(4), "group_check_test.csv")
    metrics["group_check"] = grp.round(4).to_dict("records")
    _log("subgroup check at the chosen threshold:\n" + grp.round(3).to_string(index=False))

    _section("[10/12] Sensitivity to the assumptions the data cannot supply")
    grid = biz.sensitivity_grid(ytr, tuned_oof[final], train["MonthlyCharges"], a)
    be = biz.breakeven_save_rate(ytr, tuned_oof[final], train["MonthlyCharges"], a)
    _save_table(grid.round(4), "sensitivity_grid.csv")
    plots.plot_sensitivity(grid, a)
    metrics["sensitivity"] = {"breakeven_save_rate": _f(be, 4), "optimal_threshold_min": _f(grid["optimal_threshold"].min(), 3),
                              "optimal_threshold_max": _f(grid["optimal_threshold"].max(), 3),
                              "share_profitable_cells": _f(grid["profitable"].mean(), 3),
                              "net_benefit_per_1000_min": _f(grid["net_benefit_per_1000"].min(), 0),
                              "net_benefit_per_1000_max": _f(grid["net_benefit_per_1000"].max(), 0)}
    _log(f"break-even save rate {be:.1%}; optimal threshold ranges {grid['optimal_threshold'].min():.2f}-{grid['optimal_threshold'].max():.2f} across the grid")

    _section("[11/12] Explainability (SHAP) on the hold-out customers")
    g_te, base_te, enc_te = ex.explain_grouped(fitted[final], test, background=train)
    add_err = ex.additivity_error(fitted[final], test, g_te, base_te)
    assert add_err < 1e-3, f"SHAP additivity violated: {add_err}"
    imp = ex.global_importance(g_te)
    _save_table(imp.round(5), "shap_importance_test.csv")
    plots.plot_shap_importance(imp)
    _, _, Xt_te = ex.shap_encoded(fitted[final], test, background=train)
    plots.plot_shap_beeswarm(enc_te, Xt_te)
    plots.plot_shap_dependence_tenure(g_te, test, interactions=final != "logreg_log_tenure")
    order = np.argsort(pf)
    picks = {"Highest-risk customer": int(order[-1]), "Customer near the threshold": int(np.argmin(np.abs(pf - t))),
             "Lowest-risk customer": int(order[0])}
    plots.plot_customer_explanations(g_te, test, pf, picks)
    agree = {}
    if challenger != final:
        g_ch, _, _ = ex.explain_grouped(fitted[challenger], test, background=train)
        imp_ch = ex.global_importance(g_ch)
        mrg = imp[["feature", "label", "mean_abs_shap"]].merge(imp_ch[["feature", "mean_abs_shap"]], on="feature", suffixes=("_final", "_challenger"))
        rho = float(stats.spearmanr(mrg["mean_abs_shap_final"], mrg["mean_abs_shap_challenger"])[0])
        top5 = len(set(imp.head(5)["feature"]) & set(imp_ch.head(5)["feature"]))
        _save_table(mrg.round(5), "shap_agreement_final_vs_challenger.csv")
        agree = {"challenger": challenger, "spearman": _f(rho, 4), "top5_overlap": top5}
        _log(f"driver agreement with {MODEL_LABELS[challenger]}: Spearman {rho:.3f}, top-5 overlap {top5}/5")
    metrics["shap"] = {"additivity_error": add_err, "top_features": imp.head(8)[["feature", "label", "share_of_total"]].round(4).to_dict("records"),
                       "agreement": agree, "example_customers": {k: {"row": v, "p": _f(pf[v], 3)} for k, v in picks.items()}}
    _log("top drivers: " + ", ".join(f"{r.label} ({r.share_of_total:.0%})" for r in imp.head(5).itertuples()))

    _section("[12/12] Out-of-fold scores + top-3 drivers for EVERY customer; save the model")
    p_oof, g_all, _ = ex.cross_fit_explanations(make_pipeline(final, final_params), df, y_all)
    drivers = ex.top_drivers(g_all, df)
    value_all = a.customer_value(df["MonthlyCharges"])
    exp_nb = p_oof.to_numpy() * a.save_rate * value_all - a.offer_cost
    scores = pd.DataFrame({
        "customerID": df[config.ID_COL], "currently_active": (y_all == 0).to_numpy(),
        "contract": df["Contract"], "tenure_months": df["tenure"], "monthly_charges": df["MonthlyCharges"],
        "churn_probability": p_oof.round(4).to_numpy(),
        "risk_tier": np.where(p_oof >= max(0.5, t), "High", np.where(p_oof >= t, "Medium", "Low")),
        "customer_value_usd": value_all.round(2), "expected_net_benefit_usd": exp_nb.round(2),
        "above_global_threshold": (p_oof >= t).to_numpy(), "contact_recommended": exp_nb > 0}).join(drivers.reset_index(drop=True))
    _save_table(scores, "customer_risk_scores.csv")
    call = scores[scores["currently_active"] & scores["contact_recommended"]].sort_values("expected_net_benefit_usd", ascending=False)
    _save_table(call, "retention_call_list.csv")
    metrics["scoring"] = {"n_scored": len(scores), "active_customers": int(scores["currently_active"].sum()),
                          "call_list_size": len(call), "call_list_expected_net_benefit": _f(call["expected_net_benefit_usd"].sum(), 0),
                          "call_list_monthly_revenue": _f(call["monthly_charges"].sum(), 0),
                          "oof_roc_auc_all_customers": _f(ev.score_all(y_all, p_oof)["roc_auc"]),
                          "mean_probability_active": _f(scores.loc[scores["currently_active"], "churn_probability"].mean()),
                          "cross_fit_vs_test_importance_spearman": _f(stats.spearmanr(
                              ex.global_importance(g_all).set_index("feature")["mean_abs_shap"].reindex(imp["feature"]), imp["mean_abs_shap"])[0], 4)}
    _log(f"call list: {len(call):,} active customers worth contacting; expected net benefit ${call['expected_net_benefit_usd'].sum():,.0f}")

    final_model = make_pipeline(final, final_params).fit(df, y_all)
    joblib.dump(final_model, config.MODELS_DIR / "churn_model.joblib")
    used = list(final_model.named_steps["features"].required_columns_)
    df[used].sample(n=min(1000, len(df)), random_state=config.RANDOM_STATE).to_csv(config.MODELS_DIR / "shap_background.csv", index=False)
    data_md5 = pd.util.hash_pandas_object(df, index=False).sum()
    meta = {"model": final, "model_label": MODEL_LABELS[final], "hyperparameters": final_params,
            "features_used": list(final_model.named_steps["features"].get_feature_names_out()),
            "features_dropped": config.DEFAULT_DROP, "decision_threshold": t,
            "threshold_plateau": [choice["plateau_low"], choice["plateau_high"]],
            "business_assumptions": a.as_dict(), "trained_on_rows": len(df), "data_hash": int(data_md5),
            "refit_note": "Reported metrics come from the train/test protocol; this artifact is the same pipeline "
                          "refit on all rows.", "test_metrics": {"roc_auc": metrics["test"]["roc_auc"], "pr_auc": metrics["test"]["pr_auc"]},
            "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                         "lightgbm": lightgbm.__version__, "shap": shap.__version__, "optuna": optuna.__version__,
                         "pandas": pd.__version__, "numpy": np.__version__}}
    (config.MODELS_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    metrics["model_artifact"] = {"features_used": meta["features_used"], "n_features_used": len(meta["features_used"]),
                                 "hyperparameters": final_params, "versions": meta["versions"]}
    metrics["runtime_seconds"] = round(time.time() - T0, 1)
    (config.ML_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    _section(f"Done in {time.time() - T0:.0f}s -> outputs/ml/ and models/")
    return metrics

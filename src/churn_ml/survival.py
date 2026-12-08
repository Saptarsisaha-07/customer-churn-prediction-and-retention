"""Survival analysis (Kaplan-Meier, log-rank, Cox PH) and synthetic retention-pilot uplift benchmark.

Note on scientific honesty
------------------------
1. Survival analysis (Kaplan-Meier & Cox PH) uses the OBSERVED ``tenure`` and ``ChurnFlag`` columns.
   Because IBM Telco is a cross-sectional snapshot with no follow-up dates, ``tenure`` is treated as
   observed duration to churn (ChurnFlag=1) or right-censoring (ChurnFlag=0).
2. The randomised retention pilot & uplift model is explicitly a SYNTHETIC SIMULATION built to
   demonstrate how an A/B pilot (the recommended next step) would estimate heterogeneous treatment
   effects (CATE) rather than assuming a uniform 25% save rate.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import business as biz, config


# ------------------------------------------------------------ Kaplan-Meier + RMST
def kaplan_meier(durations, events) -> pd.DataFrame:
    """Product-limit survival curve S(t) with Greenwood SE and 95% CI."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    times = np.sort(np.unique(t[t > 0]))
    s = 1.0
    greenwood_sum = 0.0
    rows = [{"time": 0.0, "at_risk": int(len(t)), "events": 0, "survival": 1.0, "se": 0.0, "ci_low": 1.0, "ci_high": 1.0}]
    for tj in times:
        n_j = int((t >= tj).sum())
        d_j = int(((t == tj) & (e == 1)).sum())
        if d_j > 0 and n_j > 0:
            s *= (1.0 - d_j / n_j)
            if n_j > d_j:
                greenwood_sum += d_j / (n_j * (n_j - d_j))
        se = s * np.sqrt(greenwood_sum)
        rows.append({
            "time": float(tj),
            "at_risk": n_j,
            "events": d_j,
            "survival": float(s),
            "se": float(se),
            "ci_low": float(max(0.0, s - 1.96 * se)),
            "ci_high": float(min(1.0, s + 1.96 * se)),
        })
    return pd.DataFrame(rows)


def rmst(km: pd.DataFrame, horizon: float) -> float:
    """Restricted mean survival time: integral_0^horizon S(t) dt."""
    sub = km[km["time"] <= horizon]
    times = np.append(sub["time"].to_numpy(), horizon)
    surv = sub["survival"].to_numpy()
    return float(np.sum(np.diff(times) * surv))


def conditional_expected_months(km: pd.DataFrame, t0: float, horizon: float) -> float:
    """Expected active months over (t0, t0 + horizon] conditioned on survival to t0."""
    times = km["time"].to_numpy()
    surv = km["survival"].to_numpy()
    idx0 = np.searchsorted(times, t0, side="right") - 1
    s0 = max(float(surv[max(idx0, 0)]), 1e-6)
    grid = np.unique(np.concatenate([[t0], times[(times > t0) & (times < t0 + horizon)], [t0 + horizon]]))
    area = 0.0
    for a, b in zip(grid[:-1], grid[1:]):
        ia = max(np.searchsorted(times, a, side="right") - 1, 0)
        area += (b - a) * float(surv[ia])
    return float(min(horizon, area / s0))


def logrank_test(durations, events, groups) -> dict:
    """K-group log-rank test comparing survival curves across groups."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    g = np.asarray(groups)
    levels = list(np.unique(g))
    k = len(levels)
    obs = np.zeros(k)
    exp = np.zeros(k)
    cov = np.zeros((k, k))
    event_times = np.sort(np.unique(t[(e == 1) & (t > 0)]))
    for tj in event_times:
        n_j = (t >= tj).sum()
        d_j = ((t == tj) & (e == 1)).sum()
        if n_j <= 1 or d_j == 0:
            continue
        n_g = np.array([((t >= tj) & (g == lv)).sum() for lv in levels], dtype=float)
        d_g = np.array([((t == tj) & (e == 1) & (g == lv)).sum() for lv in levels], dtype=float)
        e_g = d_j * (n_g / n_j)
        obs += d_g
        exp += e_g
        factor = (n_j - d_j) / (n_j - 1) * d_j
        cov += factor * (np.diag(n_g / n_j) - np.outer(n_g / n_j, n_g / n_j))
    diff = (obs - exp)[:-1]
    v = cov[:-1, :-1]
    stat = float(diff @ np.linalg.pinv(v) @ diff)
    p_val = float(stats.chi2.sf(stat, df=max(k - 1, 1)))
    return {"chi2": stat, "df": k - 1, "p_value": p_val}


# ------------------------------------------------------------ Cox PH (Breslow)
COX_FEATURES = [
    "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]


def format_p_value(p: float) -> str:
    """Human-readable p-value formatting that avoids 0.00e+00 underflow."""
    if p < 1e-300:
        return "< 1e-300"
    if p < 0.001:
        return f"= {p:.2e}"
    return f"= {p:.4f}"


def _encode_cox(df: pd.DataFrame, enc: OneHotEncoder | None = None, scaler: StandardScaler | None = None, scale: bool = False):
    if enc is None:
        enc = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
        x = enc.fit_transform(df[COX_FEATURES])
        if scale:
            scaler = StandardScaler()
            x = scaler.fit_transform(x)
    else:
        x = enc.transform(df[COX_FEATURES])
        if scale and scaler is not None:
            x = scaler.transform(x)
    short_col = lambda c: c.replace("InternetService", "Internet").replace("PaymentMethod", "Pay")
    names, refs = [], []
    for col, cats in zip(COX_FEATURES, enc.categories_):
        ref_cat = str(cats[0])
        sc = short_col(col)
        for cat in cats[1:]:
            names.append(f"{sc}: {cat}")
            refs.append(f"{sc}: {ref_cat}")
    return x, names, refs, enc, scaler


def concordance_index(durations, events, risk_scores) -> float:
    """Harrell's C-index (higher risk score => shorter survival)."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    r = np.asarray(risk_scores, dtype=float)
    concordant = 0.0
    permissible = 0.0
    for i in np.where(e == 1)[0]:
        longer = t > t[i]
        permissible += longer.sum()
        concordant += (r[i] > r[longer]).sum() + 0.5 * (r[i] == r[longer]).sum()
    return float(concordant / permissible) if permissible > 0 else 0.5


def fit_cox_ph(train_df: pd.DataFrame, test_df: pd.DataFrame | None = None, l2: float = 1e-2) -> dict:
    """L2-regularized Cox PH (Breslow ties) on unscaled 0/1 one-hot indicators (category vs reference)."""
    x_tr, names, refs, enc, _ = _encode_cox(train_df, scale=False)
    t_tr = train_df["tenure"].to_numpy(dtype=float)
    e_tr = train_df["ChurnFlag"].to_numpy(dtype=int)

    # Sort descending by tenure for O(N) cumulative risk-set sums
    order = np.argsort(-t_tr, kind="mergesort")
    x_s, t_s, e_s = x_tr[order], t_tr[order], e_tr[order]
    event_mask = (e_s == 1) & (t_s > 0)
    unique_t, first_idx, counts = np.unique(t_s[event_mask], return_index=True, return_counts=True)
    # Map each unique event time to the last index in descending t_s with t >= unique_t
    risk_end = np.array([np.searchsorted(-t_s, -ut, side="right") for ut in unique_t])
    event_sum_x = np.array([x_s[event_mask & (t_s == ut)].sum(axis=0) for ut in unique_t])

    def neg_loglik_and_grad(beta: np.ndarray):
        eta = np.clip(x_s @ beta, -20.0, 20.0)
        exp_eta = np.exp(eta)
        cum_exp = np.cumsum(exp_eta)
        cum_x_exp = np.cumsum(x_s * exp_eta[:, None], axis=0)

        risk_denom = cum_exp[risk_end - 1]
        risk_num_x = cum_x_exp[risk_end - 1]

        ll = float(np.sum((event_sum_x @ beta) - counts * np.log(risk_denom)))
        grad_ll = np.sum(event_sum_x - counts[:, None] * (risk_num_x / risk_denom[:, None]), axis=0)

        loss = -ll + 0.5 * l2 * float(np.sum(beta ** 2))
        grad = -grad_ll + l2 * beta
        return loss, grad

    res = optimize.minimize(neg_loglik_and_grad, np.zeros(x_tr.shape[1]), jac=True, method="BFGS")
    beta = res.x
    cov = np.asarray(res.hess_inv)
    se = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    z = beta / se
    p_vals = 2.0 * stats.norm.sf(np.abs(z))
    hr_df = pd.DataFrame({
        "feature": names,
        "reference": refs,
        "coef": np.round(beta, 4),
        "hazard_ratio": np.round(np.exp(beta), 4),
        "hr_ci_low": np.round(np.exp(beta - 1.96 * se), 4),
        "hr_ci_high": np.round(np.exp(beta + 1.96 * se), 4),
        "p_value": np.round(p_vals, 6),
    }).sort_values("hazard_ratio", ascending=False).reset_index(drop=True)

    c_train = concordance_index(t_tr, e_tr, x_tr @ beta)
    c_test = None
    if test_df is not None:
        x_te, _, _, _, _ = _encode_cox(test_df, enc, scale=False)
        c_test = concordance_index(test_df["tenure"].to_numpy(), test_df["ChurnFlag"].to_numpy(), x_te @ beta)

    return {"hazard_ratios": hr_df, "c_index_train": round(c_train, 4),
            "c_index_test": round(c_test, 4) if c_test is not None else None}


# --------------------------------------------------- Synthetic Pilot & Uplift
def simulate_pilot_and_uplift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    p_test_base: np.ndarray,
    assumptions: biz.BusinessAssumptions = biz.DEFAULT_ASSUMPTIONS,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """SYNTHETIC randomised pilot + T-learner uplift comparison (explicitly simulated, not observed)."""
    rng = np.random.default_rng(seed)

    def _true_uplift(df: pd.DataFrame) -> np.ndarray:
        # Realistic synthetic CATE: flexible-contract & price-sensitive early customers respond best
        u = np.full(len(df), 0.08, dtype=float)
        u += np.where(df["Contract"] == "Month-to-month", 0.14, 0.0)
        u += np.where(df["InternetService"] == "Fiber optic", 0.07, 0.0)
        u += np.where(df["tenure"] <= 12, 0.06, -0.04 * (df["tenure"] > 48))
        u += np.where(df["OnlineSecurity"] == "No", 0.04, 0.0)
        return np.clip(u, 0.02, 0.42)

    def _sim_split(df: pd.DataFrame, p_base: np.ndarray):
        w = rng.binomial(1, 0.5, size=len(df))
        cate = _true_uplift(df)
        p_obs = np.clip(p_base * (1.0 - w * cate), 0.005, 0.995)
        y_obs = rng.binomial(1, p_obs)
        return w, y_obs, cate

    # Baseline probabilities from a simple log-tenure logistic regression fitted on train
    from .models import make_pipeline
    base_pipe = make_pipeline("logreg_log_tenure").fit(train_df, train_df[config.TARGET])
    p_tr_base = base_pipe.predict_proba(train_df)[:, 1]
    w_tr, y_tr_sim, _ = _sim_split(train_df, p_tr_base)
    w_te, y_te_sim, true_cate_te = _sim_split(test_df, p_test_base)

    # Fit T-learner on simulated pilot training arm
    x_tr_f, _, _, enc, scaler = _encode_cox(train_df, scale=True)
    x_tr_t = np.column_stack([x_tr_f, np.log1p(train_df["tenure"].to_numpy())])
    x_te_f, _, _, _, _ = _encode_cox(test_df, enc, scaler, scale=True)
    x_te_t = np.column_stack([x_te_f, np.log1p(test_df["tenure"].to_numpy())])

    m0 = LogisticRegression(max_iter=1000).fit(x_tr_t[w_tr == 0], y_tr_sim[w_tr == 0])
    m1 = LogisticRegression(max_iter=1000).fit(x_tr_t[w_tr == 1], y_tr_sim[w_tr == 1])
    pred_p0 = m0.predict_proba(x_te_t)[:, 1]
    pred_p1 = m1.predict_proba(x_te_t)[:, 1]
    pred_uplift = pred_p0 - pred_p1          # absolute churn reduction (percentage points)

    # Evaluate uplift by predicted-uplift decile on simulated test pilot
    order = np.argsort(-pred_uplift, kind="mergesort")
    splits = np.array_split(order, 10)
    dec_rows = []
    cum_treated_saved = 0.0
    for d, idx in enumerate(splits, start=1):
        ctrl = (w_te[idx] == 0)
        trt = (w_te[idx] == 1)
        r0 = float(y_te_sim[idx][ctrl].mean()) if ctrl.any() else 0.0
        r1 = float(y_te_sim[idx][trt].mean()) if trt.any() else 0.0
        obs_uplift = r0 - r1
        cum_treated_saved += obs_uplift * len(idx)
        dec_rows.append({
            "uplift_decile": d,
            "n": len(idx),
            "pred_uplift_pp": round(float(pred_uplift[idx].mean()) * 100, 2),
            "true_rel_save_rate_pct": round(float(true_cate_te[idx].mean()) * 100, 2),
            "obs_control_churn_pct": round(r0 * 100, 2),
            "obs_treated_churn_pct": round(r1 * 100, 2),
            "obs_abs_uplift_pp": round(obs_uplift * 100, 2),
            "cum_qini_churners_saved": round(cum_treated_saved, 2),
        })
    uplift_df = pd.DataFrame(dec_rows)
    top3_uplift = float(uplift_df.loc[uplift_df["uplift_decile"] <= 3, "obs_abs_uplift_pp"].mean())
    overall_uplift = float((y_te_sim[w_te == 0].mean() - y_te_sim[w_te == 1].mean()) * 100)
    return {
        "is_synthetic_simulation": True,
        "n_pilot_train": int(len(train_df)),
        "n_pilot_test": int(len(test_df)),
        "overall_obs_uplift_pp": round(overall_uplift, 2),
        "top_3_deciles_obs_uplift_pp": round(top3_uplift, 2),
        "uplift_deciles": uplift_df,
    }


def plot_survival_curves(km_by_contract: dict[str, pd.DataFrame], lr: dict, cox_hr: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    palette = {"Month-to-month": "#E67E45", "One year": "#635BFF", "Two year": "#1FA88A"}
    ax = axes[0]
    for label, km in km_by_contract.items():
        c = palette.get(label, "#18181B")
        ax.step(km["time"], km["survival"] * 100, where="post", lw=2.2, color=c, label=label)
        ax.fill_between(km["time"], km["ci_low"] * 100, km["ci_high"] * 100, step="post", alpha=0.14, color=c)
    ax.axvline(12, color="#8B949E", ls="--", lw=1.1, label="12-mo flat assumption")
    ax.set(xlabel="Tenure (months)", ylabel="Retention probability S(t) (%)",
           title=f"Kaplan-Meier Survival by Contract (log-rank p {format_p_value(lr['p_value'])})")
    ax.set_ylim(0, 103); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    top_hr = pd.concat([cox_hr.head(5), cox_hr.tail(5)]).drop_duplicates("feature").sort_values("hazard_ratio")
    y_pos = np.arange(len(top_hr))
    colors = ["#E67E45" if v > 1 else "#1FA88A" for v in top_hr["hazard_ratio"]]
    ax.hlines(y_pos, top_hr["hr_ci_low"], top_hr["hr_ci_high"], color=colors, lw=2)
    ax.scatter(top_hr["hazard_ratio"], y_pos, color=colors, s=45, zorder=3)
    ax.axvline(1.0, color="#8B949E", ls="--", lw=1.2)
    labels = [f"{r.feature} (vs {r.reference.split(': ', 1)[-1]})" for r in top_hr.itertuples()]
    ax.set_yticks(y_pos); ax.set_yticklabels(labels, fontsize=8.0)
    ax.set(xlabel="Hazard Ratio (95% CI, vs reference category; >1 = faster churn)",
           title="Cox PH Hazard Ratios (Unscaled One-Hot vs Ref)")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_uplift_qini(uplift_df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.3))
    ax = axes[0]
    colors = ["#1FA88A" if v > 0 else "#E67E45" for v in uplift_df["obs_abs_uplift_pp"]]
    ax.bar(uplift_df["uplift_decile"], uplift_df["obs_abs_uplift_pp"], color=colors)
    ax.axhline(0, color="#18181B", lw=0.8)
    ax.set(xlabel="Predicted Uplift Decile (1 = highest)", ylabel="Observed Churn Reduction (pp)",
           title="SYNTHETIC Pilot Simulation: T-Learner Uplift by Decile")
    ax.set_xticks(uplift_df["uplift_decile"]); ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    x = np.concatenate([[0], uplift_df["uplift_decile"].to_numpy()]) * 10
    y = np.concatenate([[0], uplift_df["cum_qini_churners_saved"].to_numpy()])
    ax.plot(x, y, marker="o", lw=2.2, color="#635BFF", label="T-Learner targeting")
    ax.plot([0, 100], [0, y[-1]], "--", color="#8B949E", lw=1.4, label="Random targeting")
    ax.set(xlabel="% of test customers treated", ylabel="Cumulative churners saved (simulated)",
           title="SYNTHETIC Pilot Simulation: Cumulative Qini Curve")
    ax.grid(alpha=0.25); ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_survival_and_uplift(assumptions: biz.BusinessAssumptions = biz.DEFAULT_ASSUMPTIONS) -> dict:
    """Run Kaplan-Meier, Cox PH, survival-adjusted horizon comparison, and synthetic pilot uplift."""
    from .predict import load_model

    df_clean = pd.read_csv(config.CLEAN_CSV)
    split_df = pd.read_csv(config.ML_TABLES / "split_assignment.csv")
    merged = df_clean.merge(split_df, on=config.ID_COL, how="inner")
    train_df = merged[merged["split"] == "train"].reset_index(drop=True)
    test_df = merged[merged["split"] == "test"].reset_index(drop=True)

    # 1. Kaplan-Meier by Contract + Overall
    km_all = kaplan_meier(df_clean["tenure"], df_clean["ChurnFlag"])
    km_by_contract = {}
    surv_rows = [{
        "segment": "Overall",
        "n": int(len(df_clean)),
        "churned": int(df_clean["ChurnFlag"].sum()),
        "rmst_12m_months": round(rmst(km_all, 12.0), 2),
        "rmst_24m_months": round(rmst(km_all, 24.0), 2),
        "survival_12m_pct": round(float(km_all.loc[km_all["time"] <= 12, "survival"].iloc[-1]) * 100, 1),
        "survival_24m_pct": round(float(km_all.loc[km_all["time"] <= 24, "survival"].iloc[-1]) * 100, 1),
    }]
    for contract in ["Month-to-month", "One year", "Two year"]:
        sub = df_clean[df_clean["Contract"] == contract]
        km_c = kaplan_meier(sub["tenure"], sub["ChurnFlag"])
        km_by_contract[contract] = km_c
        surv_rows.append({
            "segment": contract,
            "n": int(len(sub)),
            "churned": int(sub["ChurnFlag"].sum()),
            "rmst_12m_months": round(rmst(km_c, 12.0), 2),
            "rmst_24m_months": round(rmst(km_c, 24.0), 2),
            "survival_12m_pct": round(float(km_c.loc[km_c["time"] <= 12, "survival"].iloc[-1]) * 100, 1),
            "survival_24m_pct": round(float(km_c.loc[km_c["time"] <= 24, "survival"].iloc[-1]) * 100, 1),
        })
    surv_df = pd.DataFrame(surv_rows)
    lr = logrank_test(df_clean["tenure"], df_clean["ChurnFlag"], df_clean["Contract"])

    # 2. Cox PH (fit on train, evaluate C-index on test)
    cox = fit_cox_ph(train_df, test_df)

    # 3. Survival-adjusted expected remaining horizon (over 24m cap) vs flat 12m horizon on active customers
    active = df_clean[df_clean["ChurnFlag"] == 0].copy()
    exp_months_24 = np.array([
        conditional_expected_months(km_by_contract[c], float(t0), 24.0)
        for c, t0 in zip(active["Contract"], active["tenure"])
    ])
    exp_months_12 = np.array([
        conditional_expected_months(km_by_contract[c], float(t0), 12.0)
        for c, t0 in zip(active["Contract"], active["tenure"])
    ])
    v_flat_12 = active["MonthlyCharges"].to_numpy() * assumptions.gross_margin * assumptions.horizon_months
    v_surv_12 = active["MonthlyCharges"].to_numpy() * assumptions.gross_margin * exp_months_12
    v_surv_24 = active["MonthlyCharges"].to_numpy() * assumptions.gross_margin * exp_months_24
    horizon_rows = []
    for contract in ["Month-to-month", "One year", "Two year"]:
        m = (active["Contract"] == contract).to_numpy()
        horizon_rows.append({
            "contract": contract,
            "active_customers": int(m.sum()),
            "mean_cond_exp_months_12m_cap": round(float(exp_months_12[m].mean()), 2),
            "mean_cond_exp_months_24m_cap": round(float(exp_months_24[m].mean()), 2),
            "mean_flat_12m_value_usd": round(float(v_flat_12[m].mean()), 2),
            "mean_surv_12m_value_usd": round(float(v_surv_12[m].mean()), 2),
            "mean_surv_24m_value_usd": round(float(v_surv_24[m].mean()), 2),
        })
    horizon_df = pd.DataFrame(horizon_rows)

    # 4. Synthetic pilot & T-learner uplift
    model, _ = load_model(config.MODELS_DIR)
    p_test_base = model.predict_proba(test_df)[:, 1]
    uplift = simulate_pilot_and_uplift(train_df, test_df, p_test_base, assumptions)

    config.ML_TABLES.mkdir(parents=True, exist_ok=True)
    surv_df.to_csv(config.ML_TABLES / "survival_by_contract.csv", index=False)
    cox["hazard_ratios"].to_csv(config.ML_TABLES / "cox_hazard_ratios.csv", index=False)
    horizon_df.to_csv(config.ML_TABLES / "survival_horizon_comparison.csv", index=False)
    uplift["uplift_deciles"].to_csv(config.ML_TABLES / "simulated_pilot_uplift.csv", index=False)

    plot_survival_curves(km_by_contract, lr, cox["hazard_ratios"], config.ML_FIGURES / "16_survival_kaplan_meier.png")
    plot_uplift_qini(uplift["uplift_deciles"], config.ML_FIGURES / "17_simulated_uplift_qini.png")

    summary = {
        "logrank_contract": lr,
        "cox_c_index_train": cox["c_index_train"],
        "cox_c_index_test": cox["c_index_test"],
        "survival_by_contract": surv_rows,
        "horizon_comparison": horizon_rows,
        "synthetic_pilot_uplift": {
            "is_synthetic_simulation": True,
            "overall_obs_uplift_pp": uplift["overall_obs_uplift_pp"],
            "top_3_deciles_obs_uplift_pp": uplift["top_3_deciles_obs_uplift_pp"],
        },
    }
    (config.ML_DIR / "metrics_survival.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

"""Every figure used in the README / notebook / business summary.

Headless-safe (Agg backend).  One function per figure; each saves a PNG into
outputs/ml/figures and also returns the Figure so the notebook can show it inline.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import config  # noqa: E402
from .evaluation import calibration_table  # noqa: E402
from .models import DISPLAY_NAMES, MODEL_LABELS  # noqa: E402

sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#CBD2D9", "axes.titleweight": "semibold"})
RED, GREEN, NAVY, GREY, AMBER = "#D64545", "#1F8A70", "#2B4C7E", "#8A94A6", "#E0A030"
MODEL_COLORS = {"logreg_naive": GREY, "logreg_log_tenure": GREEN, "random_forest": AMBER,
                "xgboost": NAVY, "lightgbm": RED}


def _usd(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, pos: f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _save(fig, name: str, outdir=None):
    outdir = outdir or config.ML_FIGURES
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / name, dpi=150, bbox_inches="tight")
    return fig


# ------------------------------------------------------------------ EDA figures
def plot_tenure_shape(df: pd.DataFrame, name="01_tenure_shape.png"):
    """Churn is front-loaded: observed churn rate by tenure vs. what a straight-line and a
    log-tenure logistic term can express.  Motivates the 'log-tenure' baseline."""
    d = df[["tenure", config.TARGET]].copy()
    bins = [-1, 3, 6, 9, 12, 18, 24, 36, 48, 60, 72]
    d["band"] = pd.cut(d["tenure"], bins)
    obs = d.groupby("band", observed=True).agg(t=("tenure", "mean"), rate=(config.TARGET, "mean"), n=("tenure", "size"))
    grid = np.linspace(0, 72, 200)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(obs["t"], obs["rate"] * 100, s=np.sqrt(obs["n"]) * 5, color=NAVY, zorder=3, label="Observed (bubble = customers)")
    for label, tf, col in [("Linear tenure", lambda t: t, GREY), ("log(1 + tenure)", np.log1p, GREEN)]:
        lr = LogisticRegression(C=100, max_iter=2000).fit(tf(d[["tenure"]].to_numpy().astype(float)), d[config.TARGET])
        ax.plot(grid, lr.predict_proba(tf(grid.reshape(-1, 1)))[:, 1] * 100, color=col, lw=2.2, label=f"Logistic fit: {label}")
    ax.set_xlabel("Tenure (months)"); ax.set_ylabel("Churn rate (%)")
    ax.set_title("Churn falls steeply in the first months, then flattens")
    ax.legend(frameon=True, fontsize=8.5)
    return _save(fig, name)


def plot_price_collinearity(df: pd.DataFrame, name="02_price_is_a_price_list.png"):
    """MonthlyCharges is reconstructable from the service columns -> adds no information."""
    from .features import ADDON_COLS  # noqa: F401
    svc = ["InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
           "StreamingTV", "StreamingMovies", "PhoneService", "MultipleLines"]
    X = pd.get_dummies(df[svc], drop_first=True).astype(int)
    lr = LinearRegression().fit(X, df["MonthlyCharges"]); pred = lr.predict(X)
    r2 = lr.score(X, df["MonthlyCharges"])
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(pred, df["MonthlyCharges"], s=6, alpha=0.35, color=NAVY)
    lim = [df["MonthlyCharges"].min() - 2, df["MonthlyCharges"].max() + 2]
    ax.plot(lim, lim, color=RED, lw=1.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Price implied by the services a customer has ($/month)"); ax.set_ylabel("Actual MonthlyCharges ($/month)")
    ax.set_title(f"MonthlyCharges is a price list  (R\u00b2 = {r2:.3f})")
    return _save(fig, name)


# ------------------------------------------------------------- model comparison
def plot_model_comparison(comp: pd.DataFrame, name="03_model_comparison.png"):
    """comp: columns model, stage, pr_auc_mean, pr_auc_sd, roc_auc_mean, roc_auc_sd"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    order = list(dict.fromkeys(comp["model"]))
    for ax, (m, lab) in zip(axes, [("pr_auc", "PR-AUC (primary metric)"), ("roc_auc", "ROC-AUC")]):
        for i, mod in enumerate(order):
            for stage, off, marker in [("default", -0.16, "o"), ("tuned", 0.16, "D")]:
                r = comp[(comp["model"] == mod) & (comp["stage"] == stage)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.errorbar(r[f"{m}_mean"], i + off, xerr=r[f"{m}_sd"], fmt=marker, color=MODEL_COLORS.get(mod, NAVY),
                            ms=7, capsize=3, mfc=("white" if stage == "default" else None), lw=1.3)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([MODEL_LABELS.get(o, o) for o in order])
        ax.set_xlabel(lab)
    axes[0].invert_yaxis()   # shared y-axis: invert ONCE (calling it per panel cancels out)
    axes[0].set_title("Hollow = default parameters, filled = tuned", fontsize=10)
    axes[1].set_title("Gaps are small next to fold-to-fold noise", fontsize=10)
    fig.supxlabel("mean \u00b1 SD over 15 cross-validation folds", fontsize=9, color="#5B6472")
    fig.tight_layout()
    return _save(fig, name)


def plot_optuna_history(trials: dict, name="04_tuning_history.png"):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m, t in trials.items():
        ax.scatter(t["number"], t["cv_pr_auc"], s=10, alpha=0.25, color=MODEL_COLORS.get(m, NAVY))
        ax.plot(t["number"], t["best_so_far"], lw=2.2, color=MODEL_COLORS.get(m, NAVY), label=MODEL_LABELS.get(m, m))
    ax.set_xlabel("Optuna trial"); ax.set_ylabel("CV PR-AUC (tuning folds)")
    ax.set_title("Hyper-parameter search converges quickly: little headroom")
    ax.legend(fontsize=8.5)
    return _save(fig, name)


# ------------------------------------------------------------ test-set evaluation
def plot_roc_pr(y, probs: dict, highlight: str | None = None, name="05_roc_pr_test.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    y = np.asarray(y)
    for key, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        kw = dict(color=MODEL_COLORS.get(key, NAVY), lw=3.0 if key == highlight else 1.4, label=DISPLAY_NAMES.get(key, key) + (" (final)" if key == highlight else ""))
        axes[0].plot(fpr, tpr, **kw); axes[1].plot(rc, pr, **kw)
    axes[0].plot([0, 1], [0, 1], ls=":", color=GREY); axes[1].axhline(y.mean(), ls=":", color=GREY, label=f"No skill ({y.mean():.1%})")
    axes[0].set(xlabel="False positive rate", ylabel="Recall (true positive rate)", title="ROC curve (hold-out test set)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (hold-out test set)")
    axes[1].legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    return _save(fig, name)


def plot_calibration(y, probs: dict, name="06_calibration.png", n_bins=10):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    for key, p in probs.items():
        t = calibration_table(y, p, n_bins)
        axes[0].plot(t["mean_predicted"], t["observed_rate"], "o-", color=MODEL_COLORS.get(key, NAVY), lw=1.8, ms=5, label=DISPLAY_NAMES.get(key, key))
    axes[0].plot([0, 1], [0, 1], ls=":", color="k", lw=1)
    axes[0].set(xlabel="Mean predicted churn probability", ylabel="Observed churn rate", title="Calibration (out-of-fold, quantile bins)")
    axes[0].legend(fontsize=8.5)
    key = list(probs)[0]
    axes[1].hist(probs[key], bins=30, color=NAVY, alpha=0.85)
    axes[1].set(xlabel="Predicted churn probability", ylabel="Customers", title=f"Score distribution: {DISPLAY_NAMES.get(key, key)}")
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------- business
def plot_threshold(curve: pd.DataFrame, choice: dict, assumptions, name="07_threshold_net_benefit.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    smooth = curve["net_benefit_per_1000"].rolling(5, center=True, min_periods=1).mean()
    ax.plot(curve["threshold"], curve["net_benefit_per_1000"], color=NAVY, alpha=0.35, lw=1.2, label="Net benefit (raw)")
    ax.plot(curve["threshold"], smooth, color=NAVY, lw=2.6, label="Net benefit (smoothed)")
    ax.axvspan(choice["plateau_low"], choice["plateau_high"], color=GREEN, alpha=0.15, label="Within 2% of best")
    ax.axvline(choice["threshold"], color=GREEN, lw=2, label=f"Chosen threshold = {choice['threshold']:.2f}")
    d = curve.iloc[(curve["threshold"] - 0.5).abs().argmin()]
    ax.axvline(0.5, color=RED, ls="--", lw=1.4, label=f"Default 0.50 \u2192 ${d['net_benefit_per_1000']:,.0f}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="Contact customers with churn probability \u2265 threshold", ylabel="Net benefit per 1,000 customers",
           title="Where does a retention offer pay off?")
    _usd(ax, "y")
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    ax.plot(curve["threshold"], curve["precision"], color=RED, lw=2, label="Precision")
    ax.plot(curve["threshold"], curve["recall"], color=GREEN, lw=2, label="Recall")
    ax.plot(curve["threshold"], curve["share_contacted"], color=GREY, lw=2, ls="--", label="Share of customers contacted")
    ax.axvline(choice["threshold"], color=GREEN, lw=2)
    ax.set(xlabel="Threshold", ylabel="Rate", title="Precision / recall / reach at each threshold", ylim=(0, 1.02))
    ax.legend(fontsize=8.5)
    fig.suptitle(f"Offer cost ${assumptions.offer_cost:.0f}, save rate {assumptions.save_rate:.0%}, "
                 f"{assumptions.horizon_months}-month horizon, {assumptions.gross_margin:.0%} margin  (out-of-fold, training data)",
                 fontsize=9.5, color="#5B6472", y=0.995)
    fig.tight_layout()
    return _save(fig, name)


def plot_strategies(strat: pd.DataFrame, name="08_strategy_comparison.png"):
    s = strat[strat["strategy"] != "Do nothing"].sort_values("net_benefit_per_1000")
    colors = [NAVY if st.startswith("Model") else (GREY if st.startswith(("Rule", "Contact")) else "#C9D1DC") for st in s["strategy"]]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.barh(s["strategy"], s["net_benefit_per_1000"], color=colors)
    for i, (v, share) in enumerate(zip(s["net_benefit_per_1000"], s["share_contacted"])):
        ax.text(v + (150 if v >= 0 else -150), i, f"${v:,.0f}  ({share:.0%} contacted)", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(min(0, s["net_benefit_per_1000"].min()) * 1.35 - 500, s["net_benefit_per_1000"].max() * 1.28)
    _usd(ax, "x")
    ax.set_xlabel("Net benefit per 1,000 customers (hold-out test set)")
    ax.set_title("Model-driven targeting vs simple rules")
    return _save(fig, name)


def plot_sensitivity(grid: pd.DataFrame, base, name="09_sensitivity.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, (col, fmt, cmap, title) in zip(axes, [
        ("optimal_threshold", ".2f", "Blues", "Optimal threshold"),
        ("net_benefit_per_1000", ",.0f", "RdYlGn", "Net benefit per 1,000 customers ($)"),
    ]):
        piv = grid.pivot(index="offer_cost", columns="save_rate", values=col)
        kw = dict(center=0) if col == "net_benefit_per_1000" else {}
        sns.heatmap(piv, annot=True, fmt=fmt, cmap=cmap, cbar=False, ax=ax, linewidths=0.5, annot_kws={"fontsize": 8.5}, **kw)
        ax.set_xticklabels([f"{c:.0%}" for c in piv.columns]); ax.set_yticklabels([f"${int(c)}" for c in piv.index], rotation=0)
        ax.set(xlabel="Save rate (share of would-be churners the offer retains)", ylabel="Offer cost per contact", title=title)
        i = list(piv.index).index(base.offer_cost) if base.offer_cost in list(piv.index) else None
        j = [round(c, 2) for c in piv.columns].index(round(base.save_rate, 2)) if round(base.save_rate, 2) in [round(c, 2) for c in piv.columns] else None
        if i is not None and j is not None:
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, ec="k", lw=2.2))
    fig.suptitle("Sensitivity of the threshold and the payoff to the two assumptions the data cannot supply (black box = base case)", fontsize=10)
    fig.tight_layout()
    return _save(fig, name)


# ---------------------------------------------------------------------- SHAP
def plot_shap_importance(imp: pd.DataFrame, top_n=16, name="10_shap_importance.png", title=None):
    d = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.barh(d["label"], d["mean_abs_shap"], color=NAVY)
    for i, (v, s) in enumerate(zip(d["mean_abs_shap"], d["share_of_total"])):
        ax.text(v + 0.005, i, f"{s:.0%}", va="center", fontsize=8.5, color="#3B4252")
    ax.set_xlabel("Mean |SHAP| (log-odds of churn), grouped by original feature")
    ax.set_title(title or "What drives churn predictions (hold-out customers)")
    return _save(fig, name)


def plot_shap_beeswarm(values: np.ndarray, Xt: pd.DataFrame, max_display=12, name="11_shap_beeswarm.png"):
    plt.figure(figsize=(8.4, 5.6))
    shap.summary_plot(values, Xt, max_display=max_display, show=False, plot_size=None)
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP summary: direction and size of each effect")
    fig.axes[0].set_xlabel("SHAP value (log-odds of churn)")
    _save(fig, name)
    return fig


def plot_shap_dependence_tenure(group_df: pd.DataFrame, X_raw: pd.DataFrame, interactions: bool = False,
                                name="12_shap_dependence_tenure.png"):
    """interactions=True (tree models) colours points by Contract to reveal interaction effects;
    for a linear model the effect is a pure function of tenure, so colour would add nothing."""
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    d = pd.DataFrame({"tenure": X_raw["tenure"].to_numpy(), "shap": group_df["tenure"].to_numpy(),
                      "Contract": X_raw["Contract"].to_numpy()})
    if interactions:
        sns.scatterplot(data=d, x="tenure", y="shap", hue="Contract", palette=[RED, AMBER, GREEN],
                        hue_order=["Month-to-month", "One year", "Two year"], s=18, alpha=0.7, ax=ax, edgecolor="none")
    else:
        ax.scatter(d["tenure"], d["shap"], s=18, color=NAVY, alpha=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="Tenure (months)", ylabel="SHAP value of tenure (log-odds)",
           title="Each extra month of tenure lowers risk, steeply at first")
    return _save(fig, name)


def plot_customer_explanations(group_df: pd.DataFrame, X_raw: pd.DataFrame, probs, picks: dict,
                               name="13_customer_explanations.png", top_n=6):
    """picks: {title: positional row index}.  One panel per customer: why THIS score."""
    from .explain import _display_value
    fig, axes = plt.subplots(1, len(picks), figsize=(5.6 * len(picks), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (title, i) in zip(axes, picks.items()):
        v = group_df.iloc[i]; top = v.reindex(v.abs().sort_values(ascending=False).index).head(top_n)[::-1]
        labels = [f"{config.FEATURE_LABELS.get(f, f)} = {_display_value(f, X_raw.iloc[i][f])}" for f in top.index]
        ax.barh(labels, top.values, color=[RED if x > 0 else GREEN for x in top.values])
        ax.axvline(0, color="k", lw=0.8)
        pr = probs[i]
        ax.set_title(f"{title}\npredicted churn probability {pr:.1%}" if pr < 0.1 else f"{title}\npredicted churn probability {pr:.0%}", fontsize=9.5)
        ax.set_xlabel("effect on churn log-odds: red raises risk, green lowers it", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    fig.text(0.5, -0.02, "Bars show how each feature moves this customer's churn risk relative to the average customer (SHAP, grouped by feature).",
             ha="center", fontsize=8.5, color="#5B6472")
    return _save(fig, name)

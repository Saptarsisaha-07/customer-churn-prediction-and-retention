"""Model monitoring: Population Stability Index (PSI), decile calibration, and lift/gains."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, evaluation as ev

PSI_MODERATE = 0.10
PSI_HIGH = 0.25
ECE_ALERT = 0.03


def _psi_from_shares(ref_shares: np.ndarray, cur_shares: np.ndarray, eps: float = 1e-6) -> float:
    r = np.clip(np.asarray(ref_shares, dtype=float), eps, None)
    c = np.clip(np.asarray(cur_shares, dtype=float), eps, None)
    r = r / r.sum()
    c = c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def compute_numeric_psi(ref: pd.Series, cur: pd.Series, n_bins: int = 10) -> float:
    """PSI on a numeric series using quantile edges fitted on the reference distribution."""
    ref_clean = pd.to_numeric(ref, errors="coerce").dropna().to_numpy()
    cur_clean = pd.to_numeric(cur, errors="coerce").dropna().to_numpy()
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref_clean, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_clean, bins=edges)
    cur_counts, _ = np.histogram(cur_clean, bins=edges)
    return _psi_from_shares(ref_counts / len(ref_clean), cur_counts / len(cur_clean))


def compute_categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    """PSI on a categorical series across the union of observed levels."""
    r_counts = ref.astype(str).value_counts(normalize=True)
    c_counts = cur.astype(str).value_counts(normalize=True)
    cats = sorted(set(r_counts.index) | set(c_counts.index))
    return _psi_from_shares(
        np.array([r_counts.get(k, 0.0) for k in cats]),
        np.array([c_counts.get(k, 0.0) for k in cats]),
    )


def psi_status(psi: float) -> str:
    if psi >= PSI_HIGH:
        return "alert_shift"
    if psi >= PSI_MODERATE:
        return "moderate_shift"
    return "stable"


def compute_feature_psi(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
    ref_scores: np.ndarray | None = None,
    cur_scores: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute PSI across input features (and optional predicted score distribution)."""
    if features is None:
        features = [
            c for c in ("tenure", "MonthlyCharges", "Contract", "InternetService", "PaymentMethod",
                        "PaperlessBilling", "OnlineSecurity", "TechSupport", "Partner", "Dependents")
            if c in reference_df.columns and c in current_df.columns
        ]
    rows = []
    for col in features:
        is_num = pd.api.types.is_numeric_dtype(reference_df[col]) and reference_df[col].nunique() > 5
        val = compute_numeric_psi(reference_df[col], current_df[col]) if is_num else compute_categorical_psi(reference_df[col], current_df[col])
        rows.append({"feature": col, "kind": "numeric" if is_num else "categorical", "psi": round(val, 5), "status": psi_status(val)})
    if ref_scores is not None and cur_scores is not None:
        val = compute_numeric_psi(pd.Series(ref_scores), pd.Series(cur_scores))
        rows.append({"feature": "predicted_probability", "kind": "score", "psi": round(val, 5), "status": psi_status(val)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def decile_lift_and_calibration(y_true, p_pred, n_deciles: int = 10) -> pd.DataFrame:
    """Calibration by decile plus cumulative gains and lift (decile 1 = highest risk)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_pred, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    y_ord = y[order]
    p_ord = p[order]
    splits = np.array_split(np.arange(len(y)), n_deciles)
    base_rate = float(y.mean()) if len(y) else 0.0
    total_pos = max(int(y.sum()), 1)
    cum_pos = 0
    cum_n = 0
    rows = []
    for idx, sl in enumerate(splits, start=1):
        n = len(sl)
        pos = int(y_ord[sl].sum())
        obs = pos / n if n else 0.0
        mean_p = float(p_ord[sl].mean()) if n else 0.0
        cum_pos += pos
        cum_n += n
        cum_rate = cum_pos / cum_n
        rows.append({
            "decile": idx,
            "n": n,
            "churned": pos,
            "mean_predicted_prob": round(mean_p, 5),
            "observed_churn_rate": round(obs, 5),
            "abs_cal_error": round(abs(obs - mean_p), 5),
            "decile_lift": round(obs / base_rate, 3) if base_rate > 0 else 0.0,
            "cum_capture_rate": round(cum_pos / total_pos, 5),
            "cum_lift": round(cum_rate / base_rate, 3) if base_rate > 0 else 0.0,
            "population_share": round(cum_n / len(y), 4),
        })
    return pd.DataFrame(rows)


def plot_monitoring_dashboard(
    deciles: pd.DataFrame,
    psi_df: pd.DataFrame,
    ece: float,
    out_path: Path = config.ML_FIGURES / "15_monitoring_lift_calibration.png",
) -> Path:
    """Two-panel monitoring chart: (1) cumulative gains & lift, (2) decile calibration + PSI."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel 1: Cumulative Gains
    ax = axes[0]
    pop = np.concatenate([[0.0], deciles["population_share"].to_numpy()]) * 100
    gains = np.concatenate([[0.0], deciles["cum_capture_rate"].to_numpy()]) * 100
    ax.plot(pop, gains, marker="o", lw=2.2, color="#635BFF", label="Model")
    ax.plot([0, 100], [0, 100], "--", color="#8B949E", lw=1.4, label="Random")
    top3 = deciles.loc[deciles["decile"] == 3, "cum_capture_rate"].iloc[0] * 100
    ax.annotate(f"Top 30% captures {top3:.1f}%", xy=(30, top3), xytext=(38, max(top3 - 15, 25)),
                arrowprops=dict(arrowstyle="->", color="#18181B", lw=1), fontsize=9)
    ax.set(xlabel="% of customers contacted", ylabel="% of churners captured", title="Cumulative Gains by Decile")
    ax.grid(alpha=0.25); ax.legend(frameon=False)

    # Panel 2: Calibration by Decile
    ax = axes[1]
    x = deciles["decile"].to_numpy()
    ax.plot(x, deciles["mean_predicted_prob"] * 100, marker="s", lw=2, color="#1FA88A", label="Predicted %")
    ax.plot(x, deciles["observed_churn_rate"] * 100, marker="o", lw=2, color="#E67E45", label="Observed %")
    ax.set(xlabel="Risk decile (1 = highest risk)", ylabel="Churn rate (%)",
           title=f"Decile Calibration (ECE = {ece:.3f})")
    ax.set_xticks(x)
    ax.grid(alpha=0.25); ax.legend(frameon=False)

    # Panel 3: PSI Drift
    ax = axes[2]
    top_psi = psi_df.sort_values("psi", ascending=True).tail(10)
    colors = [
        "#D92D20" if v >= PSI_HIGH else "#E67E45" if v >= PSI_MODERATE else "#1FA88A"
        for v in top_psi["psi"]
    ]
    ax.barh(top_psi["feature"], top_psi["psi"], color=colors)
    ax.axvline(PSI_MODERATE, color="#E67E45", ls="--", lw=1.2, label="Moderate (0.10)")
    ax.axvline(PSI_HIGH, color="#D92D20", ls="--", lw=1.2, label="Alert (0.25)")
    ax.set(xlabel="PSI (train vs held-out)", title="Feature & Score Drift (PSI)")
    ax.grid(axis="x", alpha=0.25); ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_monitoring(
    reference_df: pd.DataFrame | None = None,
    current_df: pd.DataFrame | None = None,
    model_dir: Path = config.MODELS_DIR,
) -> dict:
    """Evaluate PSI drift, decile calibration, and lift on train vs held-out/current batch."""
    from .predict import load_model

    model, _ = load_model(model_dir)
    if reference_df is None or current_df is None:
        df_clean = pd.read_csv(config.CLEAN_CSV)
        split_df = pd.read_csv(config.ML_TABLES / "split_assignment.csv")
        merged = df_clean.merge(split_df, on=config.ID_COL, how="inner")
        reference_df = merged[merged["split"] == "train"].reset_index(drop=True)
        current_df = merged[merged["split"] == "test"].reset_index(drop=True)

    p_ref = model.predict_proba(reference_df)[:, 1]
    p_cur = model.predict_proba(current_df)[:, 1]
    psi_df = compute_feature_psi(reference_df, current_df, ref_scores=p_ref, cur_scores=p_cur)

    # Use out-of-fold scores if scoring the full dataset or test scores for held-out calibration
    scores_path = config.ML_TABLES / "customer_risk_scores.csv"
    if scores_path.exists() and len(current_df) < 2000:
        oof = pd.read_csv(scores_path)[[config.ID_COL, "churn_probability"]]
        cur_merged = current_df[[config.ID_COL, config.TARGET]].merge(oof, on=config.ID_COL, how="inner")
        y_eval = cur_merged[config.TARGET].to_numpy()
        p_eval = cur_merged["churn_probability"].to_numpy()
    else:
        y_eval = current_df[config.TARGET].to_numpy()
        p_eval = p_cur

    deciles = decile_lift_and_calibration(y_eval, p_eval)
    ece = ev.expected_calibration_error(y_eval, p_eval)
    brier = float(np.mean((y_eval - p_eval) ** 2))

    config.ML_TABLES.mkdir(parents=True, exist_ok=True)
    psi_df.to_csv(config.ML_TABLES / "monitoring_psi.csv", index=False)
    deciles.to_csv(config.ML_TABLES / "monitoring_decile_lift.csv", index=False)
    plot_monitoring_dashboard(deciles, psi_df, ece)

    max_psi = float(psi_df["psi"].max())
    summary = {
        "n_reference": int(len(reference_df)),
        "n_current": int(len(current_df)),
        "max_psi": round(max_psi, 5),
        "max_psi_feature": str(psi_df.iloc[0]["feature"]),
        "drift_alert": bool(max_psi >= PSI_HIGH),
        "ece": round(float(ece), 5),
        "brier": round(brier, 5),
        "calibration_alert": bool(ece > ECE_ALERT),
        "top_decile_lift": float(deciles.loc[deciles["decile"] == 1, "decile_lift"].iloc[0]),
        "top_3_deciles_capture_pct": round(float(deciles.loc[deciles["decile"] == 3, "cum_capture_rate"].iloc[0]) * 100, 1),
        "psi_rows": psi_df.to_dict("records"),
        "decile_rows": deciles.to_dict("records"),
    }
    (config.ML_DIR / "metrics_monitoring.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

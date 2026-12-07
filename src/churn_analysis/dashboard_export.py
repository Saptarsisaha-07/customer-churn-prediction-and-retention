"""
dashboard_export.py
---------------------
Builds outputs/analysis/dashboard_data.json, the self-contained data payload
that build_dashboard.py inlines into dashboards/web/index.html.

Combines Phase 1 (descriptive SQL, KPIs, segment hotspots, logistic drivers)
with Phase 2 (ML metrics, SHAP signal shares, threshold curve, strategy
comparison, risk-tier distribution, and top actionable retention call list)
when Phase 2 outputs exist.
"""
import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"
TABLES_DIR = BASE_DIR / "outputs" / "analysis" / "tables"
ML_DIR = BASE_DIR / "outputs" / "ml"
ML_TABLES_DIR = ML_DIR / "tables"
OUT_PATH = BASE_DIR / "outputs" / "analysis" / "dashboard_data.json"
TENURE_ORDER = ["0-12 months", "13-24 months", "25-48 months", "49+ months"]


def _series_to_chart(series: pd.Series) -> dict:
    return {
        "labels": [str(i) for i in series.index],
        "values": [round(float(v), 2) for v in series.values],
    }


def _recommend_action(row: pd.Series) -> str:
    """Map a customer's contract + top SHAP risk drivers to a playbook action."""
    drivers = " ".join(
        str(row.get(c, "")) for c in ("risk_driver_1", "risk_driver_2", "risk_driver_3")
    ).lower()
    contract = str(row.get("contract", "")).lower()
    actions = []
    if "month-to-month" in contract or "contract type" in drivers:
        actions.append("1-yr contract upgrade offer")
    if "electronic check" in drivers:
        actions.append("Autopay bill-credit incentive")
    if "fiber optic" in drivers:
        actions.append("Service & Tech Support trial")
    if "tenure:" in drivers and not actions:
        actions.append("90-day onboarding check-in")
    if not actions:
        actions.append("Targeted loyalty discount")
    return " + ".join(actions[:2])


def _load_ml_payload(df: pd.DataFrame) -> dict:
    """Read Phase 2 ML outputs if available; return empty dict otherwise."""
    metrics_path = ML_DIR / "metrics.json"
    if not metrics_path.exists():
        return {}

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    t_test = metrics["test"]
    th = metrics["threshold"]
    bt = metrics["business_test"]
    sens = metrics["sensitivity"]
    assump = metrics["assumptions"]
    scoring = metrics["scoring"]
    vs_rule = next(
        r for r in bt["model_vs"] if r["model_minus"] == "Rule: all month-to-month customers"
    )

    ml_summary = {
        "model": metrics["cv"]["final"],
        "model_label": metrics["model_artifact"]["features_used"] and "Logistic regression (log-tenure)",
        "roc_auc": round(float(t_test["roc_auc"][0]), 3),
        "roc_auc_ci": [round(float(x), 3) for x in t_test["roc_auc"][1:]],
        "pr_auc": round(float(t_test["pr_auc"][0]), 3),
        "pr_auc_ci": [round(float(x), 3) for x in t_test["pr_auc"][1:]],
        "brier": round(float(t_test["brier"][0]), 4),
        "optimal_threshold": round(float(th["threshold"]), 2),
        "plateau_low": round(float(th["plateau_low"]), 2),
        "plateau_high": round(float(th["plateau_high"]), 2),
        "recall_at_threshold": round(float(t_test["at_threshold"]["recall"][0]) * 100, 1),
        "precision_at_threshold": round(float(t_test["at_threshold"]["precision"][0]) * 100, 1),
        "share_contacted": round(float(t_test["at_threshold"]["share_contacted"]) * 100, 1),
        "net_benefit_per_1000": round(float(bt["net_benefit_per_1000"][0]), 0),
        "net_benefit_ci": [round(float(x), 0) for x in bt["net_benefit_per_1000"][1:]],
        "vs_best_rule_per_1000": round(float(vs_rule["diff_per_1000"]), 0),
        "breakeven_save_rate_pct": round(float(sens["breakeven_save_rate"]) * 100, 1),
        "call_list_size": int(scoring["call_list_size"]),
        "call_list_expected_net_benefit": round(float(scoring["call_list_expected_net_benefit"]), 0),
        "assumptions": assump,
    }

    shap_top = [
        {"label": item["label"], "share_pct": round(float(item["share_of_total"]) * 100, 1)}
        for item in metrics["shap"]["top_features"][:8]
    ]

    strategies = []
    strat_path = ML_TABLES_DIR / "strategy_comparison_test.csv"
    if strat_path.exists():
        sdf = pd.read_csv(strat_path)
        for _, r in sdf.iterrows():
            strategies.append({
                "strategy": str(r["strategy"]),
                "share_contacted_pct": round(float(r["share_contacted"]) * 100, 1),
                "precision_pct": round(float(r["precision"]) * 100, 1) if pd.notna(r["precision"]) else 0.0,
                "recall_pct": round(float(r["recall"]) * 100, 1),
                "net_benefit_per_1000": round(float(r["net_benefit_per_1000"]), 0),
                "pct_of_oracle": round(float(r["pct_of_oracle"]) * 100, 1),
            })

    threshold_curve = []
    curve_path = ML_TABLES_DIR / "threshold_curve_oof.csv"
    if curve_path.exists():
        cdf = pd.read_csv(curve_path)
        for _, r in cdf.iterrows():
            threshold_curve.append({
                "t": round(float(r["threshold"]), 2),
                "nb": round(float(r["net_benefit_per_1000"]), 0),
                "prec": round(float(r["precision"]) * 100, 1),
                "rec": round(float(r["recall"]) * 100, 1),
                "contacted": round(float(r["share_contacted"]) * 100, 1),
            })

    risk_tiers = {"all": {}, "active": {}}
    call_list = []
    sim_records = []
    scores_path = ML_TABLES_DIR / "customer_risk_scores.csv"
    if scores_path.exists():
        sc = pd.read_csv(scores_path)
        tier_order = ["High", "Medium", "Low"]
        risk_tiers["all"] = {
            t: int((sc["risk_tier"] == t).sum()) for t in tier_order
        }
        act = sc[sc["currently_active"] == True]  # noqa: E712
        risk_tiers["active"] = {
            t: int((act["risk_tier"] == t).sum()) for t in tier_order
        }

        # Top 250 active customers ranked by expected net benefit for browser explorer
        top_active = act.sort_values("expected_net_benefit_usd", ascending=False).head(250)
        for _, r in top_active.iterrows():
            call_list.append({
                "id": str(r["customerID"]),
                "contract": str(r["contract"]),
                "tenure": int(r["tenure_months"]),
                "monthly": round(float(r["monthly_charges"]), 2),
                "prob": round(float(r["churn_probability"]) * 100, 1),
                "tier": str(r["risk_tier"]),
                "value": round(float(r["customer_value_usd"]), 0),
                "net_benefit": round(float(r["expected_net_benefit_usd"]), 2),
                "recommended": bool(r["contact_recommended"]),
                "drivers": [str(r["risk_driver_1"]), str(r["risk_driver_2"]), str(r["risk_driver_3"])],
                "protective": str(r["main_protective_factor"]),
                "action": _recommend_action(r),
            })

        # Compact [churn_flag, prob, monthly_charges] for live OOF threshold simulation
        merged = sc[["customerID", "churn_probability", "monthly_charges"]].merge(
            df[["customerID", "ChurnFlag"]], on="customerID", how="inner"
        )
        sim_records = [
            [int(r.ChurnFlag), round(float(r.churn_probability), 3), round(float(r.monthly_charges), 1)]
            for r in merged.itertuples(index=False)
        ]

    return {
        "ml_summary": ml_summary,
        "shap_top_features": shap_top,
        "strategies": strategies,
        "threshold_curve": threshold_curve,
        "risk_tiers": risk_tiers,
        "call_list": call_list,
        "sim_records": sim_records,
    }


def run() -> dict:
    df = pd.read_csv(PROCESSED_CSV)

    with open(TABLES_DIR / "kpi_summary.json", encoding="utf-8") as f:
        kpis = json.load(f)

    by_tenure = (
        df.groupby("TenureBucket", observed=True)["ChurnFlag"].mean().reindex(TENURE_ORDER) * 100
    )
    by_contract = (df.groupby("Contract")["ChurnFlag"].mean() * 100).sort_values(ascending=False)
    by_payment = (df.groupby("PaymentMethod")["ChurnFlag"].mean() * 100).sort_values(ascending=False)
    by_internet = (df.groupby("InternetService")["ChurnFlag"].mean() * 100).sort_values(ascending=False)

    # Support coverage breakdown
    support_path = TABLES_DIR / "05_churn_by_support_coverage.csv"
    churn_by_support = {"labels": [], "values": []}
    if support_path.exists():
        sup = pd.read_csv(support_path)
        churn_by_support = {
            "labels": [str(x) for x in sup.iloc[:, 0]],
            "values": [round(float(x), 2) for x in sup["churn_rate_pct"]],
        }

    # Annualized revenue lost by contract
    rev_lost = (
        df[df["Churn"] == "Yes"]
        .groupby("Contract")["MonthlyCharges"]
        .sum()
        .mul(12)
        .sort_values(ascending=False)
    )

    # Top segment combinations
    seg_hotspots = []
    seg_path = TABLES_DIR / "07_highest_risk_segment_combinations.csv"
    if seg_path.exists():
        seg_df = pd.read_csv(seg_path).head(6)
        for _, r in seg_df.iterrows():
            seg_hotspots.append({
                "contract": str(r["Contract"]),
                "payment": str(r["PaymentMethod"]),
                "tenure": str(r["TenureBucket"]),
                "customers": int(r["customers"]),
                "churned": int(r["churned"]),
                "churn_rate_pct": round(float(r["churn_rate_pct"]), 1),
            })

    # Segment-level breakdown for interactive Contract filter in overview
    contract_profiles = {}
    for label, sub in [("All", df)] + [(c, df[df["Contract"] == c]) for c in by_contract.index]:
        churned_sub = sub[sub["Churn"] == "Yes"]
        contract_profiles[str(label)] = {
            "customers": int(len(sub)),
            "churned": int(sub["ChurnFlag"].sum()),
            "churn_rate_pct": round(float(sub["ChurnFlag"].mean() * 100), 1),
            "annual_revenue_lost": round(float(churned_sub["MonthlyCharges"].sum() * 12), 0),
            "avg_tenure": round(float(sub["tenure"].mean()), 1),
            "avg_monthly": round(float(sub["MonthlyCharges"].mean()), 2),
        }

    try:
        drivers = pd.read_csv(TABLES_DIR / "logistic_regression_drivers.csv")
        top = drivers.reindex(drivers["coefficient"].abs().sort_values(ascending=False).index).head(8)
        top_drivers = [
            {"feature": row["feature"], "coefficient": round(float(row["coefficient"]), 3)}
            for _, row in top.iterrows()
        ]
    except FileNotFoundError:
        top_drivers = []

    payload = {
        "kpis": kpis,
        "churn_by_tenure_bucket": _series_to_chart(by_tenure),
        "churn_by_contract": _series_to_chart(by_contract),
        "churn_by_payment_method": _series_to_chart(by_payment),
        "churn_by_internet": _series_to_chart(by_internet),
        "churn_by_support": churn_by_support,
        "revenue_lost_by_contract": _series_to_chart(rev_lost),
        "segment_hotspots": seg_hotspots,
        "contract_profiles": contract_profiles,
        "top_drivers": top_drivers,
        # Unrounded on purpose: the what-if slider multiplies this by customers x 12,
        # and the rounded KPI value made the dashboard drift ~$140 from the README.
        "avg_monthly_charge_churned": float(df.loc[df["Churn"] == "Yes", "MonthlyCharges"].mean()),
        "total_customers": kpis["total_customers"],
    }
    payload.update(_load_ml_payload(df))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"Dashboard data written to {OUT_PATH}")
    return payload


if __name__ == "__main__":
    run()

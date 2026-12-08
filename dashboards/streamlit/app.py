"""
Customer Churn Intelligence Workspace — Streamlit Application
=============================================================
Modern SaaS-style Phase 1 + Phase 2 churn intelligence dashboard powered by
models/churn_model.joblib, grouped SHAP attributions, and live cost-matrix
decision math.

Launch from the repository root:
    streamlit run dashboards/streamlit/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from churn_analysis import data_cleaning  # noqa: E402
from churn_ml import config, explain as ex  # noqa: E402
from churn_ml.business import BusinessAssumptions, break_even_probability  # noqa: E402
from churn_ml.predict import load_model, score_customers  # noqa: E402

# --- Page & Theme Setup -----------------------------------------------------
st.set_page_config(
    page_title="ChurnIQ — Customer Retention Workspace",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Iris-Indigo + Mint-Emerald + Warm-Terracotta SaaS Palette (zero black/navy)
INDIGO = "#635BFF"
INDIGO_SOFT = "#F1F0FF"
EMERALD = "#1FA88A"
EMERALD_SOFT = "#EAF8F4"
TERRACOTTA = "#E67E45"
TERRACOTTA_SOFT = "#FFF3EC"
CORAL = "#E25563"
CORAL_SOFT = "#FFF0F2"
INK = "#18181B"
MUTED = "#71717A"
BORDER = "#E4E4E7"

st.markdown(
    """
    <style>
      .stApp {
        background-color: #F8F9FB;
        color: #18181B;
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
      }
      .block-container {
        padding-top: 1.45rem !important;
        padding-bottom: 2rem !important;
        max-width: 1360px;
      }
      header[data-testid="stHeader"] {
        display: none !important;
      }
      h1, h2, h3, h4, [data-testid="stHeading"] {
        color: #18181B !important;
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif !important;
      }

      /* Top Navigation Bar */
      .brand-row {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        margin-bottom: 0.35rem;
      }
      .brand-mark {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        background: linear-gradient(135deg, #635BFF 0%, #8075FF 100%);
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.9rem;
        box-shadow: 0 2px 6px rgba(99, 91, 255, 0.28);
      }
      .brand-name {
        font-size: 1.02rem;
        font-weight: 700;
        color: #18181B;
        letter-spacing: -0.01em;
      }
      .brand-tag {
        font-size: 0.72rem;
        font-weight: 600;
        color: #635BFF;
        background: #F1F0FF;
        border: 1px solid #DFDCFF;
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
      }

      /* Top Radio styled as sleek workspace tabs */
      div[data-testid="stRadio"] > div[role="radiogroup"] {
        flex-direction: row;
        gap: 0.35rem;
        background: #FFFFFF;
        border: 1px solid #E4E4E7;
        padding: 0.28rem;
        border-radius: 10px;
        width: fit-content;
      }
      div[data-testid="stRadio"] > div[role="radiogroup"] label {
        padding: 0.38rem 0.9rem;
        border-radius: 7px;
        margin: 0 !important;
        cursor: pointer;
        font-size: 0.85rem;
        font-weight: 500;
        color: #52525B;
        transition: all 0.14s ease;
      }
      div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
        color: #18181B;
        background: #F4F4F5;
      }
      div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
        background: #F1F0FF !important;
        color: #5046E5 !important;
        font-weight: 600;
      }
      div[data-testid="stRadio"] > div[role="radiogroup"] label > div:first-child {
        display: none;
      }

      /* SaaS White Cards */
      .saas-card {
        background: #FFFFFF;
        border: 1px solid #E4E4E7;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(24, 24, 27, 0.03);
        margin-bottom: 0.75rem;
      }
      .kpi-lbl {
        font-size: 0.76rem;
        font-weight: 500;
        color: #71717A;
        display: flex;
        align-items: center;
        gap: 0.4rem;
      }
      .kpi-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
      }
      .kpi-val {
        font-size: 1.62rem;
        font-weight: 700;
        color: #18181B;
        margin: 0.25rem 0 0.14rem;
        letter-spacing: -0.02em;
        line-height: 1.15;
      }
      .kpi-sub {
        font-size: 0.75rem;
        color: #71717A;
      }

      .section-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #18181B;
        margin: 0;
      }
      .section-sub {
        font-size: 0.8rem;
        color: #71717A;
        margin: 0.1rem 0 0.6rem;
      }

      /* Container borders for chart cards */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E4E4E7 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 2px rgba(24, 24, 27, 0.03);
      }

      .decision-go {
        background: #EAF8F4;
        border: 1px solid #BCE9DD;
        border-left: 4px solid #1FA88A;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        color: #0E5A49;
        font-size: 0.88rem;
      }
      .decision-no {
        background: #FFF3EC;
        border: 1px solid #FAD3BC;
        border-left: 4px solid #E67E45;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        color: #7C3813;
        font-size: 0.88rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Cached Loaders ---------------------------------------------------------
@st.cache_resource
def get_model_and_background():
    model, meta = load_model()
    bg_path = config.MODELS_DIR / "shap_background.csv"
    bg = pd.read_csv(bg_path) if bg_path.exists() else None
    return model, meta, bg


@st.cache_data
def load_artifacts():
    cleaned = pd.read_csv(config.CLEAN_CSV)
    metrics = json.loads((config.ML_DIR / "metrics.json").read_text(encoding="utf-8"))
    kpis = json.loads((ROOT / "outputs" / "analysis" / "tables" / "kpi_summary.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(config.ML_TABLES / "customer_risk_scores.csv")
    curve = pd.read_csv(config.ML_TABLES / "threshold_curve_oof.csv")
    strat = pd.read_csv(config.ML_TABLES / "strategy_comparison_test.csv")
    cv_comp = pd.read_csv(config.ML_TABLES / "cv_model_comparison.csv")
    test_comp = pd.read_csv(config.ML_TABLES / "test_metrics_all_models.csv")
    group_chk = pd.read_csv(config.ML_TABLES / "group_check_test.csv")
    cw_exp = pd.read_csv(config.ML_TABLES / "class_weight_experiment.csv")
    return {
        "cleaned": cleaned,
        "metrics": metrics,
        "kpis": kpis,
        "scores": scores,
        "curve": curve,
        "strat": strat,
        "cv_comp": cv_comp,
        "test_comp": test_comp,
        "group_chk": group_chk,
        "cw_exp": cw_exp,
    }


def kpi_card(col, label: str, value: str, sub: str, dot_color: str = INDIGO) -> None:
    col.markdown(
        f"""
        <div class="saas-card">
          <div class="kpi-lbl"><span class="kpi-dot" style="background:{dot_color};"></span>{label}</div>
          <div class="kpi-val">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_saas_fig(fig: go.Figure, height: int = 330, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#3F3F46", family="Segoe UI, Arial, sans-serif", size=12),
        height=height,
        margin=margin or dict(l=12, r=18, t=20, b=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E4E4E7", tickfont=dict(color="#71717A"), title_font=dict(color="#52525B"))
    fig.update_yaxes(gridcolor="#F4F4F5", linecolor="#E4E4E7", tickfont=dict(color="#71717A"), title_font=dict(color="#52525B"))
    return fig


def recommend_playbook(row: pd.Series) -> str:
    drivers = " ".join(str(row.get(c, "")) for c in ("risk_driver_1", "risk_driver_2", "risk_driver_3")).lower()
    contract = str(row.get("contract", row.get("Contract", ""))).lower()
    actions = []
    if "month-to-month" in contract or "contract type" in drivers:
        actions.append("1-Yr Contract Upgrade")
    if "electronic check" in drivers:
        actions.append("Autopay Credit")
    if "fiber optic" in drivers:
        actions.append("Tech Support Trial")
    if not actions:
        actions.append("Targeted Loyalty Offer")
    return " + ".join(actions[:2])


# --- Load Data & Top Workspace Bar ------------------------------------------
model, meta, shap_bg = get_model_and_background()
art = load_artifacts()
M = art["metrics"]
K = art["kpis"]

top_left, top_right = st.columns([2.2, 1.0])
with top_left:
    st.markdown(
        f"""
        <div class="brand-row">
          <span class="brand-mark">CI</span>
          <span class="brand-name">ChurnIQ Workspace</span>
          <span class="brand-tag">ROC-AUC {M['test']['roc_auc'][0]:.3f} &middot; Cost Cutoff {M['threshold']['threshold']:.0%}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Workspace",
        ["Overview", "Accounts & Risk Map", "Live Scorer & SHAP", "Diagnostics"],
        horizontal=True,
        label_visibility="collapsed",
    )

with top_right:
    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
    pop_col, rst_col = st.columns([1.35, 0.95])
    with pop_col:
        with st.popover("Economics & Cost Matrix", width="stretch"):
            st.caption("Adjust retention assumptions to recompute break-even probabilities & account priorities live.")
            offer_cost = st.slider("Offer Cost C ($)", 5, 100, int(M["assumptions"]["offer_cost"]), 5)
            save_rate_pct = st.slider("Save Rate s (%)", 5, 50, int(M["assumptions"]["save_rate"] * 100), 1)
            gross_margin_pct = st.slider("Gross Margin (%)", 20, 80, int(M["assumptions"]["gross_margin"] * 100), 5)
            horizon_months = st.slider("Horizon (months)", 6, 24, int(M["assumptions"]["horizon_months"]), 3)
    with rst_col:
        st.markdown(
            f"<div style='padding-top:0.45rem;font-size:0.82rem;color:#52525B;white-space:nowrap;'>"
            f"<strong>${offer_cost}</strong> offer &middot; <strong>{save_rate_pct}%</strong> save</div>",
            unsafe_allow_html=True,
        )

assumptions = BusinessAssumptions(
    offer_cost=float(offer_cost),
    save_rate=save_rate_pct / 100.0,
    gross_margin=gross_margin_pct / 100.0,
    horizon_months=int(horizon_months),
)

# Compute dynamic active base economics once
sc_all = art["scores"].copy()
act_df = sc_all[sc_all["currently_active"] == True].copy()  # noqa: E712
act_df["customer_value_usd"] = assumptions.customer_value(act_df["monthly_charges"]).round(2)
act_df["expected_net_benefit_usd"] = (
    act_df["churn_probability"] * assumptions.save_rate * act_df["customer_value_usd"] - assumptions.offer_cost
).round(2)
act_df["churn_risk_pct"] = (act_df["churn_probability"] * 100).round(1)
act_df["contact_recommended"] = act_df["expected_net_benefit_usd"] > 0
act_df["recommended_action"] = act_df.apply(recommend_playbook, axis=1)
rec_df = act_df[act_df["contact_recommended"]].sort_values("expected_net_benefit_usd", ascending=False)


# ============================================================================
# VIEW 1: OVERVIEW
# ============================================================================
if page == "Overview":
    st.markdown(
        f"<h2 style='margin:0.2rem 0 0.05rem;font-weight:700;'>Overview</h2>"
        f"<p class='section-sub'>{K['total_customers']:,} customers &middot; {K['churn_rate_pct']:.1f}% historical churn &middot; Logistic regression (log-tenure) &middot; {len(rec_df):,} active leads above break-even</p>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    kpi_card(k1, "Total Customer Base", f"{K['total_customers']:,}", f"{len(act_df):,} currently active", INDIGO)
    kpi_card(k2, "Annual Revenue Lost", f"${K['annual_revenue_lost_to_churn']:,.0f}", f"{K['churned_customers']:,} churned ({K['churn_rate_pct']:.1f}%)", CORAL)
    kpi_card(k3, "Model Net Benefit / 1K", f"${M['business_test']['net_benefit_per_1000'][0]:,.0f}", f"+${next(r for r in M['business_test']['model_vs'] if r['model_minus'].startswith('Rule: all month'))['diff_per_1000']:,.0f} vs. best rule", EMERALD)
    kpi_card(k4, "Cost-Optimal Cutoff", f"{M['threshold']['threshold']:.0%}", f"{M['test']['at_threshold']['recall'][0]*100:.0f}% recall · {M['test']['at_threshold']['precision'][0]*100:.0f}% precision", INDIGO)
    kpi_card(k5, "Call-List Net Value", f"${rec_df['expected_net_benefit_usd'].sum():,.0f}", f"{len(rec_df):,} leads at ${offer_cost} offer", TERRACOTTA)

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        with st.container(border=True):
            h_l, h_r = st.columns([1.4, 1.0])
            with h_l:
                st.markdown("<div class='section-title'>Segment Churn Breakdown</div><div class='section-sub'>Descriptive SQL cohort rates</div>", unsafe_allow_html=True)
            with h_r:
                dim = st.selectbox("Dimension", ["Contract", "TenureBucket", "PaymentMethod", "InternetService"], label_visibility="collapsed")
            df_clean = art["cleaned"]
            seg = df_clean.groupby(dim, observed=True)["ChurnFlag"].agg(rate=lambda s: s.mean() * 100, n="count").reset_index()
            if dim != "TenureBucket":
                seg = seg.sort_values("rate", ascending=False)
            bar_cols = [INDIGO if r >= 35 else (TERRACOTTA if r >= 20 else EMERALD) for r in seg["rate"]]
            fig_seg = go.Figure(go.Bar(
                x=seg[dim], y=seg["rate"],
                marker_color=bar_cols,
                text=seg["rate"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
                textfont=dict(color=INK),
                customdata=seg["n"],
                hovertemplate="%{x}: %{y:.1f}% churn (n=%{customdata:,})<extra></extra>",
            ))
            fig_seg.update_layout(yaxis_title="Churn Rate (%)", xaxis_title="", yaxis_range=[0, seg["rate"].max() * 1.24])
            style_saas_fig(fig_seg, height=295)
            st.plotly_chart(fig_seg, width="stretch", theme=None)

    with col_right:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Top Churn Drivers (SHAP Share)</div><div class='section-sub'>Share of model signal across held-out test customers</div>", unsafe_allow_html=True)
            shap_df = pd.DataFrame(M["shap"]["top_features"][:7]).sort_values("share_of_total", ascending=True)
            shap_df["share_pct"] = shap_df["share_of_total"] * 100
            fig_shap = go.Figure(go.Bar(
                x=shap_df["share_pct"], y=shap_df["label"], orientation="h",
                marker_color=[EMERALD if i < 4 else INDIGO for i in range(len(shap_df))],
                text=shap_df["share_pct"].map(lambda v: f"{v:.1f}%"),
                textposition="outside",
                textfont=dict(color=INK),
                cliponaxis=False,
            ))
            fig_shap.update_layout(xaxis_title="Share of SHAP Signal (%)", yaxis_title="", xaxis_range=[0, shap_df["share_pct"].max() * 1.32])
            style_saas_fig(fig_shap, height=295, margin=dict(l=10, r=48, t=12, b=10))
            st.plotly_chart(fig_shap, width="stretch", theme=None)

    c_bot_l, c_bot_r = st.columns(2)
    with c_bot_l:
        with st.container(border=True):
            st.markdown(
                f"<div class='section-title'>Net Benefit vs. Probability Threshold</div>"
                f"<div class='section-sub'>Peak payoff across {M['threshold']['plateau_low']:.0%}&ndash;{M['threshold']['plateau_high']:.0%} vs. 0.50 default cutoff</div>",
                unsafe_allow_html=True,
            )
            curve = art["curve"].copy()
            curve["smooth_nb"] = curve["net_benefit_per_1000"].rolling(5, center=True, min_periods=1).mean()
            fig_curve = go.Figure()
            fig_curve.add_vrect(x0=M["threshold"]["plateau_low"], x1=M["threshold"]["plateau_high"], fillcolor=EMERALD, opacity=0.14, line_width=0)
            fig_curve.add_trace(go.Scatter(x=curve["threshold"], y=curve["smooth_nb"], mode="lines", line=dict(color=INDIGO, width=3), fill="tozeroy", fillcolor="rgba(99, 91, 255, 0.09)"))
            fig_curve.add_vline(x=M["threshold"]["threshold"], line_color=EMERALD, line_width=2, annotation_text=f"{M['threshold']['threshold']:.2f} optimal", annotation_position="bottom right", annotation_font_color="#0E5A49")
            fig_curve.add_vline(x=0.50, line_color=TERRACOTTA, line_dash="dash", line_width=1.6, annotation_text="0.50 default", annotation_position="top right", annotation_font_color=TERRACOTTA)
            fig_curve.add_annotation(x=0.26, y=curve["smooth_nb"].max() * 1.07, text=f"Optimal plateau ({M['threshold']['plateau_low']:.0%}-{M['threshold']['plateau_high']:.0%})", showarrow=False, font=dict(size=11, color="#0E5A49"))
            fig_curve.update_layout(xaxis_title="Decision Cutoff", yaxis_title="Net Benefit / 1,000 ($)", yaxis_range=[0, curve["smooth_nb"].max() * 1.18])
            style_saas_fig(fig_curve, height=290, margin=dict(l=12, r=20, t=24, b=12))
            st.plotly_chart(fig_curve, width="stretch", theme=None)

    with c_bot_r:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Targeting Strategy Uplift (Test Set)</div><div class='section-sub'>Net benefit per 1,000 customers under baseline assumptions</div>", unsafe_allow_html=True)
            sdf = art["strat"][art["strat"]["strategy"] != "Do nothing"].copy()
            cols = [
                "#D4D4D8" if "Oracle" in s else (EMERALD if ("cost-optimal" in s or "value-aware" in s) else (TERRACOTTA if "0.50" in s else INDIGO))
                for s in sdf["strategy"]
            ]
            fig_strat = go.Figure(go.Bar(
                x=sdf["net_benefit_per_1000"], y=sdf["strategy"], orientation="h",
                marker_color=cols,
                text=sdf["net_benefit_per_1000"].map(lambda v: f"${v:,.0f}"),
                textposition="outside",
                textfont=dict(color=INK),
                cliponaxis=False,
            ))
            fig_strat.update_layout(xaxis_title="Net Benefit / 1,000 ($)", yaxis_title="", xaxis_range=[0, sdf["net_benefit_per_1000"].max() * 1.28])
            style_saas_fig(fig_strat, height=290, margin=dict(l=10, r=62, t=18, b=12))
            st.plotly_chart(fig_strat, width="stretch", theme=None)


# ============================================================================
# VIEW 2: ACCOUNTS & RISK MAP (Inspired by clean SaaS Account Book layout)
# ============================================================================
elif page == "Accounts & Risk Map":
    h_a, h_b = st.columns([2.2, 1.0])
    with h_a:
        st.markdown(
            f"<h2 style='margin:0.2rem 0 0.05rem;font-weight:700;'>Accounts</h2>"
            f"<p class='section-sub'>{len(act_df):,} active accounts &middot; {len(rec_df):,} recommended for outreach &middot; ${rec_df['expected_net_benefit_usd'].sum():,.0f} total expected net value</p>",
            unsafe_allow_html=True,
        )
    with h_b:
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "Export Priority Call List CSV",
            data=rec_df.to_csv(index=False).encode("utf-8"),
            file_name="retention_call_list_dynamic.csv",
            mime="text/csv",
            width="stretch",
        )

    f1, f2, f3, f4 = st.columns([1.7, 0.9, 1.0, 0.75])
    search_q = f1.text_input("Search", placeholder="Search customer ID, contract, or SHAP cause...", label_visibility="collapsed")
    tier_choice = f2.selectbox("Risk Tier", ["All Tiers", "High", "Medium", "Low"], label_visibility="collapsed")
    contract_choice = f3.selectbox("Contract", ["All Contracts", "Month-to-month", "One year", "Two year"], label_visibility="collapsed")
    only_rec = f4.checkbox("Positive ROI only", value=False)

    view = act_df.copy()
    if tier_choice != "All Tiers":
        view = view[view["risk_tier"] == tier_choice]
    if contract_choice != "All Contracts":
        view = view[view["contract"] == contract_choice]
    if only_rec:
        view = view[view["contact_recommended"]]
    if search_q.strip():
        q = search_q.strip().lower()
        view = view[
            view["customerID"].str.lower().str.contains(q)
            | view["risk_driver_1"].str.lower().str.contains(q)
            | view["risk_driver_2"].str.lower().str.contains(q)
            | view["contract"].str.lower().str.contains(q)
        ]

    # Left: Bubble Map (Health Score vs Monthly Revenue, sized by tenure) | Right: Top Priority Queue
    map_col, list_col = st.columns([1.2, 1.05])
    with map_col:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Retention Health vs. Monthly Revenue</div><div class='section-sub'>Bubble size shows tenure; health score = 100 &minus; churn probability (%)</div>", unsafe_allow_html=True)
            sample = view.sample(min(600, len(view)), random_state=42) if len(view) > 600 else view
            sample = sample.copy()
            sample["health_score"] = (1.0 - sample["churn_probability"]) * 100
            tier_palette = {"Low": EMERALD, "Medium": TERRACOTTA, "High": INDIGO}
            fig_bub = go.Figure()
            for tier_name, tier_lbl in [("Low", "Healthy (Low Risk)"), ("Medium", "Needs Attention (Medium)"), ("High", "At Risk (High)")]:
                sub = sample[sample["risk_tier"] == tier_name]
                if sub.empty:
                    continue
                fig_bub.add_trace(go.Scatter(
                    x=sub["health_score"],
                    y=sub["monthly_charges"],
                    mode="markers",
                    name=tier_lbl,
                    marker=dict(
                        size=np.clip(sub["tenure_months"] * 0.32 + 6, 7, 26),
                        color=tier_palette[tier_name],
                        opacity=0.72,
                        line=dict(width=0.6, color="#FFFFFF"),
                    ),
                    customdata=np.stack([sub["customerID"], sub["churn_probability"] * 100, sub["expected_net_benefit_usd"]], axis=-1),
                    hovertemplate="<b>%{customdata[0]}</b><br>Health: %{x:.1f}<br>Monthly: $%{y:.2f}<br>Churn Risk: %{customdata[1]:.1f}%<br>Exp. Benefit: $%{customdata[2]:.2f}<extra></extra>",
                ))
            fig_bub.update_layout(
                xaxis_title="Customer Health Score (100 = Lowest Churn Risk)",
                yaxis_title="Monthly Revenue ($)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            style_saas_fig(fig_bub, height=370, margin=dict(l=12, r=16, t=35, b=12))
            st.plotly_chart(fig_bub, width="stretch", theme=None)

    with list_col:
        with st.container(border=True):
            st.markdown(f"<div class='section-title'>Priority Retention Queue</div><div class='section-sub'>Top accounts by expected net benefit ({len(rec_df):,} positive ROI)</div>", unsafe_allow_html=True)
            top_q = view.sort_values("expected_net_benefit_usd", ascending=False).head(12)[
                ["customerID", "churn_risk_pct", "expected_net_benefit_usd", "recommended_action"]
            ]
            st.dataframe(
                top_q,
                width="stretch",
                hide_index=True,
                height=355,
                column_config={
                    "customerID": "Account",
                    "churn_risk_pct": st.column_config.ProgressColumn("Risk", format="%.0f%%", min_value=0.0, max_value=100.0),
                    "expected_net_benefit_usd": st.column_config.NumberColumn("Net Gain", format="$%.2f"),
                    "recommended_action": st.column_config.TextColumn("Playbook", width="medium"),
                },
            )

    with st.container(border=True):
        tab_book, tab_upload = st.tabs([f"All Filtered Accounts ({len(view):,})", "Batch CSV Upload & Score"])
        with tab_book:
            book_cols = [
                "customerID", "contract", "tenure_months", "monthly_charges", "churn_risk_pct",
                "risk_tier", "expected_net_benefit_usd", "risk_driver_1", "risk_driver_2", "recommended_action",
            ]
            st.dataframe(
                view.sort_values("expected_net_benefit_usd", ascending=False)[book_cols].head(500),
                width="stretch",
                hide_index=True,
                column_config={
                    "churn_risk_pct": st.column_config.ProgressColumn("Churn Prob", format="%.1f%%", min_value=0.0, max_value=100.0),
                    "monthly_charges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                    "expected_net_benefit_usd": st.column_config.NumberColumn("Exp. Net Benefit", format="$%.2f"),
                },
            )
        with tab_upload:
            raw_mode = st.checkbox("Input CSV is in raw IBM Telco format (apply data_cleaning.clean first)", value=True)
            uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
            if uploaded is not None:
                raw_df = pd.read_csv(uploaded)
                proc_df = data_cleaning.clean(raw_df) if raw_mode else raw_df
                scored_batch = score_customers(proc_df, model=model, meta=meta, assumptions=assumptions, explain=True)
                st.success(f"Scored {len(scored_batch):,} customers cleanly.")
                st.dataframe(scored_batch.head(200), width="stretch", hide_index=True)
                st.download_button(
                    "Download Scored CSV",
                    data=scored_batch.to_csv(index=False).encode("utf-8"),
                    file_name="scored_customers.csv",
                    mime="text/csv",
                )


# ============================================================================
# VIEW 3: LIVE SCORER & SHAP
# ============================================================================
elif page == "Live Scorer & SHAP":
    st.markdown(
        "<h2 style='margin:0.2rem 0 0.05rem;font-weight:700;'>Live Customer Scorer &amp; SHAP</h2>"
        "<p class='section-sub'>Simulate an individual customer profile to inspect calibrated churn probability, break-even economics, and live SHAP drivers.</p>",
        unsafe_allow_html=True,
    )

    presets = {
        "High-Risk: New Month-to-Month Fiber": dict(
            Contract="Month-to-month", tenure=2, InternetService="Fiber optic", PaymentMethod="Electronic check",
            OnlineSecurity="No", TechSupport="No", OnlineBackup="No", DeviceProtection="No",
            StreamingTV="Yes", StreamingMovies="Yes", PhoneService="Yes", MultipleLines="Yes",
            PaperlessBilling="Yes", Partner="No", Dependents="No", MonthlyCharges=99.65,
        ),
        "Borderline: 10-Month DSL Auto-Pay": dict(
            Contract="Month-to-month", tenure=10, InternetService="DSL", PaymentMethod="Bank transfer (automatic)",
            OnlineSecurity="Yes", TechSupport="No", OnlineBackup="No", DeviceProtection="Yes",
            StreamingTV="No", StreamingMovies="No", PhoneService="Yes", MultipleLines="No",
            PaperlessBilling="Yes", Partner="Yes", Dependents="No", MonthlyCharges=58.50,
        ),
        "Healthy: Loyal 2-Year Bundled": dict(
            Contract="Two year", tenure=60, InternetService="DSL", PaymentMethod="Credit card (automatic)",
            OnlineSecurity="Yes", TechSupport="Yes", OnlineBackup="Yes", DeviceProtection="Yes",
            StreamingTV="Yes", StreamingMovies="No", PhoneService="Yes", MultipleLines="Yes",
            PaperlessBilling="No", Partner="Yes", Dependents="Yes", MonthlyCharges=82.00,
        ),
    }

    with st.container(border=True):
        preset_choice = st.selectbox("Load Preset Profile", list(presets.keys()), index=0)
        p = presets[preset_choice]
        with st.form("live_scorer_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(p["Contract"]))
                tenure = st.slider("Tenure (months)", 0, 72, int(p["tenure"]))
                payment = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(p["PaymentMethod"]),
                )
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if p["PaperlessBilling"] == "Yes" else 1)
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=130.0, value=float(p["MonthlyCharges"]), step=1.0)
            with c2:
                internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(p["InternetService"]))
                online_sec = st.selectbox("Online Security", ["Yes", "No"], index=0 if p["OnlineSecurity"] == "Yes" else 1)
                tech_sup = st.selectbox("Tech Support", ["Yes", "No"], index=0 if p["TechSupport"] == "Yes" else 1)
                online_bak = st.selectbox("Online Backup", ["Yes", "No"], index=0 if p["OnlineBackup"] == "Yes" else 1)
                dev_prot = st.selectbox("Device Protection", ["Yes", "No"], index=0 if p["DeviceProtection"] == "Yes" else 1)
            with c3:
                phone = st.selectbox("Phone Service", ["Yes", "No"], index=0 if p["PhoneService"] == "Yes" else 1)
                multi = st.selectbox("Multiple Lines", ["Yes", "No"], index=0 if p["MultipleLines"] == "Yes" else 1)
                tv = st.selectbox("Streaming TV", ["Yes", "No"], index=0 if p["StreamingTV"] == "Yes" else 1)
                movies = st.selectbox("Streaming Movies", ["Yes", "No"], index=0 if p["StreamingMovies"] == "Yes" else 1)
                partner = st.selectbox("Has Partner", ["Yes", "No"], index=0 if p["Partner"] == "Yes" else 1)
                dependents = st.selectbox("Has Dependents", ["Yes", "No"], index=0 if p["Dependents"] == "Yes" else 1)
            st.form_submit_button("Score Customer & Explain", type="primary", width="stretch")

    cust_df = pd.DataFrame([{
        "customerID": "SIM-0001",
        "Partner": partner, "Dependents": dependents,
        "PhoneService": phone, "MultipleLines": multi,
        "InternetService": internet, "OnlineSecurity": online_sec,
        "OnlineBackup": online_bak, "DeviceProtection": dev_prot,
        "TechSupport": tech_sup, "StreamingTV": tv, "StreamingMovies": movies,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "tenure": tenure, "MonthlyCharges": monthly_charges,
    }])

    scored = score_customers(cust_df, model=model, meta=meta, assumptions=assumptions, explain=True).iloc[0]
    grp_shap, _, _ = ex.explain_grouped(model, cust_df, background=shap_bg)
    prob = float(scored["churn_probability"])
    cust_val = float(scored["customer_value_usd"])
    exp_nb = float(scored["expected_net_benefit_usd"])
    be_prob = float(break_even_probability(cust_val, assumptions))

    r_left, r_right = st.columns([1.0, 1.35])
    with r_left:
        with st.container(border=True):
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 34, "color": INK}},
                title={"text": f"Predicted Churn Risk ({scored['risk_tier']} Tier)", "font": {"size": 15, "color": INK}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": MUTED},
                    "bar": {"color": INDIGO if prob >= 0.5 else (TERRACOTTA if prob >= be_prob else EMERALD)},
                    "steps": [
                        {"range": [0, min(100, be_prob * 100)], "color": EMERALD_SOFT},
                        {"range": [min(100, be_prob * 100), 50], "color": TERRACOTTA_SOFT},
                        {"range": [50, 100], "color": INDIGO_SOFT},
                    ],
                    "threshold": {"line": {"color": CORAL, "width": 3}, "thickness": 0.8, "value": min(100, be_prob * 100)},
                },
            ))
            fig_g.update_layout(template="plotly_white", paper_bgcolor="#FFFFFF", font=dict(color=INK), height=265, margin=dict(l=35, r=35, t=45, b=10))
            st.plotly_chart(fig_g, width="stretch", theme=None)

            if exp_nb > 0:
                st.markdown(
                    f"""
                    <div class="decision-go">
                      <strong>CONTACT RECOMMENDED</strong><br>
                      Expected Net Benefit: <strong>+${exp_nb:,.2f}</strong> &nbsp;|&nbsp;
                      Margin Value: <strong>${cust_val:,.0f}</strong><br>
                      Break-even probability: <strong>{be_prob:.1%}</strong> (actual {prob:.1%})<br>
                      <em>Playbook:</em> {recommend_playbook(scored.to_frame().T.assign(Contract=contract).iloc[0])}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="decision-no">
                      <strong>DO NOT CONTACT (Below Break-Even)</strong><br>
                      Expected Net Benefit: <strong>-${abs(exp_nb):,.2f}</strong> &nbsp;|&nbsp;
                      Margin Value: <strong>${cust_val:,.0f}</strong><br>
                      Needs &ge; <strong>{be_prob:.1%}</strong> churn probability to justify a ${assumptions.offer_cost:.0f} offer.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with r_right:
        with st.container(border=True):
            s_row = grp_shap.iloc[0]
            attr = pd.DataFrame({
                "feature": [config.FEATURE_LABELS.get(f, f) for f in s_row.index],
                "shap_log_odds": s_row.values,
            })
            attr["abs_val"] = attr["shap_log_odds"].abs()
            attr = attr.sort_values("abs_val", ascending=True).tail(10)
            fig_attr = go.Figure(go.Bar(
                x=attr["shap_log_odds"],
                y=attr["feature"],
                orientation="h",
                marker_color=[INDIGO if v > 0 else EMERALD for v in attr["shap_log_odds"]],
                text=attr["shap_log_odds"].map(lambda v: f"{v:+.2f}"),
                textposition="outside",
                textfont=dict(color=INK),
                cliponaxis=False,
            ))
            fig_attr.add_vline(x=0, line_color="#A1A1AA", line_width=1)
            xmin = min(0.0, float(attr["shap_log_odds"].min())) * 1.28 - 0.15
            xmax = max(0.0, float(attr["shap_log_odds"].max())) * 1.28 + 0.15
            fig_attr.update_layout(
                title=dict(text="Grouped SHAP Attribution (Indigo = Risk, Emerald = Protects)", font=dict(color=INK, size=14)),
                xaxis_title="SHAP contribution to log-odds of churn",
                yaxis_title="",
                xaxis_range=[xmin, xmax],
            )
            style_saas_fig(fig_attr, height=405, margin=dict(l=10, r=55, t=48, b=12))
            st.plotly_chart(fig_attr, width="stretch", theme=None)


# ============================================================================
# VIEW 4: DIAGNOSTICS & FAIRNESS
# ============================================================================
else:
    st.markdown(
        "<h2 style='margin:0.2rem 0 0.05rem;font-weight:700;'>Model Diagnostics &amp; Fairness Audit</h2>"
        "<p class='section-sub'>Cross-validation benchmarks, calibration checks, leakage guards, and post-hoc subgroup parity on the held-out test split.</p>",
        unsafe_allow_html=True,
    )
    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Held-Out Test Set Model Comparison</div>", unsafe_allow_html=True)
            st.dataframe(art["test_comp"], width="stretch", hide_index=True)
        with st.container(border=True):
            st.markdown("<div class='section-title'>Class Weighting &amp; Calibration Check</div>", unsafe_allow_html=True)
            st.dataframe(art["cw_exp"], width="stretch", hide_index=True)
    with d2:
        with st.container(border=True):
            st.markdown(
                f"<div class='section-title'>Subgroup Fairness Audit (Threshold {M['threshold']['threshold']:.2f})</div>"
                "<div class='section-sub'>Protected attributes excluded from training; checked post-hoc on test set</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(art["group_chk"], width="stretch", hide_index=True)
        with st.container(border=True):
            st.markdown("<div class='section-title'>Leakage &amp; Collinearity Diagnostics</div>", unsafe_allow_html=True)
            dg = M["diagnostics"]
            diag_tbl = pd.DataFrame([
                {"Check": "corr(TotalCharges, tenure x MonthlyCharges)", "Result": f"{dg['corr_total_vs_tenure_x_monthly']:.4f}", "Verdict": "Collinear, not leaky"},
                {"Check": "Best single-feature OOF AUC (tenure)", "Result": f"{dg['best_single_feature_auc']:.3f}", "Verdict": "Healthy (no target leak)"},
                {"Check": "Shuffled-label OOF AUC", "Result": f"{dg['shuffled_label_auc']:.3f}", "Verdict": "No preprocessing leakage"},
                {"Check": "MonthlyCharges R^2 from service flags (VIF)", "Result": f"{dg['r2_price_from_services']:.4f} (VIF {dg['vif_monthly_charges']:.0f})", "Verdict": "Excluded as price list"},
            ])
            st.dataframe(diag_tbl, width="stretch", hide_index=True)

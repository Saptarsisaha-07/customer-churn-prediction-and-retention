"""Documents must quote numbers that match the pipeline output, and agree with each other.

These tests exist because prose is written by hand (or generated from a template) and can
drift from the results: a stale figure, a $1 rounding mismatch between two documents, a path
that no longer exists.  They run against outputs/ml/metrics.json and outputs/tables/.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.docs
ROOT = Path(__file__).resolve().parents[1]
usd = lambda x: f"${x:,.0f}"
pct = lambda x, nd=0: f"{100 * x:.{nd}f}%"


def _read(rel: str) -> str:
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not generated yet")
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def facts(metrics_json):
    M = metrics_json
    T, TH, S, BT = M["test"], M["threshold"], M["sensitivity"], M["business_test"]
    rule = next(r for r in BT["model_vs"] if r["model_minus"] == "Rule: all month-to-month customers")
    return {"roc": f"{T['roc_auc'][0]:.3f}", "roc_ci": f"{T['roc_auc'][1]:.3f}-{T['roc_auc'][2]:.3f}", "pr": f"{T['pr_auc'][0]:.3f}",
            "thr": pct(TH["threshold"]), "nb": usd(BT["net_benefit_per_1000"][0]),
            "nb_ci": f"{usd(BT['net_benefit_per_1000'][1])}", "vs_rule": usd(rule["diff_per_1000"]),
            "breakeven": pct(S["breakeven_save_rate"], 1), "call": f"{M['scoring']['call_list_size']:,}",
            "recall": pct(T["at_threshold"]["recall"][0]), "precision": pct(T["at_threshold"]["precision"][0])}


@pytest.mark.parametrize("doc", ["README.md", "reports/business_summary.md", "reports/model_card.md"])
def test_core_numbers_match_metrics(doc, facts):
    text = _read(doc)
    for key in ["roc", "pr", "thr", "nb"]:
        assert facts[key] in text, f"{doc}: {key} = {facts[key]!r} not found"


def test_readme_quotes_every_headline_number(facts):
    text = _read("README.md")
    for key, token in facts.items():
        assert token in text, f"README does not contain {key} = {token!r}"


def test_headline_dollar_figure_is_identical_in_every_document(facts):
    """Regression: two documents once printed $13,891 and $13,892 for the same number."""
    for doc in ["README.md", "reports/business_summary.md", "reports/model_card.md", "reports/retention_playbook.md"]:
        assert facts["nb"] in _read(doc), f"{doc} does not contain {facts['nb']}"
    for doc in ["README.md", "reports/business_summary.md", "reports/model_card.md", "reports/retention_playbook.md"]:
        near = {usd(json.loads((ROOT / 'outputs/ml/metrics.json').read_text(encoding='utf-8'))['business_test']['net_benefit_per_1000'][0] + d) for d in (-1, 1)}
        assert not any(n in _read(doc) for n in near), f"{doc} quotes a near-miss of the headline figure"


def test_playbook_phase1_numbers_match_tables():
    text = _read("reports/retention_playbook.md")
    k = json.loads((ROOT / "outputs" / "analysis" / "dashboard_data.json").read_text(encoding="utf-8"))["kpis"]
    con = pd.read_csv(ROOT / "outputs/analysis/tables/02_churn_rate_by_contract.csv").set_index("Contract")["churn_rate_pct"]
    for token in [f"{k['churn_rate_pct']}%", f"${k['annual_revenue_lost_to_churn']:,.0f}", f"${k['annual_revenue_saved_at_scenario_cut']:,.0f}",
                  f"${k['avg_revenue_per_customer_to_date_usd']:,.0f}", f"{con['Month-to-month']:.1f}%", f"{con['One year']:.1f}%"]:
        assert token in text, f"playbook missing {token}"


def test_playbook_model_section_matches_metrics(facts):
    text = _read("reports/retention_playbook.md")
    for key in ["roc", "thr", "nb", "vs_rule", "call"]:
        assert facts[key] in text, key


def test_readme_paths_in_structure_block_exist():
    text = _read("README.md")
    block = re.search(r"## Repository structure\n\n```\n(.*?)```", text, re.S).group(1)
    for line in block.splitlines():
        path = line.split()[0].rstrip("/")
        if "*" in path or not path:
            continue
        assert (ROOT / path).exists(), f"README lists {path} but it does not exist"


def test_readme_links_and_images_resolve():
    text = _read("README.md")
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text) + re.findall(r'src="([^"]+)"', text)
    for t in targets:
        if t.startswith(("http://", "https://", "mailto:")):
            continue
        assert (ROOT / t).exists(), f"README links to missing file: {t}"


def test_business_summary_pdf_is_exactly_one_page():
    path = ROOT / "reports" / "business_summary.pdf"
    if not path.exists():
        pytest.skip("run scripts/build_reports.py")
    assert len(re.findall(rb"/Type\s*/Page(?!s)", path.read_bytes())) == 1


def test_notebook_is_executed_and_reproduces_the_pipeline():
    path = ROOT / "notebooks" / "01_churn_prediction_end_to_end.ipynb"
    if not path.exists():
        pytest.skip("notebook not built")
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c.get("outputs") is not None for c in code)
    assert not [o for c in code for o in c["outputs"] if o["output_type"] == "error"]
    last = "".join("".join(o.get("text", "")) for o in code[-1]["outputs"])
    assert "REPRODUCIBILITY CHECK - all" in last and "MISMATCH" not in last


def test_readme_all_tables_and_stats_match_outputs(metrics_json):
    """Every table row and comparison metric in README.md must match metrics.json and CSVs."""
    text = _read("README.md")
    M = metrics_json
    T = M["test"]
    chal = M["cv"]["challenger"]

    # 1. Held-out test metrics for EVERY model (including XGBoost, LightGBM, Random Forest)
    test_df = pd.read_csv(ROOT / "outputs/ml/tables/test_metrics_all_models.csv")
    for r in test_df.itertuples():
        expected = f"| {r.model} | {r.roc_auc:.4f} | {r.pr_auc:.4f} | {r.brier:.4f} |"
        assert expected in text, f"README test-metrics row mismatch: {expected}"

    # 2. Paired bootstrap against challenger (sign & magnitude) and CV folds better
    pb = pd.read_csv(ROOT / "outputs/ml/tables/test_paired_bootstrap.csv")
    ch_row = pb[(pb["final_vs"] != "Logistic regression (naive baseline)") & (pb["metric"] == "pr_auc")].iloc[0]
    assert f"{ch_row['diff']:+.4f}" in text, f"README missing paired PR-AUC diff {ch_row['diff']:+.4f}"
    assert f"{ch_row['ci_low']:+.4f} to {ch_row['ci_high']:+.4f}" in text

    from churn_ml.models import MODEL_LABELS
    sel = pd.DataFrame(M["cv"]["selection_table"]).set_index("model")
    folds_str = str(sel.loc[MODEL_LABELS[chal], "folds_better_than_baseline"])
    assert f"{folds_str} folds" in text, f"README missing CV folds comparison {folds_str} folds"

    # 3. Feature ablation table (every feature set, Logistic + XGBoost)
    abl = pd.read_csv(ROOT / "outputs/ml/tables/feature_ablation.csv")
    for fs in dict.fromkeys(abl["feature_set"]):
        sub = abl[abl["feature_set"] == fs].set_index("model")
        lr = sub.loc[MODEL_LABELS["logreg_log_tenure"]]
        xg = sub.loc[MODEL_LABELS["xgboost"]]
        expected = f"| {fs} | {int(lr['n_features'])} | {lr['pr_auc_mean']:.4f} | {xg['pr_auc_mean']:.4f} |"
        assert expected in text, f"README ablation row mismatch: {expected}"

    # 4. CV model comparison table
    cv = pd.read_csv(ROOT / "outputs/ml/tables/cv_model_comparison.csv")
    for m_key in ("logreg_naive", "logreg_log_tenure", "random_forest", "xgboost", "lightgbm"):
        d_row = cv[(cv["model"] == m_key) & (cv["stage"] == "default")].iloc[0]
        t_sub = cv[(cv["model"] == m_key) & (cv["stage"] == "tuned")]
        if len(t_sub):
            t_row = t_sub.iloc[0]
            expected = f"| {MODEL_LABELS[m_key]} | {d_row['pr_auc_mean']:.4f} ± {d_row['pr_auc_sd']:.3f} | {t_row['pr_auc_mean']:.4f} ± {t_row['pr_auc_sd']:.3f} | {t_row['roc_auc_mean']:.4f} |"
        else:
            expected = f"| {MODEL_LABELS[m_key]} | {d_row['pr_auc_mean']:.4f} ± {d_row['pr_auc_sd']:.3f} | - | {d_row['roc_auc_mean']:.4f} |"
        assert expected in text, f"README CV row mismatch: {expected}"

    # 5. SHAP agreement (Spearman + top-5 overlap) and Strategy comparison rows
    ag = M["shap"]["agreement"]
    assert f"**{ag['spearman']:.3f}**" in text
    assert f"**{ag['top5_overlap']}/5**" in text
    strat = pd.read_csv(ROOT / "outputs/ml/tables/strategy_comparison_test.csv")
    for r in strat.itertuples():
        if r.strategy == "Do nothing":
            continue
        prec_txt = "-" if pd.isna(r.precision) else pct(r.precision)
        expected = f"| {r.strategy} | {pct(r.share_contacted)} | {prec_txt} | {pct(r.recall)} | {usd(r.net_benefit_per_1000)} | {pct(r.pct_of_oracle)} |"
        assert expected in text, f"README strategy row mismatch: {expected}"

    # 6. Subgroup check table
    grp = pd.read_csv(ROOT / "outputs/ml/tables/group_check_test.csv")
    for r in grp.itertuples():
        expected = f"| {r.attribute} | {r.group} | {int(r.n)} | {pct(r.churn_rate)} | {pct(r.flagged_share)} | {pct(r.recall)} | {pct(r.precision)} | {pct(r.false_positive_rate)} |"
        assert expected in text, f"README group row mismatch: {expected}"

    # 7. Survival & Monitoring outputs if present
    surv_p = ROOT / "outputs/ml/metrics_survival.json"
    if surv_p.exists():
        surv = json.loads(surv_p.read_text(encoding="utf-8"))
        assert f"{surv['cox_c_index_test']:.3f}" in text
        assert "0.00e+00" not in text
    mon_p = ROOT / "outputs/ml/metrics_monitoring.json"
    if mon_p.exists():
        mon = json.loads(mon_p.read_text(encoding="utf-8"))
        assert f"{mon['max_psi']:.4f}" in text and f"{mon['ece']:.4f}" in text


def test_no_stale_numbers_or_out_of_scope_terms_in_docs_and_dashboards():
    """Fail if stale split/metric numbers or out-of-scope deployment tools appear in docs or dashboards."""
    targets = [
        ROOT / "README.md",
        *sorted((ROOT / "reports").glob("*.md")),
        ROOT / "dashboards" / "web" / "index.html",
        ROOT / "dashboards" / "streamlit" / "app.py",
    ]
    forbidden = re.compile(r"5,634|1,409|13,891|\bdocker\b|\bfastapi\b|\bmlflow\b", re.I)
    for path in targets:
        text = path.read_text(encoding="utf-8")
        hits = forbidden.findall(text)
        assert not hits, f"{path.relative_to(ROOT)} contains forbidden/stale tokens: {hits}"

"""Generate the stakeholder-facing reports and README from outputs/ml/metrics.json.

    python scripts/build_reports.py

Writes reports/business_summary.md, reports/business_summary.pdf (exactly one page),
reports/model_card.md, refreshes the ML summary in reports/retention_playbook.md, and
generates README.md directly from metrics.json (+ monitoring, survival, and analysis tables)
so no reported number can drift from the pipeline output.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .models import DISPLAY_NAMES as DISPLAY, MODEL_LABELS  # noqa: E402

REPORTS_DIR = config.BASE_DIR / "reports"
NAVY, GREEN, RED, GREY = "#0E4D64", "#1D6FA5", "#D9383A", "#6B7280"
SLATE_DARK, BLUE, AMBER = "#0E4D64", "#7A2360", "#D97706"
PLUM, PLUM_DARK, TEAL_DEEP, EMERALD = "#7A2360", "#5E1949", "#0E4D64", "#149A4B"


def load_metrics() -> dict:
    return json.loads((config.ML_DIR / "metrics.json").read_text(encoding="utf-8"))


def usd(x, nd=0) -> str:
    return f"-${abs(x):,.{nd}f}" if x < 0 else f"${x:,.{nd}f}"


def pct(x, nd=0) -> str:
    return f"{100 * x:.{nd}f}%"


def _fmt_delta(x: float, nd: int = 4) -> str:
    """Format tiny differences cleanly instead of '-0.0000'."""
    cutoff = 10 ** (-nd)
    if abs(x) < cutoff:
        return f"no change (<{cutoff:.{nd}f})"
    return f"{x:+.{nd}f}"


# ------------------------------------------------------------------ shared facts
def _facts(M: dict) -> dict:
    T, TH, BT, S, A, d = M["test"], M["threshold"], M["business_test"], M["sensitivity"], M["assumptions"], M["data"]
    strat = {r["strategy"]: r for r in BT["strategies"]}
    model_key = next(k for k in strat if k.startswith("Model @ cost-optimal"))
    rule = strat["Rule: all month-to-month customers"]
    vs_rule = next(r for r in BT["model_vs"] if r["model_minus"] == "Rule: all month-to-month customers")
    vs_default = next(r for r in BT["model_vs"] if r["model_minus"].startswith("Model @ default"))
    scale = d["n_customers"] / 1000
    nb = BT["net_benefit_per_1000"]
    top = M["shap"]["top_features"]
    final = M["cv"]["final"]
    va = BT["value_aware_minus_global"]
    acc = dict(optimal=T["at_threshold"]["accuracy"], default=T["at_default_0.50"]["accuracy"],
               majority=T["at_threshold"]["majority_class_accuracy"])
    return dict(va=va, acc=acc, T=T, TH=TH, BT=BT, S=S, A=A, d=d, strat=strat, model=strat[model_key], model_key=model_key, rule=rule,
                vs_rule=vs_rule, vs_default=vs_default, scale=scale, nb=nb, top=top, final=final,
                final_label=DISPLAY[final], at=T["at_threshold"], call=M["scoring"],
                nb_base=[v * scale for v in nb])


def _analysis_facts() -> dict:
    """Descriptive findings from the analysis phase, read from outputs/analysis/tables (scripts/run_analysis.py)."""
    tdir = config.BASE_DIR / "outputs" / "analysis" / "tables"
    need = ["02_churn_rate_by_contract.csv", "04_churn_rate_by_tenure_bucket.csv", "05_churn_by_support_coverage.csv",
            "07_highest_risk_segment_combinations.csv"]
    missing = [n for n in need if not (tdir / n).exists()]
    if missing:
        raise FileNotFoundError(f"run `python scripts/run_analysis.py` first (missing {missing})")
    con = pd.read_csv(tdir / need[0]).set_index("Contract")["churn_rate_pct"]
    ten = pd.read_csv(tdir / need[1]).iloc[0]
    sup = pd.read_csv(tdir / need[2])
    seg = pd.read_csv(tdir / need[3]).iloc[0]
    return dict(m2m=con["Month-to-month"], two_year=con["Two year"], first_year=ten["churn_rate_pct"],
                both_support=sup.iloc[0]["churn_rate_pct"], no_support=sup.iloc[-1]["churn_rate_pct"],
                seg_rate=seg["churn_rate_pct"], seg_n=int(seg["customers"]),
                seg_name=f"{seg['Contract'].lower()} + {seg['PaymentMethod'].lower()} + {seg['TenureBucket'].lower().replace(' months', '')} months of tenure")


# --------------------------------------------------------------------- the chart
def summary_chart(M: dict, path: Path) -> Path:
    f = _facts(M)
    curve = pd.read_csv(config.ML_TABLES / "threshold_curve_oof.csv")
    smooth = curve["net_benefit_per_1000"].rolling(5, center=True, min_periods=1).mean()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.55), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Threshold vs Net Benefit curve (matches web dashboard plum + teal palette)
    ax1.plot(curve["threshold"], smooth, color=PLUM, lw=2.3)
    ax1.fill_between(curve["threshold"], 0, smooth.clip(lower=0), color=PLUM, alpha=0.06)
    ax1.axvspan(f["TH"]["plateau_low"], f["TH"]["plateau_high"], color=GREEN, alpha=0.11)
    ax1.axvline(f["TH"]["threshold"], color=TEAL_DEEP, lw=1.8)
    ax1.axvline(0.5, color=RED, ls="--", lw=1.2)
    d05 = curve.iloc[(curve["threshold"] - 0.5).abs().argmin()]["net_benefit_per_1000"]
    ymax = smooth.max()
    ax1.text(f["TH"]["threshold"] + 0.025, ymax * 0.22, f"optimal: {f['TH']['threshold']:.2f}",
             color=TEAL_DEEP, fontsize=7.6, fontweight="bold")
    ax1.text(0.54, ymax * 0.72, f"0.50 cutoff\n{usd(d05)}/1K", color=RED, fontsize=7.3,
             bbox=dict(facecolor="white", edgecolor="#F3C6C6", boxstyle="round,pad=0.25"))
    ax1.set_title("A. Net benefit by probability cutoff", fontsize=8.8, fontweight="bold", color="#2C3036", loc="left", pad=8)
    ax1.set_xlabel("Contact if churn probability above", fontsize=7.5, color="#4B5563")
    ax1.set_ylabel("Net benefit / 1,000", fontsize=7.5, color="#4B5563")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"${v / 1000:.0f}K"))
    ax1.tick_params(labelsize=7, colors="#6E7681")
    ax1.grid(alpha=0.22, ls=":")
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # Panel B: Strategy uplift comparison (matches web dashboard bar colors)
    order = ["Contact everyone", "Rule: all month-to-month customers", "Model @ default 0.50 threshold",
             f["model_key"], "Model, value-aware (per-customer break-even)"]
    short_labels = {
        "Contact everyone": "Contact all",
        "Rule: all month-to-month customers": "Rule: M2M",
        "Model @ default 0.50 threshold": "Model @ 0.50",
        f["model_key"]: f"Model @ {f['TH']['threshold']:.2f}",
        "Model, value-aware (per-customer break-even)": "Value-aware",
    }
    vals = [f["strat"][k]["net_benefit_per_1000"] for k in order if k in f["strat"]]
    lbls = [short_labels[k] for k in order if k in f["strat"]]
    bar_colors = [
        "#B8C0CC" if "everyone" in k else (PLUM if "Rule" in k else (RED if "0.50" in k else (TEAL_DEEP if "value-aware" in k else GREEN)))
        for k in order if k in f["strat"]
    ]
    y_pos = range(len(vals))
    bars = ax2.barh(list(y_pos), vals, color=bar_colors, height=0.52)
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(lbls, fontsize=7.4, color="#2C3036")
    ax2.set_xlim(0, max(vals) * 1.30)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"${v / 1000:.0f}K"))
    ax2.tick_params(axis="x", labelsize=7, colors="#6E7681")
    ax2.set_title("B. Strategy net benefit / 1,000 (test)", fontsize=8.8, fontweight="bold", color="#2C3036", loc="left", pad=8)
    ax2.set_xlabel("Expected 12-mo net benefit / 1,000", fontsize=7.5, color="#4B5563")
    ax2.grid(axis="x", alpha=0.22, ls=":")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    for bar, v in zip(bars, vals):
        ax2.text(v + max(vals) * 0.025, bar.get_y() + bar.get_height() / 2, usd(v),
                 va="center", fontsize=7.2, fontweight="bold", color="#2C3036")

    fig.tight_layout(w_pad=2.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


# ------------------------------------------------------- business summary content
def _summary_content(M: dict) -> dict:
    f = _facts(M)
    T, TH, A, S, at, d = f["T"], f["TH"], f["A"], f["S"], f["at"], f["d"]
    top = f["top"]
    dec = (f"Offer a retention deal to customers whose predicted churn probability is above {TH['threshold']:.0%} "
           f"(anything from {TH['plateau_low']:.0%} to {TH['plateau_high']:.0%} is near-optimal). That reaches "
           f"{pct(at['recall'][0])} of the customers who would leave, contacting {pct(at['share_contacted'])} of the base, "
           f"with {pct(at['precision'][0])} of contacts being genuine churners.")
    af = _analysis_facts()
    t3 = top[:3]
    risk = [
        f"The three biggest drivers are <b>{t3[0]['label'].lower()}</b> ({pct(t3[0]['share_of_total'])} of the model's signal), "
        f"<b>{t3[1]['label'].lower()}</b> ({pct(t3[1]['share_of_total'])}) and <b>{t3[2]['label'].lower()}</b> ({pct(t3[2]['share_of_total'])}): "
        f"together {pct(sum(t['share_of_total'] for t in t3))} of it.",
        f"Month-to-month customers churn at {af['m2m']:.1f}% versus {af['two_year']:.1f}% on two-year contracts; the first year is the leakiest "
        f"({af['first_year']:.1f}% churn in months 0-12).",
        f"Highest-risk segment: {af['seg_name']}: {af['seg_rate']:.1f}% churn ({af['seg_n']:,} customers).",
        f"Customers with both Tech Support and Online Security churn at {af['both_support']:.1f}% versus {af['no_support']:.1f}% with neither "
        "(associations, not proven causes).",
    ]
    order = ["Contact everyone", "Rule: all month-to-month customers", "Model @ default 0.50 threshold", f["model_key"]]
    table = [["Who gets an offer", "Contacted", "Net benefit per 1,000 customers", "% of perfect-foresight benefit"]]
    names = {"Contact everyone": "Everyone", "Rule: all month-to-month customers": "Simple rule: all month-to-month",
             "Model @ default 0.50 threshold": "Model, default 0.50 cut-off", f["model_key"]: f"Model, cost-optimal cut-off ({TH['threshold']:.2f})"}
    for k in order:
        r = f["strat"][k]
        table.append([names[k], pct(r["share_contacted"]), usd(r["net_benefit_per_1000"]), pct(r["pct_of_oracle"])])
    nb, nbb = f["nb"], f["nb_base"]
    dflt, rule = f["strat"]["Model @ default 0.50 threshold"]["net_benefit_per_1000"], f["rule"]["net_benefit_per_1000"]
    default_vs_rule = (f"at the default 0.50 cut-off it falls below that one-line rule ({usd(dflt)} vs. {usd(rule)})." if dflt < rule
                       else f"at the default 0.50 cut-off it is only {usd(dflt - rule)} per 1,000 better than that rule.")
    worth = (f"At the cost-optimal cut-off the model earns <b>{usd(nb[0])} per 1,000 customers</b> (95% CI {usd(nb[1])} to {usd(nb[2])}), "
             f"about {usd(round(nbb[0], -3))} over {A['horizon_months']} months for a base of {d['n_customers']:,}. It beats the best simple rule "
             f"by {usd(f['vs_rule']['diff_per_1000'])} per 1,000 (CI {usd(f['vs_rule']['ci_low'])} to {usd(f['vs_rule']['ci_high'])}); "
             f"{default_vs_rule}")
    acc = (f"Accuracy would have picked the 0.50 cut-off ({pct(f['acc']['default'], 1)} accurate), which earns "
           f"{usd(f['vs_default']['diff_per_1000'])} less per 1,000 than the cost-optimal cut-off ({pct(f['acc']['optimal'], 1)} accurate, barely above the "
           f"{pct(f['acc']['majority'], 1)} of predicting that nobody churns). The project optimises money, not accuracy.")
    assume = acc + " " + (f"Assumptions (not in the data): offer cost {usd(A['offer_cost'])}, {pct(A['save_rate'])} of would-be churners saved by an offer, "
              f"{pct(A['gross_margin'])} margin, {A['horizon_months']}-month horizon. The campaign stays profitable down to a save rate of "
              f"{pct(S['breakeven_save_rate'], 1)}; the best cut-off ranges from {S['optimal_threshold_min']:.2f} to {S['optimal_threshold_max']:.2f} "
              f"across plausible costs, which is why 0.50 is the wrong default.")
    recs = [
        "<b>Pilot before scaling.</b> Randomise offers (treated vs. held-out) on the highest-risk customers to measure the real save rate, "
        "the biggest assumption here.",
        f"<b>Start from the call list:</b> {f['call']['call_list_size']:,} currently-active customers whose expected benefit is positive, "
        f"ranked by it, each with their top-3 reasons (outputs/ml/tables/retention_call_list.csv). Ranking by expected value beat a single cut-off by "
        f"{usd(f['va']['diff_per_1000'])} per 1,000 (CI {usd(f['va']['ci_low'])} to {usd(f['va']['ci_high'])}).",
        "<b>Test contract incentives.</b> Contract type is the strongest driver the company can actually influence (tenure is not a lever); trial discounts for moving month-to-month customers to annual plans.",
        "<b>Re-score monthly and re-tune the cut-off</b> whenever offer costs or margins change.",
    ]
    cav = [
        "The model predicts who is likely to leave, not who will respond to an offer; some high-risk customers are lost causes.",
        "One data snapshot, no time axis: scoring current customers assumes risk behaves the same next period.",
        f"The held-out set has only {round(d['n_test'] * d['test_prevalence'])} churners, so intervals are wide "
        f"(ROC-AUC {T['roc_auc'][0]:.3f}, 95% CI {T['roc_auc'][1]:.3f}-{T['roc_auc'][2]:.3f}); model differences under 0.01 are ties.",
    ]
    title = "Customer churn: who to contact, and when it pays off"
    sub = (f"Business summary | {d['n_customers']:,} customers, {pct(d['prevalence'], 1)} churned | model: {f['final_label']} | "
           f"hold-out ROC-AUC {T['roc_auc'][0]:.3f}, PR-AUC {T['pr_auc'][0]:.3f}")
    return dict(title=title, sub=sub, decision=dec, risk=risk, table=table, worth=worth, assume=assume, recs=recs, cav=cav)


def business_summary_markdown(M: dict) -> str:
    c = _summary_content(M)
    strip = lambda s: s.replace("<b>", "**").replace("</b>", "**")
    rows = ["| " + " | ".join(r) + " |" for r in c["table"]]
    rows.insert(1, "|" + "---|" * len(c["table"][0]))
    lines = [f"# {c['title']}", f"*{c['sub']}*", "", "## The decision", f"> **{strip(c['decision'])}**", "",
             "## Who is at risk", *[f"- {strip(x)}" for x in c["risk"]], "", "## What it is worth", strip(c["worth"]), "", *rows, "",
             f"<sub>{c['assume']}</sub>", "", "![Net benefit vs threshold](../outputs/ml/figures/14_summary_chart.png)", "",
             "## What to do next", *[f"{i}. {strip(x)}" for i, x in enumerate(c["recs"], 1)], "", "## Caveats", *[f"- {x}" for x in c["cav"]], "",
             "<sub>Generated from outputs/ml/metrics.json by scripts/build_reports.py.</sub>", ""]
    return "\n".join(lines)


def business_summary_pdf(M: dict, path: Path, chart: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import HRFlowable, Image, KeepInFrame, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"      # bundled with matplotlib: works on Windows / macOS / Linux
    pdfmetrics.registerFont(TTFont("DV", str(fdir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DV-B", str(fdir / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV", boldItalic="DV-B")
    c = _summary_content(M)
    f = _facts(M)
    st = lambda **kw: ParagraphStyle("s", **{**dict(fontName="DV", textColor=colors.HexColor("#2C3036"), alignment=TA_LEFT), **kw})
    body = st(fontSize=7.7, leading=10.3)
    small = st(fontSize=7.0, leading=9.3, textColor=colors.HexColor("#5B636E"))
    sec_h = st(fontName="DV-B", fontSize=9.2, leading=11.5, textColor=colors.HexColor(PLUM), spaceBefore=2, spaceAfter=4)
    bullets = lambda items, style=body: ListFlowable(
        [ListItem(Paragraph(x, style), leftIndent=8, spaceAfter=2.5) for x in items],
        bulletType="bullet", bulletFontSize=7.2, leftIndent=8, bulletOffsetY=0,
    )

    W = letter[0] - 1.1 * inch
    story = []

    # 1. Clean Petrol-Teal Banner with Plum Accent Strip & Generous Breathing Room
    banner = Table(
        [
            [Paragraph("EXECUTIVE CHURN &amp; RETENTION SUMMARY", st(fontName="DV-B", fontSize=7.0, leading=9, textColor=colors.HexColor("#A9E0F5")))],
            [Paragraph(c["title"], st(fontName="DV-B", fontSize=14.0, leading=17, textColor=colors.white))],
            [Paragraph(c["sub"], st(fontSize=7.1, leading=9.5, textColor=colors.HexColor("#DFEEF4")))],
        ],
        colWidths=[W],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL_DEEP)),
        ("LINEBELOW", (0, -1), (-1, -1), 3.0, colors.HexColor(PLUM)),
        ("LEFTPADDING", (0, 0), (-1, -1), 13), ("RIGHTPADDING", (0, 0), (-1, -1), 13),
        ("TOPPADDING", (0, 0), (0, 0), 9), ("TOPPADDING", (0, 1), (0, -1), 2),
        ("BOTTOMPADDING", (0, 0), (0, 1), 1.5), ("BOTTOMPADDING", (0, -1), (0, -1), 9),
    ]))
    story += [banner, Spacer(1, 10)]

    # 2. Spacious 4-Column White KPI Strip (separated by open gaps + crisp top accent rules)
    kpis = [
        (usd(f["nb"][0]), "Net Benefit / 1,000", f"95% CI {usd(f['nb'][1])} to {usd(f['nb'][2])}", PLUM),
        (f"+{usd(f['vs_rule']['diff_per_1000'])}", "Gain vs. Best Rule / 1K", "Beats M2M-only targeting", GREEN),
        (f"{f['TH']['threshold']:.0%} ({pct(f['at']['recall'][0])} rec)", "Cost-Optimal Cutoff", f"{pct(f['at']['precision'][0])} precision \u00b7 {pct(f['at']['share_contacted'])} base", TEAL_DEEP),
        (f"{pct(f['S']['breakeven_save_rate'], 1)}", "Break-Even Save Rate", f"{f['call']['call_list_size']:,} active call-list leads", EMERALD),
    ]
    gap = 7
    card_w = (W - 3 * gap) / 4
    kpi_row_cells = []
    kpi_widths = []
    for idx, (val, lbl, sub, acc) in enumerate(kpis):
        if idx > 0:
            kpi_row_cells.append("")
            kpi_widths.append(gap)
        card_tbl = Table(
            [
                [Paragraph(lbl.upper(), st(fontName="DV-B", fontSize=6.2, leading=8, textColor=colors.HexColor("#6E7681")))],
                [Paragraph(val, st(fontName="DV-B", fontSize=11.0, leading=13.5, textColor=colors.HexColor("#2C3036")))],
                [Paragraph(sub, st(fontSize=6.4, leading=8.5, textColor=colors.HexColor("#6E7681")))],
            ],
            colWidths=[card_w],
        )
        card_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("LINEABOVE", (0, 0), (-1, 0), 2.2, colors.HexColor(acc)),
            ("BOX", (0, 0), (-1, -1), 0.45, colors.HexColor("#DCE0E6")),
            ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (0, 0), 5), ("BOTTOMPADDING", (0, -1), (0, -1), 5),
            ("TOPPADDING", (0, 1), (0, -1), 1), ("BOTTOMPADDING", (0, 0), (0, 1), 1),
        ]))
        kpi_row_cells.append(card_tbl)
        kpi_widths.append(card_w)

    kpi_row = Table([kpi_row_cells], colWidths=kpi_widths)
    kpi_row.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story += [kpi_row, Spacer(1, 10)]

    # 3. Clean Minimalist Decision Callout (subtle warm-plum accent bar on clean surface)
    box = Table(
        [[Paragraph("<b>Recommended Decision:</b> " + c["decision"], st(fontSize=8.0, leading=10.8, textColor=colors.HexColor("#2C3036")))]],
        colWidths=[W],
    )
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8F9FA")),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor(PLUM)),
        ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#DCE0E6")),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [box, Spacer(1, 9)]

    # 4. Dual-Panel Visual Chart
    img = Image(str(chart), width=W, height=W * 2.25 / 7.4)
    story += [img, Spacer(1, 9)]

    # 5. Mid 2-Column Section with Generous Column Gutter
    gutter = 14
    left_w = (W - gutter) * 0.45
    right_w = (W - gutter) * 0.55
    left_col = KeepInFrame(left_w, 2.25 * inch, [Paragraph("Who is at risk &amp; why", sec_h), bullets(c["risk"])])

    cell_l = st(fontSize=7.2, leading=9.2)
    cell_r = st(fontSize=7.2, leading=9.2, alignment=TA_RIGHT)
    cell_hl = st(fontName="DV-B", fontSize=7.2, leading=9.2, textColor=colors.white)
    cell_hr = st(fontName="DV-B", fontSize=7.2, leading=9.2, textColor=colors.white, alignment=TA_RIGHT)
    pdf_headers = ["Strategy", "Contacted", "Net / 1,000", "% Oracle"]
    tdata = []
    for i, r in enumerate(c["table"]):
        if i == 0:
            tdata.append([Paragraph(pdf_headers[0], cell_hl), Paragraph(pdf_headers[1], cell_hr), Paragraph(pdf_headers[2], cell_hr), Paragraph(pdf_headers[3], cell_hr)])
        else:
            tdata.append([Paragraph(r[0], cell_l), Paragraph(r[1], cell_r), Paragraph(r[2], cell_r), Paragraph(r[3], cell_r)])
    strat_tbl = Table(tdata, colWidths=[right_w * 0.41, right_w * 0.21, right_w * 0.22, right_w * 0.16])
    strat_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL_DEEP)),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F9EFF6")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#DCE0E6")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    right_col = KeepInFrame(
        right_w,
        2.25 * inch,
        [Paragraph("What it is worth", sec_h), Paragraph(c["worth"], body), Spacer(1, 6), strat_tbl],
    )
    mid_grid = Table([[left_col, "", right_col]], colWidths=[left_w, gutter, right_w])
    mid_grid.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story += [mid_grid, Spacer(1, 6), Paragraph(c["assume"], small), Spacer(1, 7),
              HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#DCE0E6")), Spacer(1, 7)]

    # 6. Bottom 2-Column Section: Action Plan & Caveats (clean open layout with clear gap)
    act_w = (W - gutter) * 0.56
    cav_w = (W - gutter) * 0.44
    act_col = KeepInFrame(
        act_w, 1.75 * inch,
        [Paragraph("What to do next", sec_h),
         ListFlowable([ListItem(Paragraph(x, body), leftIndent=10, spaceAfter=2.2) for x in c["recs"]],
                      bulletType="1", bulletFontName="DV-B", bulletFontSize=7.3, leftIndent=10)],
    )
    cav_col = KeepInFrame(
        cav_w, 1.75 * inch,
        [Paragraph("Key caveats &amp; guardrails", sec_h), bullets(c["cav"], small)],
    )
    bot_grid = Table([[act_col, "", cav_col]], colWidths=[act_w, gutter, cav_w])
    bot_grid.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("LEFTPADDING", (2, 0), (2, 0), 8),
        ("LINEBEFORE", (2, 0), (2, 0), 1.5, colors.HexColor("#DCE0E6")),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story += [bot_grid, Spacer(1, 8),
              Paragraph("Generated automatically from outputs/ml/metrics.json by scripts/build_reports.py  |  Saptarsi Saha",
                        st(fontSize=6.8, leading=8.5, textColor=colors.HexColor("#8B949E"), alignment=TA_CENTER))]

    doc = SimpleDocTemplate(
        str(path), pagesize=letter,
        leftMargin=0.55 * inch, rightMargin=0.55 * inch,
        topMargin=0.45 * inch, bottomMargin=0.38 * inch,
        title=c["title"], author="Saptarsi Saha — Customer Churn Prediction",
    )
    doc.build(story)


# ------------------------------------------------------------------ model card
def model_card_markdown(M: dict) -> str:
    f = _facts(M)
    T, TH, A, S, at, d = f["T"], f["TH"], f["A"], f["S"], f["at"], f["d"]
    art = M["model_artifact"]; cv = M["cv"]; dg = M["diagnostics"]
    abl = pd.DataFrame(M["ablation"])
    def _abl(prefix, model):
        return abl[(abl["feature_set"].str.startswith(prefix)) & (abl["model"] == MODEL_LABELS[model])]["pr_auc_mean"].iloc[0]
    sen = {m: _abl("H.", m) - _abl("D.", m) for m in ("logreg_log_tenure", "xgboost")}
    evidence = (f"* `gender`: chi-square p = {dg['gender_p_value']:.2f} on the training split.\n"
                f"* `SeniorCitizen`: dropping it results in {_fmt_delta(sen['logreg_log_tenure'])} (logistic regression) and "
                f"{_fmt_delta(sen['xgboost'])} (XGBoost) CV PR-AUC: no measurable contribution once the other features are in.\n"
                f"* `TotalCharges`: r = {dg['corr_total_vs_tenure_x_monthly']:.4f} with tenure x MonthlyCharges.\n"
                f"* `MonthlyCharges`: R^2 = {dg['r2_price_from_services']:.4f} from the service columns; VIF {dg['vif_monthly_charges']:.0f} when included.")
    kept = ", ".join(art["features_used"])
    dropped = "\n".join(f"| `{k}` | {v} |" for k, v in config.DEFAULT_DROP.items())
    comp = pd.DataFrame(M["cv"]["table"])
    comp["model"] = comp["model"].map(MODEL_LABELS)
    ctab = "\n".join(f"| {r.model} | {r.stage} | {r.pr_auc_mean:.4f} ± {r.pr_auc_sd:.3f} | {r.roc_auc_mean:.4f} ± {r.roc_auc_sd:.3f} |" for r in comp.itertuples())
    grp = pd.DataFrame(M["group_check"])
    gtab = "\n".join(f"| {r.attribute} | {r.group} | {r.n} | {pct(r.churn_rate)} | {pct(r.flagged_share)} | {pct(r.recall)} | {pct(r.precision)} | {pct(r.false_positive_rate)} |"
                     for r in grp.itertuples())
    rap = T["recall_at_precision"]
    cal = M["calibration"]
    params = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in art["hyperparameters"].items())
    v = art["versions"]
    return f"""# Model card: customer churn model

## Model details
* **Model:** {f['final_label']} ({params}) inside a scikit-learn `Pipeline` (whitelist feature selection -> imputation -> one-hot / scaling -> estimator).
* **Selection:** {cv['selection_rationale']}.
* **Task:** binary classification, probability that a customer has churned (label from the IBM Telco Customer Churn data).
* **Artefacts:** `models/churn_model.joblib` (refit on all {d['n_customers']:,} rows with the cross-validated hyper-parameters), `models/model_metadata.json`.
* **Versions:** Python {v['python']}, scikit-learn {v['scikit-learn']}, XGBoost {v['xgboost']}, LightGBM {v['lightgbm']}, SHAP {v['shap']}, pandas {v['pandas']}, NumPy {v['numpy']}.

## Intended use
Rank current customers by churn risk and decide who receives a retention offer, using the cost-based threshold **{TH['threshold']:.2f}** ({pct(TH['threshold'])})
(near-optimal between {TH['plateau_low']:.2f} and {TH['plateau_high']:.2f}). Outputs: churn probability, risk tier, expected net benefit, top-3 risk drivers per customer.

**Not intended for:** decisions that could harm customers (price increases, service restrictions), use on populations unlike the training data
(this is one fictional telco's snapshot), or interpreting the probabilities as precise forecasts of next month's churn.

## Data
IBM Telco Customer Churn: {d['n_customers']:,} customers, {pct(d['prevalence'], 1)} churned. Deterministic SHA-256 hash 80/20 split on `customerID` (seed {config.RANDOM_STATE}); the {d['n_test']:,}-customer
test set is used only for reporting: no model, hyper-parameter or threshold is chosen with it. *Transparency note:* the `SeniorCitizen` drop was prompted by the test-set subgroup check
and then confirmed on cross-validation (change in CV PR-AUC {sen['logreg_log_tenure']:+.4f}); nothing else was decided with test labels. No time column exists, so no out-of-time validation was possible.
Leakage checks (training split): best single-feature out-of-fold AUC {M['diagnostics']['best_single_feature_auc']:.3f} ({M['diagnostics']['best_single_feature']});
shuffled-label AUC {M['diagnostics']['shuffled_label_auc']:.3f}; `TotalCharges` is redundant with tenure x monthly charge
(r = {M['diagnostics']['corr_total_vs_tenure_x_monthly']:.4f}) but carries no label information; {M['diagnostics']['duplicate_rows']} rows ({pct(M['diagnostics']['duplicate_share'], 1)}) sit in groups of identical-feature customers.

## Features
**Used ({art['n_features_used']}):** {kept}.

**Deliberately not used:**

| Column | Reason |
|---|---|
{dropped}

Evidence (computed by the pipeline, not typed in):

{evidence}

## Performance
Cross-validated on the training split (repeated 5-fold, fresh seeds; mean ± SD over 15 folds):

| Model | Stage | PR-AUC | ROC-AUC |
|---|---|---|---|
{ctab}

**Held-out test set ({d['n_test']:,} customers, {round(d['n_test'] * d['test_prevalence'])} churners), 95% bootstrap CIs:**
ROC-AUC {T['roc_auc'][0]:.3f} ({T['roc_auc'][1]:.3f}-{T['roc_auc'][2]:.3f}); PR-AUC {T['pr_auc'][0]:.3f} ({T['pr_auc'][1]:.3f}-{T['pr_auc'][2]:.3f}) against a no-skill {d['test_prevalence']:.3f};
Brier {T['brier'][0]:.4f}. At threshold {TH['threshold']:.2f}: precision {pct(at['precision'][0], 1)} ({pct(at['precision'][1], 1)}-{pct(at['precision'][2], 1)}),
recall {pct(at['recall'][0], 1)} ({pct(at['recall'][1], 1)}-{pct(at['recall'][2], 1)}), F1 {at['f1'][0]:.3f}, {pct(at['share_contacted'])} of customers contacted.
Recall at fixed precision: {pct(rap['0.5']['recall'])} at 50%, {pct(rap['0.6']['recall'])} at 60%, {pct(rap['0.7']['recall'])} at 70%.

**Calibration:** expected calibration error {cal['raw_ece']:.3f} (out-of-fold); sigmoid / isotonic recalibration changed Brier by < 0.001, so none is applied.
Models are trained *unweighted*: class weights raised the mean predicted probability from {M['class_weights'][0]['mean_predicted_probability']:.3f} to {M['class_weights'][1]['mean_predicted_probability']:.3f} (true rate {M['class_weights'][0]['observed_prevalence']:.3f}) without improving ranking.

## Business decision
Cost matrix: contact iff `p x s x V > C` with offer cost C = {usd(A['offer_cost'])}, save rate s = {pct(A['save_rate'])}, V = monthly charge x {pct(A['gross_margin'])} margin x {A['horizon_months']} months.
Net benefit on the test set: {usd(f['nb'][0])} per 1,000 customers (95% CI {usd(f['nb'][1])}-{usd(f['nb'][2])}); it beats the best simple rule by
{usd(f['vs_rule']['diff_per_1000'])} per 1,000 (CI {usd(f['vs_rule']['ci_low'])}-{usd(f['vs_rule']['ci_high'])}). Break-even save rate {pct(S['breakeven_save_rate'], 1)}.
Ranking customers by expected value (`p x s x V - C > 0`, a per-customer break-even) beats the single global threshold by {usd(f['va']['diff_per_1000'])} per 1,000
(CI {usd(f['va']['ci_low'])}-{usd(f['va']['ci_high'])}), so the call list uses it.
**Accuracy is the wrong yardstick:** the default 0.50 cut-off is the more accurate ({pct(f['acc']['default'], 1)} vs {pct(f['acc']['optimal'], 1)}) but earns
{usd(f['vs_default']['diff_per_1000'])} less per 1,000 customers; at the cost-optimal threshold accuracy is barely above the {pct(f['acc']['majority'], 1)} of predicting that nobody churns.
**s is an assumption**; the data contains no offer-response information.

## Explainability
SHAP, grouped by original feature (log-odds). Top drivers: {', '.join(f"{t['label']} ({pct(t['share_of_total'])})" for t in f['top'][:5])}.
Agreement with {MODEL_LABELS[M['shap']['agreement']['challenger']]} (a very different model family): Spearman {M['shap']['agreement']['spearman']:.3f}, top-5 overlap {M['shap']['agreement']['top5_overlap']}/5.

## Subgroup check (test set, threshold {TH['threshold']:.2f})
Neither attribute is a model input; they are checked because retention offers should not be allocated unevenly for reasons unrelated to churn.

| Attribute | Group | n | Churn rate | Flagged | Recall | Precision | False-positive rate |
|---|---|---|---|---|---|---|---|
{gtab}

Read with care: subgroups are small. Senior citizens churn more often, so they are flagged more often; the false-positive rate is also higher for them,
meaning more non-churning seniors receive offers. For a *discount* this errs toward generosity; for any action that disadvantages the customer it would not be acceptable.

## Limitations and ethical considerations
1. **Assumed save rate** (see above): validate with a randomised pilot; the model is not an uplift model.
2. **Snapshot data:** labels mean "had left by the snapshot"; production use needs dated snapshots and out-of-time validation.
3. **Sample dataset:** IBM's fictional telco; the ceiling (ROC-AUC ~0.85) and feature dominance may not transfer.
4. **Protected attributes:** `gender` and `SeniorCitizen` are excluded from the model.
5. **Price vs. product:** fibre customers pay more *and* churn more; the data cannot separate the two.
6. **Wide intervals:** ~{round(d['n_test'] * d['test_prevalence'])} test churners; treat differences below 0.01 AUC as ties.

## Monitoring recommendations
Track the share of customers above the threshold, calibration (predicted vs. observed churn by decile), and the population mix monthly; retrain when
calibration error exceeds 0.03 or the mix shifts; re-derive the threshold whenever offer cost, save rate or margin changes (`python scripts/run_ml.py --offer-cost ... --save-rate ...`).

*Generated from outputs/ml/metrics.json by scripts/build_reports.py.*
"""


def _load_optional_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def readme_markdown(M: dict) -> str:
    """Generate README.md dynamically from metrics.json, analysis tables, monitoring, and survival outputs."""
    f = _facts(M)
    T, TH, A, S, at, d, dg = f["T"], f["TH"], f["A"], f["S"], f["at"], f["d"], M["diagnostics"]
    bt = f["BT"]
    cv_tbl = pd.DataFrame(M["cv"]["table"])
    sel_tbl = {r["model"]: r for r in M["cv"]["selection_table"]}
    ab_tbl = pd.DataFrame(M["ablation"])
    cw_tbl = pd.DataFrame(M["class_weights"])
    test_all = M["test"]["all_models"]
    paired_vs = M["test"]["paired_vs"]
    challenger = M["cv"]["challenger"]
    challenger_label = MODEL_LABELS[challenger]

    # Headline helpers
    chal_tuned_cv = cv_tbl[(cv_tbl["model"] == challenger) & (cv_tbl["stage"] == "tuned")].iloc[0]
    naive_cv = cv_tbl[(cv_tbl["model"] == "logreg_naive") & (cv_tbl["stage"] == "default")].iloc[0]
    chal_vs_naive = float(chal_tuned_cv["pr_auc_mean"] - naive_cv["pr_auc_mean"])
    chal_sel = sel_tbl[challenger_label]
    paired_ch = paired_vs[challenger]["pr_auc"]
    paired_nv = paired_vs["logreg_naive"]["roc_auc"]
    dflt_nb = f["strat"]["Model @ default 0.50 threshold"]["net_benefit_per_1000"]
    rule_nb = f["rule"]["net_benefit_per_1000"]
    dflt_vs_rule_note = (
        f"*less* than the one-line rule \"offer every month-to-month customer\" ({usd(rule_nb)})"
        if dflt_nb < rule_nb
        else f"only {usd(dflt_nb - rule_nb)} above the one-line rule \"offer every month-to-month customer\" ({usd(rule_nb)})"
    )

    # CV table rows
    cv_rows = []
    for m_key in ("logreg_naive", "logreg_log_tenure", "random_forest", "xgboost", "lightgbm"):
        d_row = cv_tbl[(cv_tbl["model"] == m_key) & (cv_tbl["stage"] == "default")].iloc[0]
        t_match = cv_tbl[(cv_tbl["model"] == m_key) & (cv_tbl["stage"] == "tuned")]
        if len(t_match):
            t_row = t_match.iloc[0]
            tuned_pr = f"{t_row['pr_auc_mean']:.4f} ± {t_row['pr_auc_sd']:.3f}"
            roc_col = f"{t_row['roc_auc_mean']:.4f}"
        else:
            tuned_pr = "-"
            roc_col = f"{d_row['roc_auc_mean']:.4f}"
        cv_rows.append(
            f"| {MODEL_LABELS[m_key]} | {d_row['pr_auc_mean']:.4f} ± {d_row['pr_auc_sd']:.3f} | {tuned_pr} | {roc_col} |"
        )

    # Ablation table rows (paired Logistic vs XGBoost by feature set)
    ab_rows = []
    for fs in dict.fromkeys(ab_tbl["feature_set"]):
        sub = ab_tbl[ab_tbl["feature_set"] == fs].set_index("model")
        lr_row = sub.loc[MODEL_LABELS["logreg_log_tenure"]]
        xg_row = sub.loc[MODEL_LABELS["xgboost"]]
        ab_rows.append(
            f"| {fs} | {int(lr_row['n_features'])} | {lr_row['pr_auc_mean']:.4f} | {xg_row['pr_auc_mean']:.4f} |"
        )

    # Held-out test table rows
    test_rows = [
        f"| {r['model']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['brier']:.4f} |"
        for r in test_all
    ]

    # Class weights table rows (final model)
    cw_final = cw_tbl[cw_tbl["model"] == MODEL_LABELS[f["final"]]]
    cw_rows = [
        f"| {r['model'].split(' (')[0]} | {r['class_weighting']} | {r['pr_auc']:.4f} | {r['brier']:.4f} | {r['mean_predicted_probability']:.3f} | {r['ece']:.3f} |"
        for _, r in cw_final.iterrows()
    ]

    # Strategy comparison table rows
    strat_rows = []
    for r in bt["strategies"]:
        if r["strategy"] == "Do nothing":
            continue
        prec_txt = "-" if pd.isna(r["precision"]) else pct(r["precision"])
        strat_rows.append(
            f"| {r['strategy']} | {pct(r['share_contacted'])} | {prec_txt} | {pct(r['recall'])} | {usd(r['net_benefit_per_1000'])} | {pct(r['pct_of_oracle'])} |"
        )

    # SHAP table rows
    shap_rows = [f"| {t_item['label']} | {pct(t_item['share_of_total'])} |" for t_item in M["shap"]["top_features"][:6]]

    # Subgroup check table rows
    grp_rows = [
        f"| {r['attribute']} | {r['group']} | {int(r['n'])} | {pct(r['churn_rate'])} | {pct(r['flagged_share'])} | {pct(r['recall'])} | {pct(r['precision'])} | {pct(r['false_positive_rate'])} |"
        for r in M["group_check"]
    ]

    # Dropped features table rows
    drop_rows = [f"| `{col}` | {reason} |" for col, reason in config.DEFAULT_DROP.items()]

    # Diagnostics summary rows
    diag_rows = [
        f"| corr(`TotalCharges`, tenure × `MonthlyCharges`) | {dg['corr_total_vs_tenure_x_monthly']:.4f} | redundant, not leaky |",
        f"| `TotalCharges` / (tenure × charge): churned vs retained | {dg['ratio_churned']:.4f} vs {dg['ratio_retained']:.4f} | identical, so it carries no label information |",
        f"| Best single-feature out-of-fold AUC ({dg['best_single_feature']}) | {dg['best_single_feature_auc']:.3f} | far below the >0.9 a leaked column shows |",
        f"| AUC with **shuffled labels** (should be 0.5) | {dg['shuffled_label_auc']:.3f} | no label information leaks through preprocessing |",
        f"| Rows in duplicate-feature groups | {int(dg['duplicate_rows'])} ({pct(dg['duplicate_share'], 1)}) | negligible effect on CV |",
    ]

    # Phase 1 analysis facts
    tdir = config.BASE_DIR / "outputs" / "analysis" / "tables"
    kpis = json.loads((tdir / "kpi_summary.json").read_text(encoding="utf-8"))
    chi = pd.read_csv(tdir / "chi_square_results.csv").set_index("feature")
    rev_lost = pd.read_csv(tdir / "06_revenue_lost_by_contract.csv").set_index("Contract")
    pay = pd.read_csv(tdir / "03_churn_rate_by_payment_method.csv").set_index("PaymentMethod")
    af = _analysis_facts()

    # Monitoring & survival summaries
    from .survival import format_p_value

    mon = _load_optional_json(config.ML_DIR / "metrics_monitoring.json")
    surv = _load_optional_json(config.ML_DIR / "metrics_survival.json")
    if mon:
        mon_line = (
            f"**Monitoring demonstration (`scripts/check_monitoring.py`):** Compares the training split ({mon['n_reference']:,}) "
            f"against the held-out split ({mon['n_current']:,}) from the **same cross-sectional snapshot** — low drift "
            f"(**max PSI = {mon['max_psi']:.4f}** on `{mon['max_psi_feature']}`, alert threshold `0.25`) is therefore expected by "
            f"construction and **does not prove production stability** over time. On the held-out split: decile calibration "
            f"**ECE = {mon['ece']:.4f}**, **top-decile lift = {mon['top_decile_lift']:.2f}x**, and **top-30% capture = {mon['top_3_deciles_capture_pct']:.1f}%** of churners."
        )
    else:
        mon_line = "Run `python scripts/check_monitoring.py` to generate PSI drift, decile calibration, and lift/gains outputs."

    if surv:
        s_map = {r["segment"]: r for r in surv["survival_by_contract"]}
        h_map = {r["contract"]: r for r in surv["horizon_comparison"]}
        up = surv["synthetic_pilot_uplift"]
        surv_rows = "\n".join(
            f"| {seg} | {s_map[seg]['n']:,} | {s_map[seg]['survival_12m_pct']:.1f}% | {s_map[seg]['rmst_12m_months']:.2f} mo | {h_map[seg]['mean_cond_exp_months_12m_cap']:.2f} mo ({usd(h_map[seg]['mean_surv_12m_value_usd'])}) vs flat {usd(h_map[seg]['mean_flat_12m_value_usd'])} |"
            for seg in ("Month-to-month", "One year", "Two year")
        )
        surv_block = f"""Kaplan–Meier survival curves separate contract groups sharply (log-rank `p {format_p_value(surv['logrank_contract']['p_value'])}`), and a held-out Cox proportional hazards model (fitted on unscaled 0/1 one-hot indicators vs reference categories) achieves **C-index = {surv['cox_c_index_test']:.3f}** (`{surv['cox_c_index_train']:.3f}` train). Using conditional expected remaining months over a 12-month cap replaces the flat 12-month horizon assumption with contract- and tenure-aware customer values:

| Contract | Customers | 12-mo KM survival | RMST (12 mo) | Conditional expected horizon (value) vs flat 12-mo |
|---|---|---|---|---|
{surv_rows}

![Kaplan-Meier survival and Cox hazard ratios](outputs/ml/figures/16_survival_kaplan_meier.png)

> **Synthetic pilot & uplift simulation (not empirical findings).** Because the IBM dataset lacks treatment/control offer logs, `src/churn_ml/survival.py` includes an explicitly synthetic 50/50 randomised pilot benchmark with a T-learner: overall simulated uplift is **{up['overall_obs_uplift_pp']:.2f} pp** and **{up['top_3_deciles_obs_uplift_pp']:.2f} pp** in the top 3 predicted-uplift deciles. **These uplift numbers depend directly on the invented treatment-effect formula and are not findings from real customer behaviour.**

![Simulated pilot uplift and Qini curve](outputs/ml/figures/17_simulated_uplift_qini.png)"""
    else:
        surv_block = "Run `python scripts/run_survival_uplift.py` to generate Kaplan–Meier, Cox PH, and synthetic pilot uplift outputs."

    # Ablation deltas for SeniorCitizen (set H minus set D)
    ab_idx = ab_tbl.set_index(["feature_set", "model"])
    sc_lr = float(ab_idx.loc[("H. D minus SeniorCitizen  [chosen: 'lean']", MODEL_LABELS["logreg_log_tenure"]), "pr_auc_mean"]
                  - ab_idx.loc[("D. C minus MonthlyCharges", MODEL_LABELS["logreg_log_tenure"]), "pr_auc_mean"])
    sc_xg = float(ab_idx.loc[("H. D minus SeniorCitizen  [chosen: 'lean']", MODEL_LABELS["xgboost"]), "pr_auc_mean"]
                  - ab_idx.loc[("D. C minus MonthlyCharges", MODEL_LABELS["xgboost"]), "pr_auc_mean"])

    # Value-aware statistical significance check from 95% bootstrap CI
    va = f["va"]
    va_sig_note = (
        "is statistically significant (95% CI excludes zero)"
        if va["ci_low"] > 0
        else "is **NOT statistically significant** (its 95% CI includes zero)"
    )

    # Subgroup helper metrics from metrics.json (+ test-split trait mix if available)
    grp_map = {(r["attribute"], r["group"]): r for r in M["group_check"]}
    g_fem = grp_map[("gender", "Female")]
    g_mal = grp_map[("gender", "Male")]
    g_not = grp_map[("SeniorCitizen", "Not senior")]
    g_sen = grp_map[("SeniorCitizen", "Senior citizen")]
    trait_note = ""
    split_p = config.ML_TABLES / "split_assignment.csv"
    if config.CLEAN_CSV.exists() and split_p.exists():
        cdf = pd.read_csv(config.CLEAN_CSV).merge(pd.read_csv(split_p), on=config.ID_COL)
        te_df = cdf[cdf["split"] == "test"]
        sen_te = te_df[te_df["SeniorCitizen"] == 1]
        non_te = te_df[te_df["SeniorCitizen"] == 0]
        if len(sen_te) and len(non_te):
            trait_note = (
                f" ({pct((sen_te['Contract'] == 'Month-to-month').mean())} vs {pct((non_te['Contract'] == 'Month-to-month').mean())} on month-to-month contracts, "
                f"{pct((sen_te['InternetService'] == 'Fiber optic').mean())} vs {pct((non_te['InternetService'] == 'Fiber optic').mean())} on fibre, "
                f"{pct((sen_te['PaymentMethod'] == 'Electronic check').mean())} vs {pct((non_te['PaymentMethod'] == 'Electronic check').mean())} paying by electronic check)"
            )

    rap = T["recall_at_precision"]
    t3 = M["shap"]["top_features"][:3]
    c_param = M["model_artifact"]["hyperparameters"].get("C", 1.0)
    vers = M["model_artifact"]["versions"]
    n_test_churn = round(d["n_test"] * d["test_prevalence"])
    repo_url = "https://github.com/Saptarsisaha-07/customer-churn-prediction-and-retention"

    return f"""# Customer Churn Prediction with Explainability and Business Cost

*Predict who will churn, explain why, and decide — in dollars — when a retention offer pays off.*

[![CI]({repo_url}/actions/workflows/ci.yml/badge.svg)]({repo_url}/actions/workflows/ci.yml)

**Live Demos:** [Streamlit App (`ChurnIQ`)](https://churniq-retention.streamlit.app/) · [Interactive Web Dashboard (GitHub Pages)](https://saptarsisaha-07.github.io/customer-churn-prediction-and-retention/dashboards/web/index.html) · [1-Page Executive Brief (PDF)](reports/business_summary.pdf)

On {d['n_customers']:,} IBM Telco customers ({pct(d['prevalence'], 1)} churned), a leakage-checked **log-tenure logistic regression** achieves **ROC-AUC {T['roc_auc'][0]:.3f}** (95% CI {T['roc_auc'][1]:.3f}-{T['roc_auc'][2]:.3f}) and **PR-AUC {T['pr_auc'][0]:.3f}** on a deterministic `customerID`-hash held-out set, tying Optuna-tuned XGBoost and LightGBM within noise while staying naturally calibrated (`ECE = {M['calibration']['raw_ece']:.3f}`). Optimising an explicit offer-cost / save-rate matrix shifts the action threshold from `0.50` to **{TH['threshold']:.0%}**, capturing **{pct(at['recall'][0])}** of churners at **{pct(at['precision'][0])}** precision and generating **{usd(bt['net_benefit_per_1000'][0])} net per 1,000 customers** (**+{usd(f['vs_rule']['diff_per_1000'])}** over the best business rule), backed by grouped SHAP explanations, Kaplan–Meier & Cox survival horizons, and PSI/decile monitoring.

![Net benefit vs threshold](outputs/ml/figures/07_threshold_net_benefit.png)

---

## Headline results

| Question | Answer |
|---|---|
| **Who is likely to churn, and why?** | Customers early in tenure, on month-to-month contracts, with fibre-optic internet. SHAP shares: **{t3[0]['label'].lower()} {pct(t3[0]['share_of_total'])}**, **{t3[1]['label'].lower()} {pct(t3[1]['share_of_total'])}**, **{t3[2]['label'].lower()} {pct(t3[2]['share_of_total'])}**. |
| **How good is the model?** | Held-out test set: **ROC-AUC {T['roc_auc'][0]:.3f}** (95% CI {T['roc_auc'][1]:.3f}-{T['roc_auc'][2]:.3f}), **PR-AUC {T['pr_auc'][0]:.3f}** (no-skill {d['test_prevalence']:.3f}). |
| **Does a tuned model beat a logistic-regression baseline?** | **Not once the baseline is fair.** Tuned {challenger_label} beats the *naive* baseline by +{chal_vs_naive:.3f} CV PR-AUC, but one `log(tenure)` term recovers all of it; XGBoost, LightGBM and the logistic model then tie within noise. |
| **At what threshold does a retention offer pay off?** | Contact customers above **{TH['threshold']:.0%}** churn probability (near-optimal from {TH['plateau_low']:.0%} to {TH['plateau_high']:.0%}): catches **{pct(at['recall'][0])}** of churners at **{pct(at['precision'][0])}** precision, contacting {pct(at['share_contacted'])} of customers. |
| **What is it worth?** | **{usd(bt['net_benefit_per_1000'][0])} net per 1,000 customers** (95% CI {usd(bt['net_benefit_per_1000'][1])}–{usd(bt['net_benefit_per_1000'][2])}) under stated assumptions: **{usd(f['vs_rule']['diff_per_1000'])} more** than the best simple rule (CI {usd(f['vs_rule']['ci_low'])}–{usd(f['vs_rule']['ci_high'])}). Break-even save rate **{pct(S['breakeven_save_rate'], 1)}**. |

> **Key takeaway:** the model class barely matters; the *decision* does. At the default 0.50 threshold the same model earns {usd(dflt_nb)} per 1,000 customers, {dflt_vs_rule_note}. Only the cost-based threshold turns predictions into net value, and accuracy would have picked the wrong cut-off.

## Dashboards & deliverables

| Deliverable | What it shows | How to open / run |
|---|---|---|
| **Interactive Web Dashboard** | Executive audit, KPI strip, risk gauges, live browser cost-threshold simulator, and call-list CSV exporter | **[Live Demo (GitHub Pages)](https://saptarsisaha-07.github.io/customer-churn-prediction-and-retention/dashboards/web/index.html)** · or open [`dashboards/web/index.html`](dashboards/web/index.html) offline |
| **Streamlit Workspace (`ChurnIQ`)** | 4-page interactive app: Overview, Accounts & Risk Map, Live Customer Scorer with grouped SHAP, Fairness/Diagnostics | **[Live App (Streamlit Cloud)](https://churniq-retention.streamlit.app/)** · or `streamlit run dashboards/streamlit/app.py` |
| **1-Page Executive Brief (PDF)** | Stakeholder summary of the {TH['threshold']:.0%} decision rule, net benefit comparison, and retention actions | [`reports/business_summary.pdf`](reports/business_summary.pdf) |
| **Governance, Survival & Monitoring** | Model card, segment playbook, survival horizons, PSI drift & decile calibration | [`reports/model_card.md`](reports/model_card.md) · [`reports/retention_playbook.md`](reports/retention_playbook.md) |

## 1. The problem and the business cost of errors

A churn model is only useful if it changes a decision: **offer a retention deal, or don't.** Relative to doing nothing:

| | Contact (offer) | No contact |
|---|---|---|
| **Customer would churn** | TP: saved with probability *s* → **+ s·V − C** | FN: **0** (regret *s·V*) |
| **Customer would stay** | FP: wasted offer → **− C** | TN: **0** |

*V* = value of keeping the customer (monthly charge × margin × horizon), *C* = all-in cost of one offer, *s* = share of would-be churners the offer retains. Contact customer *i* iff `p·s·V > C`, i.e. above the break-even probability `C / (s·V)`.

| Assumption | Value | Note |
|---|---|---|
| Offer cost *C* | {usd(A['offer_cost'])} | agent time + average discount redeemed |
| Save rate *s* | {pct(A['save_rate'])} | **not in the data** |
| Gross margin | {pct(A['gross_margin'])} | conservative; ignores avoided re-acquisition cost |
| Horizon | {A['horizon_months']} months | flat baseline; see [Section 7](#7-survival-analysis-simulated-pilot-uplift--monitoring) for survival-adjusted horizons |

> **Honesty box.** *s* cannot be estimated from this observational dataset (no treatment/control logs): the model predicts *who is likely to leave*, not *who will respond to an offer*. Change assumptions with `python scripts/run_ml.py --offer-cost 40 --save-rate 0.15`.

## 2. Data, deterministic split and leakage checks

* **Source:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): {d['n_customers']:,} customers, {pct(d['prevalence'], 1)} churned. `sql/features/00_schema.sql` normalises the flat file into four relational tables with primary keys and `CHECK` constraints, and `01_model_table.sql` rebuilds the modelling table with **JOINs** (tested lossless).
* **Deterministic hash split:** Per-customer `sha256` hash on `customerID` (seed {config.RANDOM_STATE}, 80/20 target): **{d['n_train']:,} train / {d['n_test']:,} held-out test** ({n_test_churn} churners, {pct(d['test_prevalence'], 1)} churn). Split membership depends strictly on `customerID` and is invariant to row order or SQL join ordering. All ablation, tuning, model selection, and threshold search happen on the training split only.
* **Transparency note:** The pipeline reports test results on every run, and `SeniorCitizen` was dropped while looking at the old stratified test split because the subgroup check showed a large gap in flag rates. Because the new `customerID`-hash test set shares rows with that earlier training set, test numbers are less pristine than a one-shot evaluation; cross-validation on the training split confirms dropping it results in {_fmt_delta(sc_lr)} (logistic) / {_fmt_delta(sc_xg)} (XGBoost) in PR-AUC.
* **Pipeline hygiene:** Whitelist feature selection (`customerID` and target never enter preprocessing); imputation, one-hot encoding, and scaling live inside the scikit-learn `Pipeline`.

**Leakage checks (training split):**

| Check | Result | Verdict |
|---|---|---|
{chr(10).join(diag_rows)}

**Features:** {M['model_artifact']['n_features_used']} used. Deliberately **not** used:

| Column | Reason |
|---|---|
{chr(10).join(drop_rows)}

## 3. EDA findings that changed the modelling choices

<table><tr>
<td><img src="outputs/ml/figures/01_tenure_shape.png" width="470"></td>
<td><img src="outputs/ml/figures/02_price_is_a_price_list.png" width="330"></td>
</tr></table>

1. **Churn is front-loaded** (left): risk falls steeply in early months and flattens, motivating `log(1 + tenure)` for the linear baseline.
2. **`MonthlyCharges` is a price list** (right): rebuilt from service flags with R² = {dg['r2_price_from_services']:.4f} (VIF {dg['vif_monthly_charges']:.0f}), so excluding it prevents coefficient distortion.
3. **`gender` has no association with churn** (chi-square p = {dg['gender_p_value']:.2f} on training split), so it is excluded.
4. **Month-to-month contracts, electronic check, and first-year tenure** form the descriptive rule benchmarks in Section 5.

## 4. Baselines, feature ablation, models and results

**Protocol.** Naive and `log(1 + tenure)` logistic baselines, Random Forest, XGBoost, and LightGBM are Optuna-tuned (TPE sampler; mean PR-AUC on `TUNING_CV_SEED`), then re-evaluated on fresh folds (`EVAL_CV_SEED`, mean ± SD over 15 folds):

| Model | Default PR-AUC | Tuned PR-AUC | ROC-AUC (tuned where applicable) |
|---|---|---|---|
{chr(10).join(cv_rows)}

![Model comparison](outputs/ml/figures/03_model_comparison.png)

**How much does a tuned model beat a logistic-regression baseline?**

| Comparison (CV PR-AUC, fresh folds) | Difference |
|---|---|
| Tuned {challenger_label} − **naive** logistic regression | **{chal_vs_naive:+.3f}** |
| Tuned {challenger_label} − **log-tenure** logistic regression | **{chal_sel['vs_baseline_mean_diff']:+.4f}** (paired SE {chal_sel['paired_se']:.4f}; {challenger_label} better on {chal_sel['folds_better_than_baseline']} folds) |

**Feature ablation** (CV PR-AUC over 10 folds on the training split):

| Feature set | # features | Logistic | XGBoost |
|---|---|---|---|
{chr(10).join(ab_rows)}

**No set beats another beyond noise**, so the final model ships the lean one (set H): fewer columns, nothing measurable lost. `gender` is excluded because it has no statistical association with churn (chi-square p = {dg['gender_p_value']:.2f}) and is a protected attribute; `SeniorCitizen` is excluded because it is a protected attribute that adds no measurable signal once the remaining features are included (set H vs D: {_fmt_delta(sc_lr)} logistic, {_fmt_delta(sc_xg)} XGBoost).

**Held-out test set** ({d['n_test']:,} customers, {n_test_churn} churners; all models fitted on training split only):

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
{chr(10).join(test_rows)}

Paired bootstrap (2,000 resamples): final minus {challenger_label} PR-AUC **{paired_ch['diff']:+.4f}** (95% CI {paired_ch['ci_low']:+.4f} to {paired_ch['ci_high']:+.4f}); final minus naive baseline ROC-AUC **{paired_nv['diff']:+.4f}** (CI {paired_nv['ci_low']:+.4f} to {paired_nv['ci_high']:+.4f}).

**Pre-declared selection rule:** highest mean CV PR-AUC; a challenger must beat the log-tenure baseline by more than 1 paired SE to displace it. Outcome: **{MODEL_LABELS[f['final']]}** (`C = {c_param:.3f}`). Override with `python scripts/run_ml.py --final-model xgboost`.

## 5. Why this metric, why this threshold, and what class imbalance did

**Tuning metric: PR-AUC.** Targets precision/recall on the {pct(d['prevalence'], 1)} churn minority (no-skill {d['test_prevalence']:.3f}). At the `0.50` cut-off accuracy is higher ({pct(f['acc']['default'], 1)} vs {pct(f['acc']['optimal'], 1)}), yet it earns **{usd(f['vs_default']['diff_per_1000'])} less** per 1,000 customers than the cost-optimal `{TH['threshold']:.2f}` cut-off.

**Class weights inflate probabilities without improving ranking** (same training CV folds):

| Model | Weighting | PR-AUC | Brier | Mean predicted probability | Calibration ECE |
|---|---|---|---|---|---|
{chr(10).join(cw_rows)}

All models are trained **unweighted** (`OOF ECE = {M['calibration']['raw_ece']:.3f}`); imbalance is handled in the cost threshold (`{TH['threshold']:.2f}`, plateau {TH['plateau_low']:.2f}–{TH['plateau_high']:.2f}). Test recall at fixed precision: {pct(rap['0.5']['recall'])} at 50%, {pct(rap['0.6']['recall'])} at 60%, {pct(rap['0.7']['recall'])} at 70%.

**Model vs simple rules** (held-out test set):

| Policy | Contacted | Precision | Recall | Net benefit per 1,000 | % of oracle |
|---|---|---|---|---|---|
{chr(10).join(strat_rows)}

![Strategy comparison](outputs/ml/figures/08_strategy_comparison.png)

Ranking customers by per-customer expected value (`p·s·V − C > 0`) shows a point difference of **{usd(va['diff_per_1000'])} per 1,000** (95% CI {usd(va['ci_low'])} to {usd(va['ci_high'])}) over the single global cut-off, which {va_sig_note}. Sensitivity analysis shows profitability down to a **{pct(S['breakeven_save_rate'], 1)}** save rate, with the optimal cutoff shifting from {S['optimal_threshold_min']:.2f} to {S['optimal_threshold_max']:.2f} across cost assumptions.

![Sensitivity](outputs/ml/figures/09_sensitivity.png)

## 6. Explainability (SHAP) and the business conclusion

Grouped log-odds SHAP attributions (exact additivity error `{M['shap']['additivity_error']:.1e}`):

| Driver | Share of the model's signal |
|---|---|
{chr(10).join(shap_rows)}

<table><tr>
<td><img src="outputs/ml/figures/10_shap_importance.png" width="400"></td>
<td><img src="outputs/ml/figures/11_shap_beeswarm.png" width="430"></td>
</tr></table>

Cross-model agreement with {challenger_label}: Spearman **{M['shap']['agreement']['spearman']:.3f}**, top-5 overlap **{M['shap']['agreement']['top5_overlap']}/5**. Individual customer explanations and the **{M['scoring']['call_list_size']:,}-customer** active retention call list (`outputs/ml/tables/retention_call_list.csv`) use out-of-fold predictions.

![Customer explanations](outputs/ml/figures/13_customer_explanations.png)

**Subgroup check** (test set, threshold {TH['threshold']:.2f}; neither attribute is a model input):

| Attribute | Group | n | Churn rate | Flagged | Recall | Precision | False-positive rate |
|---|---|---|---|---|---|---|---|
{chr(10).join(grp_rows)}

Gender is essentially equal ({pct(g_fem['flagged_share'])} vs {pct(g_mal['flagged_share'])} flagged). Seniors are flagged more often ({pct(g_sen['flagged_share'])} vs {pct(g_not['flagged_share'])}; false-positive rate {pct(g_sen['false_positive_rate'])} vs {pct(g_not['false_positive_rate'])}) because they churn more ({pct(g_sen['churn_rate'])} vs {pct(g_not['churn_rate'])}) and carry more of the high-risk traits{trait_note}; **dropping the column does not remove the gap**, and their false-positive rate is higher. For a *discount* that errs toward generosity; for any action that disadvantages the customer it would not be acceptable (see [`reports/model_card.md`](reports/model_card.md)).

**Business conclusion.** (1) Offer a retention deal above the {TH['threshold']:.0%} threshold, ranked by expected value. (2) **Pilot first**: randomise offers on the highest-risk customers to measure the real save rate, the biggest assumption here. (3) Contract type is the strongest driver the company can actually influence (tenure is not a lever): trial incentives for moving month-to-month customers onto annual plans. The one-page version for stakeholders is [`reports/business_summary.pdf`](reports/business_summary.pdf).

## 7. Survival analysis, simulated pilot uplift & monitoring

### Survival-adjusted horizon (Kaplan–Meier & Cox PH)
{surv_block}

### Drift, calibration & lift monitoring
{mon_line}

![Monitoring lift, calibration, and PSI](outputs/ml/figures/15_monitoring_lift_calibration.png)

**How it runs in production.** Re-score the active base monthly with `scripts/score_customers.py` (or import `churn_ml.predict`), re-derive the threshold whenever offer cost, save rate or margin change, and monitor the share of customers above the threshold, calibration by decile and the population mix (retrain if calibration error exceeds `0.03`). The saved artefact (`models/churn_model.joblib` + `model_metadata.json`) is the same pipeline refit on all {d['n_customers']:,} rows; reported metrics come from the train/test protocol.

**Limitations** (the same list is in the model card):

1. **The save rate is assumed.** The model predicts churn risk, not treatment response; some high-risk customers are lost causes. A randomised pilot or uplift model is needed to measure treatment response directly.
2. **One snapshot, no time axis.** Labels mean "had left by the snapshot"; scoring current customers assumes risk behaves the same next period. Out-of-time validation needs dated snapshots.
3. **Sample data.** IBM's Telco dataset describes a fictional telco; the ceiling (ROC-AUC ~0.85) and the dominance of a few features may not transfer to a real operator.
4. **Price vs product.** Fibre customers pay more *and* churn more; this data cannot separate the two. A price experiment could.
5. **Wide intervals.** About {n_test_churn} test-set churners: differences below 0.01 AUC are ties.
6. **Protected attributes.** `gender` and `SeniorCitizen` are excluded, but proxies remain (see the subgroup table).

## 8. How to run & CI

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt && pip install -e . --no-deps
python scripts/run_analysis.py          # Phase 1: SQL (01-10 incl. CTE/window queries), stats, web dashboard
python scripts/run_ml.py                # Phase 2: hash split, tuning, CV, threshold, SHAP, saved model
python scripts/run_survival_uplift.py   # Kaplan-Meier, Cox PH, survival horizon, synthetic uplift
python scripts/check_monitoring.py        # PSI drift, decile calibration, gains & lift chart
python scripts/build_reports.py         # Regenerates README.md, business_summary.pdf/.md, model_card.md, playbook ML block
python scripts/score_customers.py       # Batch scoring CLI
streamlit run dashboards/streamlit/app.py
python -m pytest
```

`python scripts/run_ml.py --quick` is a fast smoke run (tiny tuning budget; numbers are not final). GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the `pytest` suite automatically on every push and pull request to `main`. The notebook is executed and already contains its outputs.

## Reproducibility and testing

* **Deterministic.** Fixed seeds and a `SHA-256(customerID)` split everywhere; `build_reports.py` generates all tables and headline metrics in `README.md`, `business_summary.md/.pdf`, and `model_card.md` directly from `metrics.json`, and the notebook asserts that its live numbers equal the stored ones.
* **Tested versions:** Python {vers['python']}, pandas {vers['pandas']}, NumPy {vers['numpy']}, scikit-learn {vers['scikit-learn']}, XGBoost {vers['xgboost']}, LightGBM {vers['lightgbm']}, SHAP {vers['shap']}, Optuna {vers['optuna']} (`requirements-lock.txt`). The **lower bounds** in `requirements.txt` are verified as well.
* **Cross-platform:** text files are read and written as UTF-8 explicitly and the PDF uses the fonts bundled with matplotlib, so nothing depends on the operating system's locale or installed fonts.
* **Tests (`pytest`):** data cleaning, SQL JOIN round trip, and CTE/window queries (`09`–`10`); leakage guards and hash-split order invariance; cost-matrix closed-form math; SHAP additivity; the pre-declared selection rule; the `churn_ml.predict` scoring module; PSI & decile calibration; Kaplan–Meier & Cox PH survival; regression tests for Phase 1 fixes; and automated verification that every table and figure in `README.md` matches `metrics.json`.

## Repository structure

```
.github/workflows/ci.yml     GitHub Actions CI (runs pytest on push/PR)
.streamlit/config.toml       Light SaaS theme for Streamlit
pyproject.toml               Package metadata (pip install -e .) and dev extras
scripts/run_analysis.py      Phase 1: cleaning, SQL queries (01-10), statistics, web dashboard
scripts/run_ml.py            Phase 2: hash split, models, tuning, threshold, SHAP, saved model
scripts/check_monitoring.py  PSI drift, decile calibration, and cumulative lift/gains check
scripts/run_survival_uplift.py  Kaplan-Meier, Cox PH, survival horizons, synthetic pilot uplift
scripts/build_reports.py     Generates README.md, business_summary.pdf/.md, and model_card.md from metrics.json
scripts/score_customers.py   Score new customers with the saved model
data/raw/telco_customer_churn.csv
sql/analysis/                Phase 1 SQL queries (01-10, incl. CTE + window cohort & decile lift)
sql/features/                Warehouse schema + relational JOIN for modelling table
src/churn_analysis/          Phase 1 package (cleaning, statistics, KPIs, charts, dashboard)
src/churn_ml/                Phase 2 package (features, models, tuning, evaluation, business, explain, predict, survival, monitoring, report)
notebooks/01_churn_prediction_end_to_end.ipynb     Executed narrative notebook with reproducibility assertions
models/churn_model.joblib    Saved pipeline (+ model_metadata.json, shap_background.csv)
outputs/analysis/figures/    Phase 1 chart PNGs
outputs/analysis/tables/     Phase 1 SQL, statistical, and driver-model CSVs
outputs/ml/figures/          Phase 2 ML, monitoring, survival, and synthetic uplift figures
outputs/ml/tables/           Phase 2 evaluation, business, monitoring, and survival CSVs
outputs/ml/metrics.json      Master metrics store driving reports and README.md
reports/business_summary.pdf One-page stakeholder brief
reports/model_card.md        Model governance card
reports/retention_playbook.md   Segment-level retention playbook
dashboards/web/index.html    Interactive offline HTML dashboard (hosted via GitHub Pages)
dashboards/streamlit/app.py  Interactive Streamlit workspace (ChurnIQ)
docs/ANALYST_PROJECT_REVIEW.md   Audit of the Phase 1 analyst module
tests/                       pytest suite (leakage, SQL, cost math, SHAP, monitoring, survival, docs consistency)
```

## 9. Phase 1 descriptive analysis & SQL CTE/window queries

Reproduce with `python scripts/run_analysis.py`; details in [`reports/retention_playbook.md`](reports/retention_playbook.md).

* Overall churn **{kpis['churn_rate_pct']:.2f}%** ({kpis['churned_customers']:,} of {kpis['total_customers']:,}); **{usd(kpis['annual_revenue_lost_to_churn'])}** of annualised revenue already left with churned customers (month-to-month alone: {usd(rev_lost.loc['Month-to-month', 'annual_revenue_lost'])}).
* **Contract type is the strongest statistical driver** (Cramér's V {chi.loc['Contract', 'cramers_v']:.2f}), followed by tenure ({chi.loc['TenureBucket', 'cramers_v']:.2f}), internet service ({chi.loc['InternetService', 'cramers_v']:.2f}), and payment method ({chi.loc['PaymentMethod', 'cramers_v']:.2f}). Month-to-month churns at {af['m2m']:.1f}% vs {af['two_year']:.1f}% on two-year contracts; electronic check at {pay.loc['Electronic check', 'churn_rate_pct']:.1f}%; months 0–12 at {af['first_year']:.1f}%.
* Highest-risk segment: **{af['seg_name']}**, {af['seg_rate']:.1f}% churn ({af['seg_n']:,} customers). Both Tech Support & Online Security churn at {af['both_support']:.1f}% vs {af['no_support']:.1f}% with neither.
* SQL CTE + window queries (`09_cohort_retention_windows.sql`, `10_decile_lift_cte.sql`) compute within-contract cohort retention and risk-proxy decile lift directly in SQLite.

![Top churn drivers](outputs/analysis/figures/07_top_churn_drivers.png)

## Data and licence

Data: IBM sample dataset [*Telco Customer Churn*](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (a fictional telco), as distributed on Kaggle; check the current licence and availability before redistributing. Code: MIT (see `LICENSE`).
"""


def _update_retention_playbook(M: dict) -> Path:
    """Refresh the Phase 2 model-targeting paragraph in reports/retention_playbook.md from metrics.json."""
    path = REPORTS_DIR / "retention_playbook.md"
    if not path.exists():
        return path
    f = _facts(M)
    T, TH, A, d = f["T"], f["TH"], f["A"], f["d"]
    top = f["top"]
    new_block = (
        "## From segments to individuals: model-based targeting\n\n"
        "The segment rules above are a starting point. The predictive phase\n"
        "(`src/churn_ml`, `notebooks/01_churn_prediction_end_to_end.ipynb`) scores every\n"
        f"customer: held-out ROC-AUC {T['roc_auc'][0]:.3f} (95% CI {T['roc_auc'][1]:.3f}\u2013{T['roc_auc'][2]:.3f}). Under the stated economics\n"
        f"(offer cost {usd(A['offer_cost'])}, {pct(A['save_rate'])} of would-be churners saved, {pct(A['gross_margin'])} margin, {A['horizon_months']}-month horizon),\n"
        f"offering a retention deal to customers above a {pct(TH['threshold'])} churn probability earns\n"
        f"**{usd(f['nb'][0])} per 1,000 customers** (95% CI {usd(f['nb'][1])}\u2013{usd(f['nb'][2])}) \u2014 {usd(f['vs_rule']['diff_per_1000'])} more than the best of the\n"
        f"segment rules above (\"offer everyone on a month-to-month contract\"; CI {usd(f['vs_rule']['ci_low'])}\u2013{usd(f['vs_rule']['ci_high'])}).\n"
        f"The model's biggest drivers confirm the segments: {top[0]['label'].lower()} ({pct(top[0]['share_of_total'])} of the model's\n"
        f"signal), {top[1]['label'].lower()} ({pct(top[1]['share_of_total'])}) and {top[2]['label'].lower()} ({pct(top[2]['share_of_total'])}). A ranked list of\n"
        f"{f['call']['call_list_size']:,} currently-active customers worth contacting, each with their top-3 reasons, is\n"
        "in `outputs/ml/tables/retention_call_list.csv`. The save rate is an assumption \u2014\n"
        "pilot before scaling (see `reports/business_summary.pdf`)."
    )
    text = path.read_text(encoding="utf-8")
    updated = re.sub(
        r"## From segments to individuals: model-based targeting\n\n.*?(?=\n\n## Suggested KPIs)",
        new_block,
        text,
        flags=re.S,
    )
    path.write_text(updated, encoding="utf-8")
    return path


def build_all() -> list[Path]:
    M = load_metrics()
    REPORTS_DIR.mkdir(exist_ok=True)
    chart = summary_chart(M, config.ML_FIGURES / "14_summary_chart.png")
    out = [
        REPORTS_DIR / "business_summary.md",
        REPORTS_DIR / "business_summary.pdf",
        REPORTS_DIR / "model_card.md",
        _update_retention_playbook(M),
        config.BASE_DIR / "README.md",
    ]
    out[0].write_text(business_summary_markdown(M), encoding="utf-8")
    business_summary_pdf(M, out[1], chart)
    out[2].write_text(model_card_markdown(M), encoding="utf-8")
    out[4].write_text(readme_markdown(M), encoding="utf-8")
    return out

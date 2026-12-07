"""Generate the stakeholder-facing reports from outputs/ml/metrics.json.

    python scripts/build_reports.py

Writes reports/business_summary.md, reports/business_summary.pdf (exactly one page) and
reports/model_card.md.  Every number is read from metrics.json, so the documents cannot drift
from the results -- re-run `run_ml.py` (e.g. with different --offer-cost / --save-rate) and then
this script, and everything refreshes.
"""
from __future__ import annotations

import json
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
                f"* `SeniorCitizen`: dropping it changes CV PR-AUC by {sen['logreg_log_tenure']:+.4f} (logistic regression) and "
                f"{sen['xgboost']:+.4f} (XGBoost): no measurable contribution once the other features are in.\n"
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
Rank current customers by churn risk and decide who receives a retention offer, using the cost-based threshold **{TH['threshold']:.2f}**
(near-optimal between {TH['plateau_low']:.2f} and {TH['plateau_high']:.2f}). Outputs: churn probability, risk tier, expected net benefit, top-3 risk drivers per customer.

**Not intended for:** decisions that could harm customers (price increases, service restrictions), use on populations unlike the training data
(this is one fictional telco's snapshot), or interpreting the probabilities as precise forecasts of next month's churn.

## Data
IBM Telco Customer Churn: {d['n_customers']:,} customers, {pct(d['prevalence'], 1)} churned. Stratified 80/20 split (seed {config.RANDOM_STATE}); the {d['n_test']:,}-customer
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


def build_all() -> list[Path]:
    M = load_metrics()
    REPORTS_DIR.mkdir(exist_ok=True)
    chart = summary_chart(M, config.ML_FIGURES / "14_summary_chart.png")
    out = [REPORTS_DIR / "business_summary.md", REPORTS_DIR / "business_summary.pdf", REPORTS_DIR / "model_card.md"]
    out[0].write_text(business_summary_markdown(M), encoding="utf-8")
    business_summary_pdf(M, out[1], chart)
    out[2].write_text(model_card_markdown(M), encoding="utf-8")
    return out

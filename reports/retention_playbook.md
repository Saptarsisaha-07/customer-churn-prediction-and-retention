# Retention Playbook — Customer Churn Analysis

Every number on this page comes from `scripts/run_analysis.py` / `scripts/run_ml.py` on the IBM
Telco Customer Churn dataset (7,043 customers); the tables behind them live in
`outputs/analysis/tables/` and `outputs/ml/`. The prose is written by hand, so
`tests/test_docs_consistency.py` checks that the figures quoted here still match
the pipeline output.

## Headline numbers

| Metric | Value |
|---|---|
| Churn rate | **26.54%** (1,869 of 7,043 customers) |
| Retention rate | 73.46% |
| Annualized revenue lost to churn | **$1,669,570** |
| Average tenure — churned customers | 18.0 months |
| Average tenure — retained customers | 37.6 months |
| Average revenue per customer to date (mean TotalCharges) | $2,280 |
| **If churn drops 5 points:** customers retained | **352 / year** |
| **If churn drops 5 points:** gross revenue retained | **$314,574 / year** |

The 5-point scenario uses the average monthly spend of customers who
actually churn ($74.44), since those are the customers a retention
programme would be trying to keep — see `src/churn_analysis/kpi_calculations.py` for
the full assumption. It is **gross** revenue: it assumes every saved customer
stays a full year and ignores what the programme costs; the predictive phase
(last section) models the decision net of cost.

*(An earlier version showed an "Estimated CLV" of $244 = ARPU ÷ churn rate. That
formula needs a monthly churn rate, but 26.5% is a snapshot share, not a monthly
rate: it implied an average customer lifetime of 3.8 months against an observed
mean tenure of 32 months. It has been replaced by the observed figure above.)*

## The three highest-risk segments

Ranked by churn rate among segments large enough to act on
(≥ 30 customers). Full ranking in `outputs/analysis/tables/07_highest_risk_segment_combinations.csv`.

### 1. Month-to-month + Electronic check + 0–12 months tenure — 63.1% churn
**954 customers, 602 churned.** This is the single riskiest, highest-volume
segment in the base — nearly two out of three churn, and at 954 customers
it's too large to treat as an edge case.

**Why they leave:** No contract lock-in (month-to-month has 42.7% churn
company-wide, the strongest single driver in the dataset — Cramér's V =
0.41), paying by a manual/unlinked method (electronic check has 45.3%
churn vs. 15–19% for the three automatic-payment methods), and it's early
in the relationship (0–12 month tenure churns at 47.4% vs. 9.5% for
49+ months). All three risk factors stack in this one segment.

**Retention actions:**
1. **Contract upgrade offer inside the first 90 days.** Target these
   customers with a discounted 1-year contract offer before month 3 —
   one-year contracts churn at 11.3% vs. 42.7% for month-to-month, so
   even partial conversion has an outsized effect on this segment.
2. **Push autopay enrollment with a small incentive** (e.g., a one-time
   bill credit). Automatic payment methods (bank transfer, credit card)
   churn at roughly a third of the electronic-check rate; friction at
   bill-pay time is a plausible, actionable lever here.
3. **A structured 30/60/90-day onboarding check-in**, focused on this
   segment specifically since new, unlocked, manually-billed customers
   are demonstrably the most likely to leave before any loyalty forms.

### 2. Month-to-month + Electronic check + 13–24 months tenure — 51.3% churn
**355 customers, 182 churned.** The same risk combination as segment 1,
one tenure bucket later — these are customers who survived the first
year but are still exposed on two of the three risk factors.

**Retention actions:**
1. **A "second anniversary" loyalty offer** timed just before the
   24-month mark, since churn drops sharply in the 25–48 month bucket
   (20.4%) — the goal is to help borderline customers cross that
   threshold rather than lapse right before it.
2. **Bundle a support add-on at a discount.** Customers with both Tech
   Support and Online Security churn at 9.0% vs. 33.4% for customers
   with neither (`outputs/analysis/tables/05_churn_by_support_coverage.csv`) —
   this segment is a good candidate for a low-cost trial of either. (This is
   an association — customers who buy support are probably also more engaged —
   which is why it is a trial, not a rollout.)
3. **Repeat the contract-upgrade and autopay offers from segment 1**
   with sharper framing ("you've been with us over a year — lock in
   your rate"), since the underlying risk factors are identical.

### 3. Month-to-month + Bank transfer + 0–12 months tenure — 48.6% churn
**208 customers, 101 churned.** Notable because it shows the
month-to-month + low-tenure combination is high-risk even on an
automatic payment method — payment method alone doesn't fix it.

**Retention actions:**
1. **Contract upgrade offer**, same as segment 1 — contract type is the
   single strongest driver in the dataset (Cramér's V = 0.41), so it's
   the first lever to pull regardless of payment method.
2. **Fiber-optic service review for affected customers.** Fiber optic is
   the strongest *positive* churn driver in the multivariate model
   (standardized coefficient +0.43, odds ratio 1.54)
   — for this segment, a proactive call about service satisfaction or a
   pricing/speed-tier review is worth the cost of the call.
3. **Early-tenure engagement nudge** — a check-in or usage tips email in
   month 2–3, on the same logic as segment 1: this segment's risk is
   concentrated in the first year, so front-loading contact matters
   more than steady-state retention spend.

## What the data says drives churn, in order

From `outputs/analysis/tables/chi_square_results.csv` (categorical drivers,
ranked by Cramér's V) and `outputs/analysis/tables/logistic_regression_drivers.csv`
(multivariate model, ROC-AUC 0.844):

| Rank | Driver | Evidence |
|---|---|---|
| 1 | Contract type | χ² p < 0.001, Cramér's V = 0.41 (strongest categorical driver) |
| 2 | Tenure | χ² p < 0.001, V = 0.35; Welch t-test p < 0.001 (18.0 vs. 37.6 months) |
| 3 | Internet service (fiber optic) | χ² p < 0.001, V = 0.32; strongest positive coefficient in the logistic model (+0.43, odds ratio 1.54) |
| 4 | Payment method (electronic check) | χ² p < 0.001, V = 0.30 |
| 5 | Paperless billing | χ² p < 0.001, V = 0.19 |
| 6 | Support add-ons (Online Security / Tech Support) | χ² p < 0.001, V = 0.17 / 0.16; having both nearly quarters the churn rate (9.0% vs. 33.4% with neither) |

Dependents, senior-citizen status and several other features also test as
significant, with smaller effects. **Gender and phone service show no
association with churn** (Holm-adjusted p = 0.68).

**A note on Monthly Charges:** churned customers pay more on average
($74.44 vs. $61.27, Welch t-test p < 0.001) — but that is because fiber and
streaming bundles cost more and fiber customers churn more. Monthly Charges
cannot be separated from the service mix: **99.9% of its variance is explained
by which services a customer has** (R² = 0.999; VIF = 863 when included), so it
is excluded from the multivariate model. An earlier version of this analysis
kept it in, which produced a large *negative* coefficient and inflated the
fiber-optic coefficient from +0.43 to +0.77 — a collinearity artefact, not a
finding (the model's ROC-AUC is 0.844 with or without it; see
`outputs/analysis/tables/logistic_regression_collinearity_check.csv`). Consequence: this
data cannot tell whether fiber customers leave because of the product or because
of its price; a price test could.

## From segments to individuals: model-based targeting

The segment rules above are a starting point. The predictive phase
(`src/churn_ml`, `notebooks/01_churn_prediction_end_to_end.ipynb`) scores every
customer: held-out ROC-AUC 0.848 (95% CI 0.826–0.869). Under the stated economics
(offer cost $25, 25% of would-be churners saved, 50% margin, 12-month horizon),
offering a retention deal to customers above a 24% churn probability earns
**$13,891 per 1,000 customers** (95% CI $11,606–$16,067) — $2,473 more than the best of the
segment rules above ("offer everyone on a month-to-month contract"; CI $1,750–$3,198).
The model's biggest drivers confirm the segments: tenure (21% of the model's
signal), internet service type (19%) and contract type (19%). A ranked list of
1,438 currently-active customers worth contacting, each with their top-3 reasons, is
in `outputs/ml/tables/retention_call_list.csv`. The save rate is an assumption —
pilot before scaling (see `reports/business_summary.pdf`).

## Suggested KPIs to track after rollout

- Churn rate by segment (contract × payment method × tenure bucket), monthly
- Contract-upgrade acceptance rate among month-to-month customers offered a switch
- Autopay enrollment rate among electronic-check customers
- Offer save rate (treated vs. held-out customers) — the one number this analysis cannot supply
- Churn rate specifically within the 0–12 month tenure band, as a leading indicator

# Review of the Phase 1 Analyst Module

Phase 1 of this project is **Customer Churn Analysis and Retention Strategy** (descriptive analytics, SQL, statistical testing, and dashboarding).
Before building the predictive ML phase on top of it, the Phase 1 pipeline was audited and hardened. This note records what was checked, what was found, and the fixes implemented (each covered by a regression test in `tests/test_analyst_fixes.py`).

## Verdict

The **mechanics were sound**: the pipeline regenerated every output byte-for-byte (tables, JSON, dashboard HTML,
cleaned CSV), the SQL was correct, the 11 blank `TotalCharges` rows were handled properly and the segment table had a
sensible minimum-size guard. But **two of the headline analytical results were wrong**, the write-up overclaimed in
several places, and a few labels contradicted each other. Everything below is fixed and covered by a regression test in
`tests/test_analyst_fixes.py`.

## How I audited

1. Read every module, SQL file and document.
2. Ran the pipeline in a scratch copy and diffed every regenerated output against the shipped one (identical, so
   nothing had been hand-edited).
3. Checked each number quoted in the README and playbook against the output tables.
4. Re-derived every questionable result independently (collinearity, CLV, within-bundle price effect) and executed the
   dashboard's JavaScript with Node to compare it with the Python figures.

## Findings

| # | Severity | Finding | Fix |
|---|---|---|---|
| 1 | **High** | `MonthlyCharges` is collinear with the service columns, so the driver chart and the README's explanation were wrong | Excluded from the driver model; VIF and a collinearity check are now computed on every run |
| 2 | **High** | The "CLV = ARPU / churn rate = $244" figure is invalid | Replaced by an observed metric (average revenue per customer to date, $2,280) |
| 3 | Medium | "Revenue at risk" was used for revenue that has *already* been lost | Terminology made consistent ("lost" = already gone; "at risk" reserved for forward-looking) |
| 4 | Medium | The 5-point churn reduction scenario ($314K/year) could be mistaken for net profit | Clarified as a gross revenue illustration; Phase 2 models net benefit after offer cost and save rate |
| 5 | Medium | Dashboard what-if drifted $140 from the README figure | Exact arithmetic in the page's JS; verified by running it |
| 6 | Low-Med | 5 modelled features were never tested; no multiple-comparison correction | All 17 features tested, Holm-adjusted p-values added |
| 7 | Low | "Fibre optic is the strongest single coefficient" was false; the driver table skipped a feature | Reworded; table completed |
| 8 | Low | Hygiene: unpinned requirements, unclosed SQLite handles, no automated tests | Fixed with pinned/bounded dependencies, `closing()` handles, and a full `pytest` suite |

### 1. `MonthlyCharges` collinearity (High)

**What was wrong.** The multivariate logistic model included `MonthlyCharges` alongside every service flag. In this dataset
the monthly bill is essentially a price list: the service columns explain **99.88%** of its variance (the scatter in
`outputs/ml/figures/02_price_is_a_price_list.png` sits on $5 price steps). Its variance inflation factor was **863**
(fibre-optic 148, no-internet 104). The consequences:

* `MonthlyCharges` appeared as the **#1 "protective driver"** (standardised coefficient -0.82), the top bar of the headline chart.
* The fibre-optic coefficient was inflated from **+0.43 to +0.77** by the same collinearity.
* Removing `MonthlyCharges` left the test ROC-AUC **unchanged (0.844 vs 0.844)**: it carried no information.

The README called the negative sign "Simpson's-paradox-style confounding ... plausibly a marker of a more bundled, invested
customer" and presented it as a genuinely interesting finding. The data do not support that story: among customers with
an *identical* service bundle, price varies by only about **$1** (SD $0.95, against $30.09 overall), and churn shows no
protective price gradient across the within-bundle price quartiles (32.7% / 27.0% / 26.8% / 33.6%, a U-shape, not a
decline). The original author had spotted the same problem for `TotalCharges` (it is excluded, with a comment) but missed
it for `MonthlyCharges`.

**Fix.** `MonthlyCharges` is excluded from the driver model. `src/churn_analysis/churn_driver_model.py` now computes the VIF of every retained
feature (max **2.8**), writes the evidence to `outputs/analysis/tables/logistic_regression_vif.csv` and
`logistic_regression_collinearity_check.csv`, and warns if any retained feature exceeds VIF 10. The hard-coded explanatory
print statement is gone, and the chart carries a footnote. A consequence worth stating: this data cannot tell whether fibre
customers leave because of the product or because of its price.

Reproduce the within-bundle check:

```python
import pandas as pd
df = pd.read_csv("data/processed/churn_cleaned.csv")
svc = ["InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport",
       "StreamingTV","StreamingMovies","PhoneService","MultipleLines"]
df["bundle"] = df[svc].astype(str).agg("|".join, axis=1)
g = df.groupby("bundle")["MonthlyCharges"]
df["resid"] = df["MonthlyCharges"] - g.transform("median")
sub = df[g.transform("size") >= 30]
print(sub["resid"].std())                                   # ~0.95
print(sub.groupby(pd.qcut(sub["resid"], 4), observed=True)["ChurnFlag"].mean())
```

### 2. The CLV figure (High)

**What was wrong.** `clv = ARPU / churn_rate = 64.76 / 0.2654 = $244`. That shorthand needs a *monthly* churn rate; 26.5% is
the share of customers flagged as churned in a one-off snapshot. Used as a monthly rate it implies an average customer
lifetime of 1 / 0.2654 = **3.8 months**, while the same customers have a mean tenure of **32.4 months** (a third of all
customers have 48+ months). The code comment even stated the assumption ("constant *monthly* churn probability") and then
fed it the wrong quantity.

A constant-hazard rescue (events / customer-months = 0.82% per month) is not defensible either: churn is heavily
front-loaded (roughly 21% per month in months 0-6 versus 0.15% after month 48), so any single-number CLV is misleading
without a survival model.

**Fix.** Replaced by an *observed* figure, average revenue per customer to date (mean `TotalCharges`, $2,280), in the KPIs,
dashboard and playbook. The ML phase uses an explicit, parameterised "value of a saved customer" with a
sensitivity analysis instead (`src/churn_ml/business.py`).

### 3. "Revenue at risk" vs "lost" (Medium)

The $1,669,570 is the annualised monthly revenue of customers who **already left** (`Churn = Yes`). The code and chart axis
said "lost"; the chart title, README and dashboard said "at risk". Realised loss and forward-looking exposure are different
quantities, and the ML phase needs the second one to mean something else, so the vocabulary is now strict. Renamed:
`sql/analysis/06_revenue_lost_by_contract.sql` (+ column), the chart and the dashboard labels.

### 4. Gross vs. net retention scenario (Medium)

The Phase 1 5-point churn-reduction scenario ($314,574/year) is a **gross arithmetic scenario**: 5% of customers × average churner monthly bill × 12,
assuming every retained customer stays a full year and ignoring offer and outreach costs. It is documented explicitly as a gross sizing metric in `reports/retention_playbook.md`,
while the predictive phase (`src/churn_ml/business.py`) models net economic benefit (`p × s × V − C`) with sensitivity analysis across offer costs and save rates.

### 5. Dashboard what-if drift (Medium)

The JavaScript rounded *customers saved* to an integer before multiplying (352 x $74.44 x 12 = $314,435) while the Python
formula did not ($314,574). Fixed by exporting the unrounded churned
ARPU and rounding only for display; verified by executing the page's own JS with Node (difference now < $0.01) and by
`test_what_if_arithmetic_and_dashboard_payload_agree`.

### 6. Statistical battery (Low-Medium)

`gender`, `PhoneService`, `MultipleLines`, `StreamingTV` and `StreamingMovies` are in the driver model but were never
tested, and 15 tests were run without a multiple-comparison correction. All 17 categorical features are now tested and
Holm-adjusted p-values are reported. Every original conclusion survives; the new information is that **`gender` and
`PhoneService` show no association with churn** (Holm-adjusted p = 0.68), which the ML phase relies on.

### 7. Statements that were not true

* "Fibre optic ... strongest single coefficient in the logistic model" was false even in the original (|`MonthlyCharges`| was
  larger) and is false in the corrected model too (tenure and two-year contract are larger in magnitude). Now: "strongest
  *positive* coefficient (+0.43, odds ratio 1.54)".
* The playbook's driver table was "ranked by Cramer's V" but skipped Paperless billing (V = 0.19). Added.
* The README and playbook said "nothing here is hand-typed". The tables are generated; the prose is not. Now stated
  accurately, and `tests/test_docs_consistency.py` checks the quoted figures against the pipeline output.

### 8. Engineering hygiene

* Dependencies are specified with tested bounds in `requirements.txt` and exact tested versions in `requirements-lock.txt`.
* `sqlite3` connections are wrapped in `contextlib.closing()` so handles are always closed cleanly across platforms.
* Derived `.db` files and tuning caches are excluded in `.gitignore`.
* Added an automated `pytest` suite covering the data layer, leakage guards, cost-matrix mathematics, SHAP additivity, the scoring API, and each analytical fix above.

## Scope choices

* The descriptive analysis statistics use all 7,043 rows, which is appropriate for historical reporting; the predictive ML phase performs all feature decisions, cross-validation, and threshold selection strictly on the training split.

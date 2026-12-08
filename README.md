# Customer Churn Prediction with Explainability and Business Cost

*Predict who will churn, explain why, and decide — in dollars — when a retention offer pays off.*

[![CI](https://github.com/Saptarsisaha-07/customer-churn-prediction-and-retention/actions/workflows/ci.yml/badge.svg)](https://github.com/Saptarsisaha-07/customer-churn-prediction-and-retention/actions/workflows/ci.yml)

**Live Demos:** [Streamlit App (`ChurnIQ`)](https://churniq-retention.streamlit.app/) · [Interactive Web Dashboard (GitHub Pages)](https://saptarsisaha-07.github.io/customer-churn-prediction-and-retention/dashboards/web/index.html) · [1-Page Executive Brief (PDF)](reports/business_summary.pdf)

On 7,043 IBM Telco customers (26.5% churned), a leakage-checked **log-tenure logistic regression** achieves **ROC-AUC 0.861** (95% CI 0.839-0.881) and **PR-AUC 0.686** on a deterministic `customerID`-hash held-out set, tying Optuna-tuned XGBoost and LightGBM within noise while staying naturally calibrated (`ECE = 0.008`). Optimising an explicit offer-cost / save-rate matrix shifts the action threshold from `0.50` to **24%**, capturing **86%** of churners at **49%** precision and generating **$14,751 net per 1,000 customers** (**+$2,577** over the best business rule), backed by grouped SHAP explanations, Kaplan–Meier & Cox survival horizons, and PSI/decile monitoring.

![Net benefit vs threshold](outputs/ml/figures/07_threshold_net_benefit.png)

---

## Headline results

| Question | Answer |
|---|---|
| **Who is likely to churn, and why?** | Customers early in tenure, on month-to-month contracts, with fibre-optic internet. SHAP shares: **tenure 21%**, **contract type 19%**, **internet service type 19%**. |
| **How good is the model?** | Held-out test set: **ROC-AUC 0.861** (95% CI 0.839-0.881), **PR-AUC 0.686** (no-skill 0.260). |
| **Does a tuned model beat a logistic-regression baseline?** | **Not once the baseline is fair.** Tuned LightGBM beats the *naive* baseline by +0.011 CV PR-AUC, but one `log(tenure)` term recovers all of it; XGBoost, LightGBM and the logistic model then tie within noise. |
| **At what threshold does a retention offer pay off?** | Contact customers above **24%** churn probability (near-optimal from 18% to 33%): catches **86%** of churners at **49%** precision, contacting 46% of customers. |
| **What is it worth?** | **$14,751 net per 1,000 customers** (95% CI $12,313–$17,291) under stated assumptions: **$2,577 more** than the best simple rule (CI $1,904–$3,309). Break-even save rate **4.2%**. |

> **Key takeaway:** the model class barely matters; the *decision* does. At the default 0.50 threshold the same model earns $12,488 per 1,000 customers, only $314 above the one-line rule "offer every month-to-month customer" ($12,174). Only the cost-based threshold turns predictions into net value, and accuracy would have picked the wrong cut-off.

## Dashboards & deliverables

| Deliverable | What it shows | How to open / run |
|---|---|---|
| **Interactive Web Dashboard** | Executive audit, KPI strip, risk gauges, live browser cost-threshold simulator, and call-list CSV exporter | **[Live Demo (GitHub Pages)](https://saptarsisaha-07.github.io/customer-churn-prediction-and-retention/dashboards/web/index.html)** · or open [`dashboards/web/index.html`](dashboards/web/index.html) offline |
| **Streamlit Workspace (`ChurnIQ`)** | 4-page interactive app: Overview, Accounts & Risk Map, Live Customer Scorer with grouped SHAP, Fairness/Diagnostics | **[Live App (Streamlit Cloud)](https://churniq-retention.streamlit.app/)** · or `streamlit run dashboards/streamlit/app.py` |
| **1-Page Executive Brief (PDF)** | Stakeholder summary of the 24% decision rule, net benefit comparison, and retention actions | [`reports/business_summary.pdf`](reports/business_summary.pdf) |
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
| Offer cost *C* | $25 | agent time + average discount redeemed |
| Save rate *s* | 25% | **not in the data** |
| Gross margin | 50% | conservative; ignores avoided re-acquisition cost |
| Horizon | 12 months | flat baseline; see [Section 7](#7-survival-analysis-simulated-pilot-uplift--monitoring) for survival-adjusted horizons |

> **Honesty box.** *s* cannot be estimated from this observational dataset (no treatment/control logs): the model predicts *who is likely to leave*, not *who will respond to an offer*. Change assumptions with `python scripts/run_ml.py --offer-cost 40 --save-rate 0.15`.

## 2. Data, deterministic split and leakage checks

* **Source:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 26.5% churned. `sql/features/00_schema.sql` normalises the flat file into four relational tables with primary keys and `CHECK` constraints, and `01_model_table.sql` rebuilds the modelling table with **JOINs** (tested lossless).
* **Deterministic hash split:** Per-customer `sha256` hash on `customerID` (seed 42, 80/20 target): **5,625 train / 1,418 held-out test** (368 churners, 26.0% churn). Split membership depends strictly on `customerID` and is invariant to row order or SQL join ordering. All ablation, tuning, model selection, and threshold search happen on the training split only.
* **Transparency note:** The pipeline reports test results on every run, and `SeniorCitizen` was dropped while looking at the old stratified test split because the subgroup check showed a large gap in flag rates. Because the new `customerID`-hash test set shares rows with that earlier training set, test numbers are less pristine than a one-shot evaluation; cross-validation on the training split confirms dropping it results in no change (<0.0001) (logistic) / -0.0007 (XGBoost) in PR-AUC.
* **Pipeline hygiene:** Whitelist feature selection (`customerID` and target never enter preprocessing); imputation, one-hot encoding, and scaling live inside the scikit-learn `Pipeline`.

**Leakage checks (training split):**

| Check | Result | Verdict |
|---|---|---|
| corr(`TotalCharges`, tenure × `MonthlyCharges`) | 0.9996 | redundant, not leaky |
| `TotalCharges` / (tenure × charge): churned vs retained | 0.9995 vs 1.0005 | identical, so it carries no label information |
| Best single-feature out-of-fold AUC (tenure) | 0.738 | far below the >0.9 a leaked column shows |
| AUC with **shuffled labels** (should be 0.5) | 0.501 | no label information leaks through preprocessing |
| Rows in duplicate-feature groups | 50 (0.9%) | negligible effect on CV |

**Features:** 15 used. Deliberately **not** used:

| Column | Reason |
|---|---|
| `gender` | no association with churn (chi-square test, see diagnostics.csv) and a protected attribute |
| `SeniorCitizen` | protected attribute (age) that adds no measurable signal once the other features are in (feature_ablation.csv, set H vs D) |
| `TotalCharges` | redundant with tenure x MonthlyCharges (r ~ 1) and carries no label information: collinear, not leaky |
| `MonthlyCharges` | a price list: almost fully determined by the service columns (R^2 ~ 1, VIF in the hundreds); adds no information |

## 3. EDA findings that changed the modelling choices

<table><tr>
<td><img src="outputs/ml/figures/01_tenure_shape.png" width="470"></td>
<td><img src="outputs/ml/figures/02_price_is_a_price_list.png" width="330"></td>
</tr></table>

1. **Churn is front-loaded** (left): risk falls steeply in early months and flattens, motivating `log(1 + tenure)` for the linear baseline.
2. **`MonthlyCharges` is a price list** (right): rebuilt from service flags with R² = 0.9988 (VIF 865), so excluding it prevents coefficient distortion.
3. **`gender` has no association with churn** (chi-square p = 0.71 on training split), so it is excluded.
4. **Month-to-month contracts, electronic check, and first-year tenure** form the descriptive rule benchmarks in Section 5.

## 4. Baselines, feature ablation, models and results

**Protocol.** Naive and `log(1 + tenure)` logistic baselines, Random Forest, XGBoost, and LightGBM are Optuna-tuned (TPE sampler; mean PR-AUC on `TUNING_CV_SEED`), then re-evaluated on fresh folds (`EVAL_CV_SEED`, mean ± SD over 15 folds):

| Model | Default PR-AUC | Tuned PR-AUC | ROC-AUC (tuned where applicable) |
|---|---|---|---|
| Logistic regression (naive baseline) | 0.6526 ± 0.026 | - | 0.8409 |
| Logistic regression (log-tenure baseline) | 0.6677 ± 0.031 | 0.6678 ± 0.031 | 0.8473 |
| Random Forest | 0.6550 ± 0.030 | 0.6578 ± 0.032 | 0.8452 |
| XGBoost | 0.6629 ± 0.030 | 0.6635 ± 0.029 | 0.8462 |
| LightGBM | 0.6626 ± 0.030 | 0.6640 ± 0.028 | 0.8470 |

![Model comparison](outputs/ml/figures/03_model_comparison.png)

**How much does a tuned model beat a logistic-regression baseline?**

| Comparison (CV PR-AUC, fresh folds) | Difference |
|---|---|
| Tuned LightGBM − **naive** logistic regression | **+0.011** |
| Tuned LightGBM − **log-tenure** logistic regression | **-0.0037** (paired SE 0.0017; LightGBM better on 6/15 folds) |

**Feature ablation** (CV PR-AUC over 10 folds on the training split):

| Feature set | # features | Logistic | XGBoost |
|---|---|---|---|
| A. all raw columns | 19 | 0.6671 | 0.6617 |
| B. A minus gender | 18 | 0.6682 | 0.6611 |
| C. B minus TotalCharges | 17 | 0.6683 | 0.6628 |
| D. C minus MonthlyCharges | 16 | 0.6682 | 0.6631 |
| E. C + 5 engineered features | 22 | 0.6689 | 0.6629 |
| F. D + 5 engineered features | 21 | 0.6691 | 0.6623 |
| G. C + engineered + billing-history charge/month | 23 | 0.6689 | 0.6585 |
| H. D minus SeniorCitizen  [chosen: 'lean'] | 15 | 0.6682 | 0.6624 |

**No set beats another beyond noise**, so the final model ships the lean one (set H): fewer columns, nothing measurable lost. `gender` is excluded because it has no statistical association with churn (chi-square p = 0.71) and is a protected attribute; `SeniorCitizen` is excluded because it is a protected attribute that adds no measurable signal once the remaining features are included (set H vs D: no change (<0.0001) logistic, -0.0007 XGBoost).

**Held-out test set** (1,418 customers, 368 churners; all models fitted on training split only):

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression (naive baseline) | 0.8538 | 0.6641 | 0.1310 |
| Logistic regression (log-tenure baseline) [final] | 0.8607 | 0.6859 | 0.1278 |
| Random Forest | 0.8572 | 0.6796 | 0.1297 |
| XGBoost | 0.8577 | 0.6830 | 0.1290 |
| LightGBM | 0.8587 | 0.6833 | 0.1286 |

Paired bootstrap (2,000 resamples): final minus LightGBM PR-AUC **+0.0026** (95% CI -0.0092 to +0.0144); final minus naive baseline ROC-AUC **+0.0069** (CI +0.0014 to +0.0125).

**Pre-declared selection rule:** highest mean CV PR-AUC; a challenger must beat the log-tenure baseline by more than 1 paired SE to displace it. Outcome: **Logistic regression (log-tenure baseline)** (`C = 87.044`). Override with `python scripts/run_ml.py --final-model xgboost`.

## 5. Why this metric, why this threshold, and what class imbalance did

**Tuning metric: PR-AUC.** Targets precision/recall on the 26.5% churn minority (no-skill 0.260). At the `0.50` cut-off accuracy is higher (82.4% vs 73.2%), yet it earns **$2,263 less** per 1,000 customers than the cost-optimal `0.24` cut-off.

**Class weights inflate probabilities without improving ranking** (same training CV folds):

| Model | Weighting | PR-AUC | Brier | Mean predicted probability | Calibration ECE |
|---|---|---|---|---|---|
| Logistic regression | none | 0.6682 | 0.1346 | 0.267 | 0.007 |
| Logistic regression | balanced | 0.6680 | 0.1631 | 0.413 | 0.146 |

All models are trained **unweighted** (`OOF ECE = 0.008`); imbalance is handled in the cost threshold (`0.24`, plateau 0.18–0.33). Test recall at fixed precision: 83% at 50%, 70% at 60%, 56% at 70%.

**Model vs simple rules** (held-out test set):

| Policy | Contacted | Precision | Recall | Net benefit per 1,000 | % of oracle |
|---|---|---|---|---|---|
| Contact everyone | 100% | 26% | 100% | $4,697 | 20% |
| Rule: all month-to-month customers | 56% | 41% | 89% | $12,174 | 52% |
| Rule: month-to-month + electronic check | 28% | 52% | 55% | $10,258 | 44% |
| Rule: month-to-month + first-year tenure | 29% | 49% | 55% | $7,705 | 33% |
| Model @ default 0.50 threshold | 21% | 70% | 56% | $12,488 | 54% |
| Model @ cost-optimal threshold (0.24) | 46% | 49% | 86% | $14,751 | 64% |
| Model, value-aware (per-customer break-even) | 43% | 49% | 80% | $15,063 | 65% |
| Oracle (contact exactly the churners) | 26% | 100% | 100% | $23,209 | 100% |

![Strategy comparison](outputs/ml/figures/08_strategy_comparison.png)

Ranking customers by per-customer expected value (`p·s·V − C > 0`) shows a point difference of **$312 per 1,000** (95% CI -$191 to $927) over the single global cut-off, which is **NOT statistically significant** (its 95% CI includes zero). Sensitivity analysis shows profitability down to a **4.2%** save rate, with the optimal cutoff shifting from 0.06 to 0.90 across cost assumptions.

![Sensitivity](outputs/ml/figures/09_sensitivity.png)

## 6. Explainability (SHAP) and the business conclusion

Grouped log-odds SHAP attributions (exact additivity error `1.3e-15`):

| Driver | Share of the model's signal |
|---|---|
| Tenure | 21% |
| Contract type | 19% |
| Internet service type | 19% |
| Multiple phone lines | 6% |
| Payment method | 5% |
| Paperless billing | 5% |

<table><tr>
<td><img src="outputs/ml/figures/10_shap_importance.png" width="400"></td>
<td><img src="outputs/ml/figures/11_shap_beeswarm.png" width="430"></td>
</tr></table>

Cross-model agreement with LightGBM: Spearman **0.936**, top-5 overlap **4/5**. Individual customer explanations and the **1,438-customer** active retention call list (`outputs/ml/tables/retention_call_list.csv`) use out-of-fold predictions.

![Customer explanations](outputs/ml/figures/13_customer_explanations.png)

**Subgroup check** (test set, threshold 0.24; neither attribute is a model input):

| Attribute | Group | n | Churn rate | Flagged | Recall | Precision | False-positive rate |
|---|---|---|---|---|---|---|---|
| gender | Female | 686 | 29% | 46% | 86% | 54% | 30% |
| gender | Male | 732 | 23% | 45% | 86% | 45% | 33% |
| SeniorCitizen | Not senior | 1181 | 23% | 40% | 83% | 46% | 28% |
| SeniorCitizen | Senior citizen | 237 | 43% | 71% | 95% | 57% | 54% |

Gender is essentially equal (46% vs 45% flagged). Seniors are flagged more often (71% vs 40%; false-positive rate 54% vs 28%) because they churn more (43% vs 23%) and carry more of the high-risk traits (73% vs 52% on month-to-month contracts, 70% vs 39% on fibre, 55% vs 31% paying by electronic check); **dropping the column does not remove the gap**, and their false-positive rate is higher. For a *discount* that errs toward generosity; for any action that disadvantages the customer it would not be acceptable (see [`reports/model_card.md`](reports/model_card.md)).

**Business conclusion.** (1) Offer a retention deal above the 24% threshold, ranked by expected value. (2) **Pilot first**: randomise offers on the highest-risk customers to measure the real save rate, the biggest assumption here. (3) Contract type is the strongest driver the company can actually influence (tenure is not a lever): trial incentives for moving month-to-month customers onto annual plans. The one-page version for stakeholders is [`reports/business_summary.pdf`](reports/business_summary.pdf).

## 7. Survival analysis, simulated pilot uplift & monitoring

### Survival-adjusted horizon (Kaplan–Meier & Cox PH)
Kaplan–Meier survival curves separate contract groups sharply (log-rank `p < 1e-300`), and a held-out Cox proportional hazards model (fitted on unscaled 0/1 one-hot indicators vs reference categories) achieves **C-index = 0.872** (`0.869` train). Using conditional expected remaining months over a 12-month cap replaces the flat 12-month horizon assumption with contract- and tenure-aware customer values:

| Contract | Customers | 12-mo KM survival | RMST (12 mo) | Conditional expected horizon (value) vs flat 12-mo |
|---|---|---|---|---|
| Month-to-month | 3,875 | 70.3% | 9.72 mo | 10.75 mo ($329) vs flat $369 |
| One year | 1,473 | 99.1% | 11.97 mo | 11.42 mo ($353) vs flat $375 |
| Two year | 1,695 | 100.0% | 12.00 mo | 11.89 mo ($357) vs flat $360 |

![Kaplan-Meier survival and Cox hazard ratios](outputs/ml/figures/16_survival_kaplan_meier.png)

> **Synthetic pilot & uplift simulation (not empirical findings).** Because the IBM dataset lacks treatment/control offer logs, `src/churn_ml/survival.py` includes an explicitly synthetic 50/50 randomised pilot benchmark with a T-learner: overall simulated uplift is **5.82 pp** and **12.28 pp** in the top 3 predicted-uplift deciles. **These uplift numbers depend directly on the invented treatment-effect formula and are not findings from real customer behaviour.**

![Simulated pilot uplift and Qini curve](outputs/ml/figures/17_simulated_uplift_qini.png)

### Drift, calibration & lift monitoring
**Monitoring demonstration (`scripts/check_monitoring.py`):** Compares the training split (5,625) against the held-out split (1,418) from the **same cross-sectional snapshot** — low drift (**max PSI = 0.0135** on `predicted_probability`, alert threshold `0.25`) is therefore expected by construction and **does not prove production stability** over time. On the held-out split: decile calibration **ECE = 0.0230**, **top-decile lift = 3.09x**, and **top-30% capture = 69.6%** of churners.

![Monitoring lift, calibration, and PSI](outputs/ml/figures/15_monitoring_lift_calibration.png)

**How it runs in production.** Re-score the active base monthly with `scripts/score_customers.py` (or import `churn_ml.predict`), re-derive the threshold whenever offer cost, save rate or margin change, and monitor the share of customers above the threshold, calibration by decile and the population mix (retrain if calibration error exceeds `0.03`). The saved artefact (`models/churn_model.joblib` + `model_metadata.json`) is the same pipeline refit on all 7,043 rows; reported metrics come from the train/test protocol.

**Limitations** (the same list is in the model card):

1. **The save rate is assumed.** The model predicts churn risk, not treatment response; some high-risk customers are lost causes. A randomised pilot or uplift model is needed to measure treatment response directly.
2. **One snapshot, no time axis.** Labels mean "had left by the snapshot"; scoring current customers assumes risk behaves the same next period. Out-of-time validation needs dated snapshots.
3. **Sample data.** IBM's Telco dataset describes a fictional telco; the ceiling (ROC-AUC ~0.85) and the dominance of a few features may not transfer to a real operator.
4. **Price vs product.** Fibre customers pay more *and* churn more; this data cannot separate the two. A price experiment could.
5. **Wide intervals.** About 368 test-set churners: differences below 0.01 AUC are ties.
6. **Protected attributes.** `gender` and `SeniorCitizen` are excluded, but proxies remain (see the subgroup table).

## 8. How to run & CI

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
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
* **Tested versions:** Python 3.13.7, pandas 3.0.5, NumPy 2.5.1, scikit-learn 1.9.0, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1, Optuna 5.1.0 (`requirements-lock.txt`). The **lower bounds** in `requirements.txt` are verified as well.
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

* Overall churn **26.54%** (1,869 of 7,043); **$1,669,570** of annualised revenue already left with churned customers (month-to-month alone: $1,450,165).
* **Contract type is the strongest statistical driver** (Cramér's V 0.41), followed by tenure (0.35), internet service (0.32), and payment method (0.30). Month-to-month churns at 42.7% vs 2.8% on two-year contracts; electronic check at 45.3%; months 0–12 at 47.4%.
* Highest-risk segment: **month-to-month + electronic check + 0-12 months of tenure**, 63.1% churn (954 customers). Both Tech Support & Online Security churn at 9.0% vs 33.4% with neither.
* SQL CTE + window queries (`09_cohort_retention_windows.sql`, `10_decile_lift_cte.sql`) compute within-contract cohort retention and risk-proxy decile lift directly in SQLite.

![Top churn drivers](outputs/analysis/figures/07_top_churn_drivers.png)

## Data and licence

Data: IBM sample dataset [*Telco Customer Churn*](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (a fictional telco), as distributed on Kaggle; check the current licence and availability before redistributing. Code: MIT (see `LICENSE`).

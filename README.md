# Customer Churn Prediction with Explainability and Business Cost

*Predict who will churn, explain why, and decide - in dollars - when a retention offer pays off.*

**Data Analytics & Data Science** | Python · SQL · scikit-learn · XGBoost · LightGBM · Optuna · SHAP · Streamlit · Plotly · pytest

This project turns a descriptive churn analysis (SQL, statistics, dashboard: **Phase 1**) into a predictive,
decision-oriented one (**Phase 2**). I audited and corrected Phase 1 first ([what I found](docs/ANALYST_PROJECT_REVIEW.md)),
then built the modelling on a leakage-checked protocol with a held-out test set. The goal was not a high accuracy number; it was to
**choose the metric from the business cost of missing a churner, pick a decision threshold, and explain the drivers.**

## Headline results

| Question | Answer |
|---|---|
| **Who is likely to churn, and why?** | Customers early in their tenure, on month-to-month contracts, with fibre-optic internet. SHAP shares of the model's signal: **tenure 21%**, **internet service type 19%**, **contract type 19%**. |
| **How good is the model?** | Held-out test set: **ROC-AUC 0.848** (95% CI 0.826-0.869), **PR-AUC 0.672** (no-skill 0.265). |
| **Does a tuned model beat a logistic-regression baseline?** | **Not once the baseline is fair.** Tuned XGBoost beats the *naive* baseline by +0.014 PR-AUC, but one `log(tenure)` term recovers all of it; XGBoost, LightGBM and the logistic model then tie within noise. |
| **At what threshold does a retention offer pay off?** | Contact customers above **24%** churn probability (near-optimal from 20% to 32%): catches **83%** of churners at **50%** precision, contacting 44% of customers. |
| **What is it worth?** | **$13,891 net per 1,000 customers** (95% CI $11,606-$16,067) under the stated assumptions: **$2,473 more** than the best simple rule (CI $1,750-$3,198). Still profitable down to a **4.3% save rate**. |

> **The finding I would defend in an interview:** the model class barely matters; the *decision* does. At the default 0.50
> threshold the very same model earns $11,068 per 1,000 customers, *less* than the one-line rule
> "offer every month-to-month customer" ($11,419). Only the cost-based threshold turns predictions
> into money, and accuracy would have picked the wrong cut-off.

![Net benefit vs threshold](outputs/ml/figures/07_threshold_net_benefit.png)

## Dashboards & deliverables

| Deliverable | What it shows | How to open |
|---|---|---|
| **Offline Web Dashboard** | Executive audit, 7-node KPI strip, traffic-light risk gauges, live browser cost-threshold simulator, and top-250 call-list CSV exporter | Open [`dashboards/web/index.html`](dashboards/web/index.html) directly in any browser (zero install, works offline) |
| **Streamlit Workspace (`ChurnIQ`)** | 4-page interactive app: Overview, Accounts & Risk Map bubble explorer, Live Customer Scorer with grouped SHAP attributions, and Fairness/Diagnostics | Run `streamlit run dashboards/streamlit/app.py` |
| **1-Page Executive Brief (PDF)** | Stakeholder summary of the 24% decision rule, net benefit comparison, and retention actions | [`reports/business_summary.pdf`](reports/business_summary.pdf) |
| **Governance & Playbook** | Subgroup fairness check, leakage verification, assumptions, and segment-level actions | [`reports/model_card.md`](reports/model_card.md) · [`reports/retention_playbook.md`](reports/retention_playbook.md) |

## 1. The problem and the business cost of errors

A churn model is only useful if it changes a decision: **offer a retention deal, or don't.** Relative to doing nothing:

| | Contact (offer) | No contact |
|---|---|---|
| **Customer would churn** | TP: saved with probability *s* → **+ s·V − C** | FN: **0** (regret *s·V*) |
| **Customer would stay** | FP: wasted offer → **− C** | TN: **0** |

*V* = value of keeping the customer (monthly charge × margin × horizon), *C* = all-in cost of one offer, *s* = share of
would-be churners the offer retains. Contact customer *i* iff `p·s·V > C`, i.e. above the break-even probability `C / (s·V)`.
A missed churner costs *s·V*; a wasted offer costs *C*: **that ratio, not 0.5, sets the threshold.**

| Assumption | Value | Note |
|---|---|---|
| Offer cost *C* | $25 | agent time + average discount redeemed |
| Save rate *s* | 25% | **not in the data** |
| Gross margin | 50% | conservative; ignores avoided re-acquisition cost |
| Horizon | 12 months | how long a saved customer keeps generating margin |

> **Honesty box.** *s* cannot be estimated from this dataset (there is no treatment/control data): the model predicts *who is
> likely to leave*, not *who will respond to an offer*. Every dollar figure is conditional on these assumptions;
> [section 5](#5-why-this-metric-why-this-threshold-and-what-class-imbalance-did) shows how much they matter and the
> recommended next step is a randomised pilot. Change them with `python scripts/run_ml.py --offer-cost 40 --save-rate 0.15`.

## 2. Data, split strategy and leakage checks

* **Source:** IBM Telco Customer Churn (Kaggle): 7,043 customers, 26.5% churned.
  The file is flat; to mirror a warehouse, `sql/features/00_schema.sql` normalises it into four tables (keys and `CHECK` constraints)
  and `01_model_table.sql` rebuilds the modelling table with **JOINs** (a test proves the round trip is lossless). The dataset
  has no support-ticket table, so no "support-call" features exist; support coverage comes from the TechSupport / OnlineSecurity flags.
* **Split:** stratified 80 / 20 (seed 42): **5,634 train / 1,409 held-out test** (374 churners).
  Ablation, tuning, model selection and the threshold all use repeated stratified 5-fold CV on the training split; the CV folds
  used for *reporting* have different seeds from those used for *tuning*, so reported scores are not inflated by the search.
  The test set is used **only for reporting**: no model, hyper-parameter, threshold or performance-based feature decision is made with it.
  There is no date column (one snapshot), so a time-based split was impossible.
* **Transparency note.** The pipeline reports test results on every run, and I dropped `SeniorCitizen` *after* the subgroup check on the test set
  showed a large gap in flag rates; I then confirmed on cross-validation that dropping it changes PR-AUC by +0.0002 (logistic) / +0.0002 (XGBoost).
  Nothing else was decided with test labels, but treat the test numbers as very slightly less pristine than a one-shot evaluation.
* **Pipeline hygiene:** feature selection is a **whitelist** (the ID or the label cannot reach the model); imputation, one-hot
  encoding and scaling live inside the scikit-learn `Pipeline`, so they are learned on training folds only.

**Leakage checks** (including `TotalCharges` vs `tenure`, the classic Telco question; all on the training split):

| Check | Result | Verdict |
|---|---|---|
| corr(`TotalCharges`, tenure × `MonthlyCharges`) | 0.9996 | redundant, not leaky |
| `TotalCharges` / (tenure × charge): churned vs retained | 1.0007 vs 1.0009 | identical, so it carries no label information |
| Best single-feature out-of-fold AUC (tenure) | 0.738 | far below the >0.9 a leaked column shows |
| AUC with **shuffled labels** (should be 0.5) | 0.505 | no label information leaks through preprocessing |
| Rows in duplicate-feature groups | 49 (0.9%) | negligible effect on CV |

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

1. **Churn is front-loaded** (left): the risk falls steeply in the first months and then flattens, so a straight-line tenure term
   under-fits. This is why the logistic baseline gets a `log(1 + tenure)` term (section 4), and why trees have an easier time.
2. **`MonthlyCharges` is a price list** (right): it can be rebuilt from the service columns with R² = 0.9988 (VIF 848),
   so it adds no information and destabilises coefficients. Phase 1 had it as the #1 "protective driver", an artefact of this.
3. **`gender` has no association with churn** (chi-square p = 0.25 on the training split), so it is dropped.
4. **Month-to-month contracts, electronic-check payment and the first year** dominate the descriptive picture (Phase 1); these became the
   rule-based benchmarks the model has to beat (section 5).

## 4. Baselines, models and results

**Protocol.** Baselines first, then Random Forest, XGBoost and LightGBM. Two logistic-regression baselines: the **naive** one
(linear tenure) and a **fair** one with `log(1 + tenure)`. Hyper-parameters are tuned with **Optuna** (TPE sampler; 50 trials for
XGBoost and LightGBM, 12 for Random Forest, 25 for the logistic regression; objective = mean PR-AUC over repeated 5-fold CV).
Every model is then **re-evaluated on fresh folds**: mean ± SD over 15 folds.

| Model | Default PR-AUC | Tuned PR-AUC | ROC-AUC (tuned where applicable) |
|---|---|---|---|
| Logistic regression (naive baseline) | 0.6538 ± 0.016 | - | 0.8436 |
| Logistic regression (log-tenure baseline) | 0.6708 ± 0.018 | 0.6708 ± 0.017 | 0.8503 |
| Random Forest | 0.6594 ± 0.019 | 0.6644 ± 0.018 | 0.8473 |
| XGBoost | 0.6651 ± 0.019 | 0.6674 ± 0.019 | 0.8487 |
| LightGBM | 0.6646 ± 0.020 | 0.6667 ± 0.018 | 0.8493 |

![Model comparison](outputs/ml/figures/03_model_comparison.png)

**How much does a tuned model beat a logistic-regression baseline?**

| Comparison (CV PR-AUC, fresh folds) | Difference |
|---|---|
| Tuned XGBoost − **naive** logistic regression | **+0.014** |
| Tuned XGBoost − **log-tenure** logistic regression | **-0.003** (paired SE 0.0014; XGBoost better on only 5/15 folds) |

Boosting beats the *naive* baseline, but **one log transform of tenure recovers all of it**, after which the logistic regression is nominally the best
model. Without the fair baseline, any boosted model would have looked better than it really is. Complexity bought nothing here: most of the signal is a handful of
categorical features plus a non-linear tenure effect, and a well-specified linear model captures both.

**Does feature engineering help?** I built service counts, a support-bundle flag, auto-pay, the month-to-month × e-check combination and billing-history
charge-per-month, and tested them (PR-AUC, mean over 10 CV folds; the fold SD is about 0.018):

| Feature set | # features | Logistic | XGBoost |
|---|---|---|---|
| A. all raw columns | 19 | 0.6694 | 0.6645 |
| B. A minus gender | 18 | 0.6701 | 0.6640 |
| C. B minus TotalCharges | 17 | 0.6705 | 0.6660 |
| D. C minus MonthlyCharges | 16 | 0.6706 | 0.6658 |
| E. C + 5 engineered features | 22 | 0.6705 | 0.6641 |
| F. D + 5 engineered features | 21 | 0.6705 | 0.6648 |
| G. C + engineered + billing-history charge/month | 23 | 0.6707 | 0.6635 |
| H. D minus SeniorCitizen  [chosen: 'lean'] | 15 | 0.6708 | 0.6660 |

**No set beats another beyond noise**, so the final model ships the lean one (set H): fewer columns, nothing measurable lost. Dropping `SeniorCitizen` (a protected
attribute) costs nothing, so it is dropped too.

**Held-out test set** (all models fitted on the training split only; the selection had already been made on CV):

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression (naive baseline) | 0.8417 | 0.6540 | 0.1374 |
| Logistic regression (log-tenure baseline) [final] | 0.8482 | 0.6724 | 0.1346 |
| Random Forest | 0.8434 | 0.6560 | 0.1367 |
| XGBoost | 0.8490 | 0.6718 | 0.1342 |
| LightGBM | 0.8480 | 0.6671 | 0.1353 |

The final model's 95% bootstrap CIs are ROC-AUC 0.826-0.869 and PR-AUC 0.625-0.719, so gaps of a few thousandths between models are noise. Paired bootstrap:
final minus XGBoost PR-AUC +0.0005 (CI -0.0073 to +0.0083); final minus naive baseline ROC-AUC
+0.0065 (CI +0.0010 to +0.0118).

**Model selection rule (written into the code before any run):** highest mean CV PR-AUC; a challenger must beat the logistic baseline by more than one *paired*
standard error to displace it. Outcome: **logistic regression (log-tenure)**, tuned `C = 0.985`. `python scripts/run_ml.py --final-model xgboost` overrides the rule if you prefer to ship
XGBoost (the override is recorded in the metadata).

## 5. Why this metric, why this threshold, and what class imbalance did

**Tuning metric: PR-AUC.** The business problem is a precision/recall trade-off on the minority class (27% of customers), which PR-AUC measures directly (a
no-skill model scores 0.265); ROC-AUC is reported alongside. **Accuracy is the wrong yardstick:** predicting that nobody churns is 73.5% accurate. The default 0.50
cut-off is the *more accurate* (79.8%) but earns $2,824 **less** per 1,000 customers than the cost-optimal cut-off, which is only
73.8% accurate, barely above the do-nothing baseline.

**Class weights (a standard reflex for a minority class) do not help here.** Controlled test, same folds:

| Model | Weighting | PR-AUC | Brier | Mean predicted probability (true rate 0.265) | Calibration error |
|---|---|---|---|---|---|
| Logistic | none | 0.6708 | 0.1327 | 0.265 | 0.012 |
| Logistic | balanced | 0.6699 | 0.1617 | 0.412 | 0.146 |

Ranking is unchanged but predicted probabilities are inflated, and the business decision multiplies probabilities by dollar values. So **all models are trained
unweighted**, and imbalance is handled where it belongs: the decision threshold. The probabilities are already well calibrated (expected calibration error
0.012; sigmoid or isotonic recalibration changes Brier by less than 0.001), so none is applied.

**The threshold** comes from **out-of-fold predictions on the training split** (never the test set) and the cost matrix: the peak of the *smoothed* net-benefit curve
(24%), with a plateau of near-optimal thresholds (20%-32%) showing how forgiving the choice is. Out-of-fold and test agree
(precision 50.3% vs 50.4%; recall 83.5% vs 83.4%). Recall at fixed precision on the test set:
84% at 50%, 65% at 60%, 39% at 70%.

**Model vs simple rules** (test set, same customers, same economics):

| Policy | Contacted | Precision | Recall | Net benefit per 1,000 | % of perfect foresight |
|---|---|---|---|---|---|
| Contact everyone | 100% | 27% | 100% | $4,597 | 20% |
| Rule: all month-to-month customers | 55% | 42% | 88% | $11,419 | 50% |
| Rule: month-to-month + electronic check | 28% | 52% | 54% | $9,197 | 40% |
| Rule: month-to-month + first-year tenure | 29% | 50% | 55% | $7,233 | 32% |
| Model @ default 0.50 threshold | 21% | 65% | 51% | $11,068 | 48% |
| Model @ cost-optimal threshold (0.24) | 44% | 50% | 83% | $13,891 | 60% |
| Model, value-aware (per-customer break-even) | 41% | 50% | 77% | $14,776 | 64% |
| Oracle (contact exactly the churners) | 27% | 100% | 100% | $22,961 | 100% |

![Strategy comparison](outputs/ml/figures/08_strategy_comparison.png)

The cost-optimal model beats the best simple rule by **$2,473 per 1,000** (paired bootstrap 95% CI $1,750-$3,198); the same model at
0.50 is no better than that rule. Ranking customers by their own expected value (a per-customer break-even instead of one global cut-off) adds a further **$885
per 1,000** (CI $140-$1,719), so the call list in section 6 uses it.

**Sensitivity.** The save rate and offer cost are not in the data, so the threshold and payoff are recomputed over a grid. The **right threshold moves a lot** (0.06 to
0.91), another reason never to hard-code 0.5, and the campaign breaks even at a save rate of **4.3%** at the base-case offer cost.

![Sensitivity](outputs/ml/figures/09_sensitivity.png)

## 6. Tuning, explainability and the business conclusion

**SHAP**, in log-odds of churn, with one-hot columns **grouped back into the original feature** (so "Contract type" is one number). Additivity is verified exactly
(baseline + Σ SHAP = model log-odds; error 2e-15).

| Driver | Share of the model's signal |
|---|---|
| Tenure | 21% |
| Internet service type | 19% |
| Contract type | 19% |
| Multiple phone lines | 7% |
| Paperless billing | 6% |
| Payment method | 5% |

<table><tr>
<td><img src="outputs/ml/figures/10_shap_importance.png" width="400"></td>
<td><img src="outputs/ml/figures/11_shap_beeswarm.png" width="430"></td>
</tr></table>

**Do two very different model families agree on the drivers?** Yes: the Spearman correlation of global SHAP importance between the final model and XGBoost is
**0.961**. The same three features lead in both models (internet service and contract swap places); positions 4-7 reshuffle among features of similar, much smaller
importance (top-5 overlap 3/5). The same machinery explains individual customers:

![Customer explanations](outputs/ml/figures/13_customer_explanations.png)

**From model to action.** Every customer is scored **out-of-fold** (each by a model that never saw them) and explained by that same model. The retention call list
(`outputs/ml/tables/retention_call_list.csv`) holds the **1,438** currently-active customers whose expected benefit `p·s·V − C` is positive, ranked by it, each with
their top-3 risk drivers. The saved model scores new customers:

```
python scripts/score_customers.py --input my_customers.csv --output scored.csv
```

**Subgroup check** (test set, threshold 24%). Neither attribute is a model input; they are checked because retention offers should not be allocated unevenly for reasons unrelated to churn:

| Attribute | Group | n | Churn rate | Flagged | Recall | Precision | False-positive rate |
|---|---|---|---|---|---|---|---|
| gender | Female | 716 | 26% | 43% | 83% | 50% | 29% |
| gender | Male | 693 | 27% | 45% | 84% | 51% | 30% |
| SeniorCitizen | Not senior | 1175 | 24% | 40% | 80% | 48% | 27% |
| SeniorCitizen | Senior citizen | 234 | 41% | 64% | 94% | 59% | 44% |

Gender is essentially equal (43% vs 45% flagged). Seniors are flagged more often (64% vs 40%) because they churn more (41% vs 24%)
and carry more of the high-risk traits (71% vs 52% on month-to-month contracts, 73% vs 38% on fibre, 52% vs 30% paying by electronic check);
**dropping the column does not remove the gap**, and their false-positive rate is higher. For a *discount* that errs toward generosity; for any
action that disadvantages the customer it would not be acceptable (see `reports/model_card.md`).

**Business conclusion.** (1) Offer a retention deal above the 24% threshold, ranked by expected value. (2) **Pilot first**: randomise offers on the highest-risk customers to measure the real
save rate, the biggest assumption here. (3) Contract type is the strongest driver the company can actually influence (tenure is not a lever): trial incentives for moving month-to-month
customers onto annual plans. The one-page version for stakeholders is [`reports/business_summary.pdf`](reports/business_summary.pdf).

## 7. Deployment and limitations

**How it runs in production.** Re-score the active base monthly with `scripts/score_customers.py` (or import `churn_ml.predict`), re-derive the threshold whenever offer cost, save rate or margin
change, and monitor the share of customers above the threshold, calibration by decile and the population mix (retrain if calibration error exceeds 0.03). The saved artefact
(`models/churn_model.joblib` + `model_metadata.json`) is the same pipeline refit on all 7,043 rows; reported metrics come from the train/test protocol.

**Limitations** (the same list is in the model card):

1. **The save rate is assumed.** The model predicts churn risk, not treatment response; some high-risk customers are lost causes. A randomised pilot or uplift model is needed to measure treatment response directly.
2. **One snapshot, no time axis.** Labels mean "had left by the snapshot"; scoring current customers assumes risk behaves the same next period. Out-of-time validation needs dated snapshots.
3. **Sample data.** IBM's Telco dataset describes a fictional telco; the ceiling (ROC-AUC ~0.85) and the dominance of a few features may not transfer to a real operator.
4. **Price vs product.** Fibre customers pay more *and* churn more; this data cannot separate the two. A price experiment could.
5. **Wide intervals.** About 374 test-set churners: differences below 0.01 AUC are ties.
6. **Protected attributes.** `gender` and `SeniorCitizen` are excluded, but proxies remain (see the subgroup table).

## Repository structure

```
.streamlit/config.toml       Light SaaS theme for the Streamlit workspace
scripts/run_analysis.py      Phase 1: cleaning, SQL queries, statistics, dashboard
scripts/run_ml.py            Phase 2: models, tuning, threshold, SHAP, scoring, saved model
scripts/build_reports.py     Business summary (PDF + MD) and model card, generated from metrics.json
scripts/score_customers.py   Score new customers with the saved model
data/raw/telco_customer_churn.csv
sql/analysis/                Phase 1 analysis queries (01-08)
sql/features/                Warehouse schema + the JOIN that builds the modelling table
src/churn_analysis/          Phase 1 package (cleaning, statistics, KPIs, charts, dashboard)
src/churn_ml/                Phase 2 package: features, models, tuning, evaluation, business, explain, predict
notebooks/01_churn_prediction_end_to_end.ipynb     the executed end-to-end story
models/churn_model.joblib    the saved pipeline (+ model_metadata.json, shap_background.csv)
outputs/analysis/figures/    Phase 1 chart PNGs
outputs/analysis/tables/     Phase 1 SQL, statistical, and driver-model CSVs
outputs/ml/figures/          every Phase 2 figure
outputs/ml/tables/           every Phase 2 table, incl. customer_risk_scores.csv and retention_call_list.csv
outputs/ml/metrics.json      every number quoted in this README
reports/business_summary.pdf one-page business summary (drivers, threshold, savings)
reports/model_card.md        what the model is, how well it works, where not to use it
reports/retention_playbook.md   Phase 1 segment-level recommendations
dashboards/web/index.html    Interactive Phase 1 + Phase 2 web dashboard (self-contained, works offline)
dashboards/streamlit/app.py  Interactive Streamlit workspace (Overview, Accounts & Risk Map, Live SHAP Scorer, Diagnostics)
docs/ANALYST_PROJECT_REVIEW.md   audit of the original analyst project
tests/                       pytest suite
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # or requirements-lock.txt for the exact tested versions
python scripts/run_analysis.py        # Phase 1, ~2 s
python scripts/run_ml.py              # Phase 2: ~2 min, or ~7 min the first time while the Optuna searches run (cached afterwards)
python scripts/build_reports.py       # business summary + model card
python scripts/score_customers.py     # demo scoring
streamlit run dashboards/streamlit/app.py   # interactive Streamlit dashboard
python -m pytest                      # test suite
```

`python scripts/run_ml.py --quick` is a fast smoke run (tiny tuning budget; numbers are not final). The notebook is executed and already contains its outputs.

## Reproducibility and testing

* **Deterministic.** Fixed seeds everywhere; two independent full runs (one with fresh tuning, one from cache) produced identical results on every reported line, and re-tuning reproduces the cached
  hyper-parameters exactly. The notebook asserts that its live numbers equal the stored ones.
* **Tested versions:** Python 3.13.7, pandas 3.0.5, NumPy 2.5.1, scikit-learn 1.9.0, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1, Optuna 5.1.0, Streamlit 1.64.0, Plotly 6.9.0 (`requirements-lock.txt`).
  The **lower bounds** in `requirements.txt` were tested too: on pandas 2.2.3, NumPy 1.26.4, scikit-learn 1.5.2, XGBoost 2.0.3, LightGBM 4.0.0, SHAP 0.46.0 and Optuna 3.5.0 the whole of Phase 1 and
  Phase 2 run and the test suite passes.
* **Cross-platform:** text files are read and written as UTF-8 explicitly and the PDF uses the fonts bundled with matplotlib, so nothing depends on the operating system's locale or installed fonts.
* **Tests (pytest):** data cleaning and the SQL round trip; leakage guards (batch-independence, training-only scaling, label shuffle); the cost maths against closed-form theory (the optimal
  threshold equals `C / (s·V)` on calibrated scores); SHAP additivity; the pre-declared selection rule; the scoring API; a regression test for every Phase 1 fix; and a check that the numbers quoted in
  the documents match `metrics.json`.

## Phase 1: what the descriptive analysis found

Reproduce with `python scripts/run_analysis.py`; details in [`reports/retention_playbook.md`](reports/retention_playbook.md). Interactive view: `dashboards/web/index.html`.

* Overall churn **26.54%** (1,869 of 7,043); **$1,669,570** of annualised revenue has already left with churned customers
  (month-to-month alone: $1,450,165).
* **Contract type is the strongest statistical driver** (Cramér's V 0.41), then tenure (0.35), internet service (0.32) and payment method (0.30).
  Month-to-month churns at 42.7% vs 2.8% on two-year contracts; electronic-check customers at 45.3%; the first year at 47.4%.
* Highest-risk segment: **month-to-month + electronic check + 0-12 months of tenure**, 63.1% churn (954 customers).
* Customers with both Tech Support and Online Security churn at 9.0% vs 33.4% with neither (an association).
* `gender` and `PhoneService` show no association with churn.

![Top churn drivers](outputs/analysis/figures/07_top_churn_drivers.png)

## What changed from the original analyst project

Two headline results were wrong (a collinear `MonthlyCharges` driver and an invalid $244 "CLV") and several labels were inconsistent. All fixed, each with a
regression test: [`docs/ANALYST_PROJECT_REVIEW.md`](docs/ANALYST_PROJECT_REVIEW.md).

## Resume bullets (every number below is in this repo)

* *Phase 2 (ATS-friendly):* Built and benchmarked churn-prediction models (logistic regression, XGBoost, LightGBM, Random Forest) on 7,043 customers with Python, SQL and scikit-learn: leakage-checked,
  cross-validated and Optuna-tuned against a fair baseline; hold-out ROC-AUC 0.848 (95% CI 0.826-0.869), showing boosting added nothing measurable over a log-tenure logistic model.
* Derived a cost-optimal retention threshold (24% churn probability) from an offer-cost / save-rate cost matrix: 83% recall at 50% precision and $13,891 net benefit per 1,000 customers
  (95% CI $11,606-$16,067), $2,473 above the best rule-based targeting; sensitivity analysis shows a 4.3% break-even save rate. Used SHAP to identify
  tenure, internet service type and contract type as the top churn drivers.
* *Phase 1 (corrected):* Analysed 7,043 telecom customers with SQL, Python and SciPy: identified contract type, tenure and payment method as the strongest churn drivers (Cramér's V 0.41 / 0.35 / 0.30), isolated a
  954-customer high-risk segment (63% churn) and sized $1.67M of annualised revenue already lost to churn; built an interactive offline HTML dashboard and a Streamlit decision app.

## Data and licence

Data: IBM sample dataset *Telco Customer Churn* (a fictional telco), as distributed on Kaggle; check the current licence and availability before redistributing. Code: MIT (see `LICENSE`).

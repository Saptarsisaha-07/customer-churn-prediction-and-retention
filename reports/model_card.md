# Model card: customer churn model

## Model details
* **Model:** Logistic regression with log-tenure (C=87.04) inside a scikit-learn `Pipeline` (whitelist feature selection -> imputation -> one-hot / scaling -> estimator).
* **Selection:** the tuned log-tenure logistic regression has the highest CV PR-AUC.
* **Task:** binary classification, probability that a customer has churned (label from the IBM Telco Customer Churn data).
* **Artefacts:** `models/churn_model.joblib` (refit on all 7,043 rows with the cross-validated hyper-parameters), `models/model_metadata.json`.
* **Versions:** Python 3.13.7, scikit-learn 1.9.0, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1, pandas 3.0.5, NumPy 2.5.1.

## Intended use
Rank current customers by churn risk and decide who receives a retention offer, using the cost-based threshold **0.24** (24%)
(near-optimal between 0.18 and 0.33). Outputs: churn probability, risk tier, expected net benefit, top-3 risk drivers per customer.

**Not intended for:** decisions that could harm customers (price increases, service restrictions), use on populations unlike the training data
(this is one fictional telco's snapshot), or interpreting the probabilities as precise forecasts of next month's churn.

## Data
IBM Telco Customer Churn: 7,043 customers, 26.5% churned. Deterministic SHA-256 hash 80/20 split on `customerID` (seed 42); the 1,418-customer
test set is used only for reporting: no model, hyper-parameter or threshold is chosen with it. *Transparency note:* the `SeniorCitizen` drop was prompted by the test-set subgroup check
and then confirmed on cross-validation (change in CV PR-AUC -0.0000); nothing else was decided with test labels. No time column exists, so no out-of-time validation was possible.
Leakage checks (training split): best single-feature out-of-fold AUC 0.738 (tenure);
shuffled-label AUC 0.501; `TotalCharges` is redundant with tenure x monthly charge
(r = 0.9996) but carries no label information; 50 rows (0.9%) sit in groups of identical-feature customers.

## Features
**Used (15):** Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, tenure.

**Deliberately not used:**

| Column | Reason |
|---|---|
| `gender` | no association with churn (chi-square test, see diagnostics.csv) and a protected attribute |
| `SeniorCitizen` | protected attribute (age) that adds no measurable signal once the other features are in (feature_ablation.csv, set H vs D) |
| `TotalCharges` | redundant with tenure x MonthlyCharges (r ~ 1) and carries no label information: collinear, not leaky |
| `MonthlyCharges` | a price list: almost fully determined by the service columns (R^2 ~ 1, VIF in the hundreds); adds no information |

Evidence (computed by the pipeline, not typed in):

* `gender`: chi-square p = 0.71 on the training split.
* `SeniorCitizen`: dropping it results in no change (<0.0001) (logistic regression) and -0.0007 (XGBoost) CV PR-AUC: no measurable contribution once the other features are in.
* `TotalCharges`: r = 0.9996 with tenure x MonthlyCharges.
* `MonthlyCharges`: R^2 = 0.9988 from the service columns; VIF 865 when included.

## Performance
Cross-validated on the training split (repeated 5-fold, fresh seeds; mean ± SD over 15 folds):

| Model | Stage | PR-AUC | ROC-AUC |
|---|---|---|---|
| Logistic regression (naive baseline) | default | 0.6526 ± 0.026 | 0.8409 ± 0.013 |
| Logistic regression (log-tenure baseline) | default | 0.6677 ± 0.031 | 0.8473 ± 0.013 |
| Random Forest | default | 0.6550 ± 0.030 | 0.8442 ± 0.013 |
| XGBoost | default | 0.6629 ± 0.030 | 0.8464 ± 0.013 |
| LightGBM | default | 0.6626 ± 0.030 | 0.8460 ± 0.012 |
| Logistic regression (log-tenure baseline) | tuned | 0.6678 ± 0.031 | 0.8473 ± 0.013 |
| Random Forest | tuned | 0.6578 ± 0.032 | 0.8452 ± 0.013 |
| XGBoost | tuned | 0.6635 ± 0.029 | 0.8462 ± 0.013 |
| LightGBM | tuned | 0.6640 ± 0.028 | 0.8470 ± 0.012 |

**Held-out test set (1,418 customers, 368 churners), 95% bootstrap CIs:**
ROC-AUC 0.861 (0.839-0.881); PR-AUC 0.686 (0.637-0.733) against a no-skill 0.260;
Brier 0.1278. At threshold 0.24: precision 49.1% (45.0%-53.1%),
recall 86.1% (82.5%-89.7%), F1 0.625, 46% of customers contacted.
Recall at fixed precision: 83% at 50%, 70% at 60%, 56% at 70%.

**Calibration:** expected calibration error 0.008 (out-of-fold); sigmoid / isotonic recalibration changed Brier by < 0.001, so none is applied.
Models are trained *unweighted*: class weights raised the mean predicted probability from 0.267 to 0.413 (true rate 0.267) without improving ranking.

## Business decision
Cost matrix: contact iff `p x s x V > C` with offer cost C = $25, save rate s = 25%, V = monthly charge x 50% margin x 12 months.
Net benefit on the test set: $14,751 per 1,000 customers (95% CI $12,313-$17,291); it beats the best simple rule by
$2,577 per 1,000 (CI $1,904-$3,309). Break-even save rate 4.2%.
Ranking customers by expected value (`p x s x V - C > 0`, a per-customer break-even) beats the single global threshold by $312 per 1,000
(CI -$191-$927), so the call list uses it.
**Accuracy is the wrong yardstick:** the default 0.50 cut-off is the more accurate (82.4% vs 73.2%) but earns
$2,263 less per 1,000 customers; at the cost-optimal threshold accuracy is barely above the 74.0% of predicting that nobody churns.
**s is an assumption**; the data contains no offer-response information.

## Explainability
SHAP, grouped by original feature (log-odds). Top drivers: Tenure (21%), Contract type (19%), Internet service type (19%), Multiple phone lines (6%), Payment method (5%).
Agreement with LightGBM (a very different model family): Spearman 0.936, top-5 overlap 4/5.

## Subgroup check (test set, threshold 0.24)
Neither attribute is a model input; they are checked because retention offers should not be allocated unevenly for reasons unrelated to churn.

| Attribute | Group | n | Churn rate | Flagged | Recall | Precision | False-positive rate |
|---|---|---|---|---|---|---|---|
| gender | Female | 686 | 29% | 46% | 86% | 54% | 30% |
| gender | Male | 732 | 23% | 45% | 86% | 45% | 33% |
| SeniorCitizen | Not senior | 1181 | 23% | 40% | 83% | 46% | 28% |
| SeniorCitizen | Senior citizen | 237 | 43% | 71% | 95% | 57% | 54% |

Read with care: subgroups are small. Senior citizens churn more often, so they are flagged more often; the false-positive rate is also higher for them,
meaning more non-churning seniors receive offers. For a *discount* this errs toward generosity; for any action that disadvantages the customer it would not be acceptable.

## Limitations and ethical considerations
1. **Assumed save rate** (see above): validate with a randomised pilot; the model is not an uplift model.
2. **Snapshot data:** labels mean "had left by the snapshot"; production use needs dated snapshots and out-of-time validation.
3. **Sample dataset:** IBM's fictional telco; the ceiling (ROC-AUC ~0.85) and feature dominance may not transfer.
4. **Protected attributes:** `gender` and `SeniorCitizen` are excluded from the model.
5. **Price vs. product:** fibre customers pay more *and* churn more; the data cannot separate the two.
6. **Wide intervals:** ~368 test churners; treat differences below 0.01 AUC as ties.

## Monitoring recommendations
Track the share of customers above the threshold, calibration (predicted vs. observed churn by decile), and the population mix monthly; retrain when
calibration error exceeds 0.03 or the mix shifts; re-derive the threshold whenever offer cost, save rate or margin changes (`python scripts/run_ml.py --offer-cost ... --save-rate ...`).

*Generated from outputs/ml/metrics.json by scripts/build_reports.py.*

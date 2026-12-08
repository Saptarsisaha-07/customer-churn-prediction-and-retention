# Customer churn: who to contact, and when it pays off
*Business summary | 7,043 customers, 26.5% churned | model: Logistic regression with log-tenure | hold-out ROC-AUC 0.861, PR-AUC 0.686*

## The decision
> **Offer a retention deal to customers whose predicted churn probability is above 24% (anything from 18% to 33% is near-optimal). That reaches 86% of the customers who would leave, contacting 46% of the base, with 49% of contacts being genuine churners.**

## Who is at risk
- The three biggest drivers are **tenure** (21% of the model's signal), **contract type** (19%) and **internet service type** (19%): together 60% of it.
- Month-to-month customers churn at 42.7% versus 2.8% on two-year contracts; the first year is the leakiest (47.4% churn in months 0-12).
- Highest-risk segment: month-to-month + electronic check + 0-12 months of tenure: 63.1% churn (954 customers).
- Customers with both Tech Support and Online Security churn at 9.0% versus 33.4% with neither (associations, not proven causes).

## What it is worth
At the cost-optimal cut-off the model earns **$14,751 per 1,000 customers** (95% CI $12,313 to $17,291), about $104,000 over 12 months for a base of 7,043. It beats the best simple rule by $2,577 per 1,000 (CI $1,904 to $3,309); at the default 0.50 cut-off it is only $314 per 1,000 better than that rule.

| Who gets an offer | Contacted | Net benefit per 1,000 customers | % of perfect-foresight benefit |
|---|---|---|---|
| Everyone | 100% | $4,697 | 20% |
| Simple rule: all month-to-month | 56% | $12,174 | 52% |
| Model, default 0.50 cut-off | 21% | $12,488 | 54% |
| Model, cost-optimal cut-off (0.24) | 46% | $14,751 | 64% |

<sub>Accuracy would have picked the 0.50 cut-off (82.4% accurate), which earns $2,263 less per 1,000 than the cost-optimal cut-off (73.2% accurate, barely above the 74.0% of predicting that nobody churns). The project optimises money, not accuracy. Assumptions (not in the data): offer cost $25, 25% of would-be churners saved by an offer, 50% margin, 12-month horizon. The campaign stays profitable down to a save rate of 4.2%; the best cut-off ranges from 0.06 to 0.90 across plausible costs, which is why 0.50 is the wrong default.</sub>

![Net benefit vs threshold](../outputs/ml/figures/14_summary_chart.png)

## What to do next
1. **Pilot before scaling.** Randomise offers (treated vs. held-out) on the highest-risk customers to measure the real save rate, the biggest assumption here.
2. **Start from the call list:** 1,438 currently-active customers whose expected benefit is positive, ranked by it, each with their top-3 reasons (outputs/ml/tables/retention_call_list.csv). Ranking by expected value beat a single cut-off by $312 per 1,000 (CI -$191 to $927).
3. **Test contract incentives.** Contract type is the strongest driver the company can actually influence (tenure is not a lever); trial discounts for moving month-to-month customers to annual plans.
4. **Re-score monthly and re-tune the cut-off** whenever offer costs or margins change.

## Caveats
- The model predicts who is likely to leave, not who will respond to an offer; some high-risk customers are lost causes.
- One data snapshot, no time axis: scoring current customers assumes risk behaves the same next period.
- The held-out set has only 368 churners, so intervals are wide (ROC-AUC 0.861, 95% CI 0.839-0.881); model differences under 0.01 are ties.

<sub>Generated from outputs/ml/metrics.json by scripts/build_reports.py.</sub>

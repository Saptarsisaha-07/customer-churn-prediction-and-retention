# Customer churn: who to contact, and when it pays off
*Business summary | 7,043 customers, 26.5% churned | model: Logistic regression with log-tenure | hold-out ROC-AUC 0.848, PR-AUC 0.672*

## The decision
> **Offer a retention deal to customers whose predicted churn probability is above 24% (anything from 20% to 32% is near-optimal). That reaches 83% of the customers who would leave, contacting 44% of the base, with 50% of contacts being genuine churners.**

## Who is at risk
- The three biggest drivers are **tenure** (21% of the model's signal), **internet service type** (19%) and **contract type** (19%): together 59% of it.
- Month-to-month customers churn at 42.7% versus 2.8% on two-year contracts; the first year is the leakiest (47.4% churn in months 0-12).
- Highest-risk segment: month-to-month + electronic check + 0-12 months of tenure: 63.1% churn (954 customers).
- Customers with both Tech Support and Online Security churn at 9.0% versus 33.4% with neither (associations, not proven causes).

## What it is worth
At the cost-optimal cut-off the model earns **$13,891 per 1,000 customers** (95% CI $11,606 to $16,067), about $98,000 over 12 months for a base of 7,043. It beats the best simple rule by $2,473 per 1,000 (CI $1,750 to $3,198); at the default 0.50 cut-off it falls below that one-line rule ($11,068 vs. $11,419).

| Who gets an offer | Contacted | Net benefit per 1,000 customers | % of perfect-foresight benefit |
|---|---|---|---|
| Everyone | 100% | $4,597 | 20% |
| Simple rule: all month-to-month | 55% | $11,419 | 50% |
| Model, default 0.50 cut-off | 21% | $11,068 | 48% |
| Model, cost-optimal cut-off (0.24) | 44% | $13,891 | 60% |

<sub>Accuracy would have picked the 0.50 cut-off (79.8% accurate), which earns $2,824 less per 1,000 than the cost-optimal cut-off (73.8% accurate, barely above the 73.5% of predicting that nobody churns). The project optimises money, not accuracy. Assumptions (not in the data): offer cost $25, 25% of would-be churners saved by an offer, 50% margin, 12-month horizon. The campaign stays profitable down to a save rate of 4.3%; the best cut-off ranges from 0.06 to 0.91 across plausible costs, which is why 0.50 is the wrong default.</sub>

![Net benefit vs threshold](../outputs/ml/figures/14_summary_chart.png)

## What to do next
1. **Pilot before scaling.** Randomise offers (treated vs. held-out) on the highest-risk customers to measure the real save rate, the biggest assumption here.
2. **Start from the call list:** 1,438 currently-active customers whose expected benefit is positive, ranked by it, each with their top-3 reasons (outputs/ml/tables/retention_call_list.csv). Ranking by expected value beat a single cut-off by $885 per 1,000 (CI $140 to $1,719).
3. **Test contract incentives.** Contract type is the strongest driver the company can actually influence (tenure is not a lever); trial discounts for moving month-to-month customers to annual plans.
4. **Re-score monthly and re-tune the cut-off** whenever offer costs or margins change.

## Caveats
- The model predicts who is likely to leave, not who will respond to an offer; some high-risk customers are lost causes.
- One data snapshot, no time axis: scoring current customers assumes risk behaves the same next period.
- The held-out set has only 374 churners, so intervals are wide (ROC-AUC 0.848, 95% CI 0.826-0.869); model differences under 0.01 are ties.

<sub>Generated from outputs/ml/metrics.json by scripts/build_reports.py.</sub>

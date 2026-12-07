"""
kpi_calculations.py
---------------------
The headline numbers for the README, the retention playbook, and the
dashboard: Churn Rate, Retention Rate, Annual Revenue Lost to Churn,
Average Tenure, Average Revenue per Customer to date, and -- the
analysis phase's business question -- what a 5-point churn reduction
is worth per year (gross, before the cost of any retention programme).

Terminology used throughout the project:
  * "revenue LOST"    = revenue that has already left with customers
                        labelled Churn = Yes (this module).
  * "revenue AT RISK" = forward-looking expected loss from customers who
                        are still active, from the ML model's churn
                        probabilities (src/churn_ml).

Every assumption behind a derived number is stated in a comment next
to it, on purpose: an interviewer's first question about any KPI
slide is usually "how did you get that number?".
"""
import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"
RESULTS_DIR = BASE_DIR / "outputs" / "analysis" / "tables"

CHURN_REDUCTION_SCENARIO_PTS = 5.0  # percentage points, as specified in the project brief


def compute_kpis(df: pd.DataFrame) -> dict:
    total_customers = len(df)
    churned = df.loc[df["Churn"] == "Yes"]
    retained = df.loc[df["Churn"] == "No"]
    churned_count = len(churned)

    churn_rate = churned_count / total_customers
    retention_rate = 1 - churn_rate

    avg_monthly_charge_churned = churned["MonthlyCharges"].mean()
    avg_monthly_charge_all = df["MonthlyCharges"].mean()

    # Revenue LOST: the annualised value of the monthly revenue that left with
    # customers who already churned (sum of their MonthlyCharges x 12). This is
    # "how much revenue is lost yearly" from the brief, read literally against
    # the customers labelled Churn = Yes in this snapshot.
    annual_revenue_lost = churned["MonthlyCharges"].sum() * 12

    # Average revenue per customer to date: mean TotalCharges. This is an
    # OBSERVED figure with no modelling assumptions.
    #
    # Why there is no "CLV = ARPU / churn rate" here (the first version had
    # one, $244): that shorthand needs a *monthly* churn rate, but the 26.5%
    # in this dataset is the share of customers flagged as churned in a
    # snapshot, not a monthly rate. Used as one, it implies an average
    # customer lifetime of 1 / 0.265 = 3.8 months -- while the very same
    # customers have an observed mean tenure of 32 months. A defensible CLV
    # needs a survival model (hazard is strongly tenure-dependent), so the ML
    # phase uses an explicit, parameterised "value of a saved customer" with
    # sensitivity analysis instead (src/churn_ml/business.py).
    avg_revenue_per_customer_to_date = df["TotalCharges"].mean()

    # Scenario: if churn were cut by CHURN_REDUCTION_SCENARIO_PTS percentage
    # points, how many customers would that save, and what's the annualised
    # revenue value of keeping them -- using the average spend of customers
    # who actually do churn, since those are the customers a retention
    # programme would be trying to keep. This is GROSS revenue: it assumes each
    # saved customer stays a full year and ignores what the programme costs.
    reduction_fraction = CHURN_REDUCTION_SCENARIO_PTS / 100
    customers_saved = total_customers * reduction_fraction
    annual_revenue_saved = customers_saved * avg_monthly_charge_churned * 12

    return {
        "total_customers": total_customers,
        "churned_customers": churned_count,
        "retained_customers": total_customers - churned_count,
        "churn_rate_pct": round(churn_rate * 100, 2),
        "retention_rate_pct": round(retention_rate * 100, 2),
        "avg_tenure_months_all": round(df["tenure"].mean(), 1),
        "avg_tenure_months_churned": round(churned["tenure"].mean(), 1),
        "avg_tenure_months_retained": round(retained["tenure"].mean(), 1),
        "avg_monthly_charge_all": round(avg_monthly_charge_all, 2),
        "avg_monthly_charge_churned": round(avg_monthly_charge_churned, 2),
        "annual_revenue_lost_to_churn": round(annual_revenue_lost, 2),
        "avg_revenue_per_customer_to_date_usd": round(avg_revenue_per_customer_to_date, 2),
        "churn_reduction_scenario_pts": CHURN_REDUCTION_SCENARIO_PTS,
        "customers_saved_at_scenario_cut": round(customers_saved),
        "annual_revenue_saved_at_scenario_cut": round(annual_revenue_saved, 2),
    }


def run() -> dict:
    df = pd.read_csv(PROCESSED_CSV)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    kpis = compute_kpis(df)
    with open(RESULTS_DIR / "kpi_summary.json", "w", encoding="utf-8") as f:
        json.dump(kpis, f, indent=2)
    pd.DataFrame([kpis]).to_csv(RESULTS_DIR / "kpi_summary.csv", index=False)
    return kpis


if __name__ == "__main__":
    for key, value in run().items():
        print(f"{key}: {value}")

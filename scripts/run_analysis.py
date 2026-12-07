"""
run_analysis.py
=================
Master pipeline for the Customer Churn Analysis & Retention Strategy
project. Running this one script reproduces every number quoted in
the README, the retention playbook, and the dashboard:

    python scripts/run_analysis.py

Steps
-----
1. Clean the raw Telco Customer Churn data             -> src/churn_analysis/data_cleaning.py
2. Load it into SQLite, run the business SQL queries    -> src/churn_analysis/sql_analysis.py
3. Run chi-square + t-test hypothesis tests              -> src/churn_analysis/statistical_tests.py
4. Fit the logistic-regression driver-ranking model      -> src/churn_analysis/churn_driver_model.py
5. Compute the headline KPIs                              -> src/churn_analysis/kpi_calculations.py
6. Generate the chart images used in the README           -> src/churn_analysis/visualizations.py
7. Build the standalone interactive HTML dashboard         -> src/churn_analysis/dashboard_export.py, src/churn_analysis/build_dashboard.py

Everything is deterministic (the one stochastic step, the
logistic-regression train/test split, is seeded) so re-running this
script reproduces the same figures.
"""
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from churn_analysis import (  # noqa: E402
    build_dashboard,
    churn_driver_model,
    dashboard_export,
    data_cleaning,
    kpi_calculations,
    sql_analysis,
    statistical_tests,
    visualizations,
)


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    start = time.time()

    section("[1/7] Cleaning raw data")
    df = data_cleaning.run()
    print(f"  {df.shape[0]:,} customers, {df.shape[1]} columns after cleaning")

    section("[2/7] Loading into SQLite + running business SQL queries")
    sql_results = sql_analysis.run()
    print(f"  {len(sql_results)} queries executed -> outputs/analysis/tables/*.csv")

    section("[3/7] Hypothesis tests (chi-square + Welch t-test)")
    chi_df, t_df = statistical_tests.run()
    print(f"  {len(chi_df)} chi-square tests, {len(t_df)} t-tests -> outputs/analysis/tables/")

    section("[4/7] Logistic regression driver model")
    drivers_df, model_metrics = churn_driver_model.run()
    print(f"  ROC-AUC: {model_metrics['roc_auc']}   Accuracy: {model_metrics['accuracy']}")

    section("[5/7] Headline KPIs")
    kpis = kpi_calculations.run()
    for k, v in kpis.items():
        print(f"  {k}: {v}")

    section("[6/7] Generating charts")
    visualizations.run()

    section("[7/7] Building the standalone HTML dashboard")
    dashboard_export.run()
    build_dashboard.run()

    section(f"Done in {time.time() - start:.1f}s")
    print("  outputs/analysis/figures/   chart PNGs used in the README")
    print("  outputs/analysis/tables/    every SQL / statistical / model result as CSV")
    print("  dashboards/web/index.html   open this directly in a browser")
    print("  reports/retention_playbook.md        the business write-up")


if __name__ == "__main__":
    main()

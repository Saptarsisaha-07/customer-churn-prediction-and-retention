"""
build_reports.py
================
Generate the stakeholder reports and README.md from outputs/ml/metrics.json (written by run_ml.py):

    reports/business_summary.md / .pdf   one-page business summary (drivers, threshold, savings)
    reports/model_card.md                what the model is, how well it works, where it should not be used
    README.md                            top-level repository overview with metrics-driven tables

    python scripts/run_analysis.py && python scripts/run_ml.py && python scripts/build_reports.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn_ml import report  # noqa: E402

if __name__ == "__main__":
    for path in report.build_all():
        print("wrote", path.relative_to(report.config.BASE_DIR))

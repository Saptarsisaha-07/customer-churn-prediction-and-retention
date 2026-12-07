"""
score_customers.py
==================
Score customers with the saved churn model and list the highest-risk ones with the
reasons (top-3 drivers).

    python score_customers.py                                   # demo on the cleaned dataset
    python score_customers.py --input my_customers.csv --output scored.csv
    python score_customers.py --input raw_telco.csv --raw       # raw IBM/Kaggle format -> clean first

Needs models/churn_model.joblib (created by `python run_ml.py`).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn_analysis import data_cleaning  # noqa: E402
from churn_ml import config  # noqa: E402
from churn_ml.predict import load_model, score_customers  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=config.CLEAN_CSV, help="CSV of customers (default: the cleaned dataset)")
    ap.add_argument("--output", type=Path, default=config.ML_TABLES / "scored_customers_demo.csv")
    ap.add_argument("--raw", action="store_true", help="input is in the raw Telco format; apply data_cleaning first")
    ap.add_argument("--top", type=int, default=10, help="how many highest-risk customers to print")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if args.raw:
        df = data_cleaning.clean(df)
    model, meta = load_model()
    scored = score_customers(df, model, meta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)

    print(f"Scored {len(scored):,} customers with {meta['model_label']} "
          f"(decision threshold {meta['decision_threshold']:.2f}) -> {args.output}")
    print("  note: customers that were in the training data are scored IN-SAMPLE (slightly optimistic); honest out-of-fold "
          "scores for everyone are in outputs/ml/tables/customer_risk_scores.csv")
    print(f"  recommended for a retention offer: {int(scored.get('contact_recommended', scored['above_decision_threshold']).sum()):,}")
    cols = [c for c in ["customerID", "churn_probability", "risk_tier", "risk_driver_1", "risk_driver_2", "risk_driver_3"] if c in scored]
    print(f"\nTop {args.top} highest-risk customers:")
    print(scored.sort_values("churn_probability", ascending=False).head(args.top)[cols].to_string(index=False))


if __name__ == "__main__":
    main()

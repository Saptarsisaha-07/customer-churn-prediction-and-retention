"""
run_ml.py
=========
Master script for the PREDICTIVE phase (Customer Churn Prediction with Explainability
and Business Cost).  Run the analysis phase first (or let this script do the cleaning):

    python run_analysis.py      # SQL, statistics, dashboard   (~2 s)
    python run_ml.py            # models, threshold, SHAP, scoring (~10-15 min on 1 CPU, cached after)
    python run_ml.py --quick    # fast smoke run (tiny tuning budget) -- numbers are NOT final

Override the business assumptions to see how the decision changes, e.g.

    python run_ml.py --offer-cost 40 --save-rate 0.15
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn_ml import business, pipeline  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny tuning budget; for testing the plumbing")
    ap.add_argument("--force-tuning", action="store_true", help="ignore the cached Optuna searches")
    ap.add_argument("--final-model", choices=["logreg_log_tenure", "random_forest", "xgboost", "lightgbm"], default=None,
                    help="override the pre-declared selection rule (default: let the rule choose)")
    d = business.DEFAULT_ASSUMPTIONS
    ap.add_argument("--offer-cost", type=float, default=d.offer_cost, help="USD per customer contacted (default %(default)s)")
    ap.add_argument("--save-rate", type=float, default=d.save_rate, help="P(offer retains a would-be churner) (default %(default)s)")
    ap.add_argument("--margin", type=float, default=d.gross_margin, help="gross margin on revenue (default %(default)s)")
    ap.add_argument("--horizon", type=int, default=d.horizon_months, help="months of margin a saved customer yields (default %(default)s)")
    args = ap.parse_args()
    a = business.BusinessAssumptions(args.offer_cost, args.save_rate, args.margin, args.horizon)
    pipeline.run(quick=args.quick, force_tuning=args.force_tuning, final_model=args.final_model, assumptions=a)


if __name__ == "__main__":
    main()

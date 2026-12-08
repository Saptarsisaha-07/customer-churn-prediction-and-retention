"""
check_monitoring.py
===================
Compute Population Stability Index (PSI), calibration by decile, and cumulative gains/lift
against the training split (or a user-supplied baseline/current batch).

    python scripts/check_monitoring.py
    python scripts/check_monitoring.py --baseline data/processed/churn_cleaned.csv --current batch.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn_ml import monitoring  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=Path, default=None, help="Optional reference CSV (defaults to training split)")
    ap.add_argument("--current", type=Path, default=None, help="Optional current batch CSV (defaults to held-out split)")
    args = ap.parse_args()

    ref_df = pd.read_csv(args.baseline) if args.baseline else None
    cur_df = pd.read_csv(args.current) if args.current else None
    summary = monitoring.run_monitoring(ref_df, cur_df)
    print(f"Monitoring complete ({summary['n_reference']:,} ref vs {summary['n_current']:,} current)")
    print(f"  Max PSI: {summary['max_psi']:.4f} ({summary['max_psi_feature']}) | drift_alert={summary['drift_alert']}")
    print(f"  Decile ECE: {summary['ece']:.4f} | Brier: {summary['brier']:.4f} | calibration_alert={summary['calibration_alert']}")
    print(f"  Top-decile lift: {summary['top_decile_lift']:.2f}x | Top-30% capture: {summary['top_3_deciles_capture_pct']:.1f}%")


if __name__ == "__main__":
    main()

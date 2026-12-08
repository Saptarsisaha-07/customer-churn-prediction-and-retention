"""
run_survival_uplift.py
======================
Run Kaplan-Meier survival curves, Cox proportional hazards, survival-adjusted
customer value horizons, and the synthetic randomised pilot / T-learner uplift
simulation.

    python scripts/run_survival_uplift.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn_ml import survival  # noqa: E402


def main() -> None:
    s = survival.run_survival_and_uplift()
    print(f"Survival complete | Cox test C-index = {s['cox_c_index_test']:.4f} | "
          f"Contract log-rank p {survival.format_p_value(s['logrank_contract']['p_value'])}")
    for row in s["survival_by_contract"]:
        print(f"  {row['segment']:16s}: 12m surv {row['survival_12m_pct']:5.1f}% | RMST(12m) {row['rmst_12m_months']:4.2f} mo")
    up = s["synthetic_pilot_uplift"]
    print(f"Synthetic Pilot (simulated): overall uplift {up['overall_obs_uplift_pp']:.2f} pp | "
          f"top-30% uplift {up['top_3_deciles_obs_uplift_pp']:.2f} pp")


if __name__ == "__main__":
    main()

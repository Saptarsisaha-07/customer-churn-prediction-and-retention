"""
statistical_tests.py
---------------------
Turns "which factors drive churn?" from an eyeballed bar chart into a
tested claim:

  * Chi-square test of independence for every categorical driver
    against Churn, with Cramer's V as the effect-size measure (since
    a p-value alone doesn't say how *strong* a relationship is).
  * Welch's t-test (unequal variance, the safer default) comparing
    churned vs. retained customers on the numeric drivers.
  * Holm-Bonferroni adjusted p-values within each family of tests, because
    running 17 chi-square tests at alpha = 0.05 without a correction would
    be expected to throw up ~1 false positive by chance alone.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"
RESULTS_DIR = BASE_DIR / "outputs" / "analysis" / "tables"

CATEGORICAL_DRIVERS = [
    "Contract", "PaymentMethod", "InternetService", "TechSupport",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "PaperlessBilling",
    "SeniorCitizenLabel", "Partner", "Dependents", "TenureBucket",
    "StreamingTV", "StreamingMovies", "MultipleLines", "PhoneService", "gender",
]
NUMERIC_DRIVERS = ["MonthlyCharges", "tenure", "TotalCharges"]


def holm_adjust(p_values) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (controls family-wise error)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def cramers_v(chi2: float, n: int, n_rows: int, n_cols: int) -> float:
    """Bias-uncorrected Cramer's V. 0 = no association, 1 = perfect."""
    return (chi2 / (n * (min(n_rows - 1, n_cols - 1)))) ** 0.5


def run_chi_square_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in CATEGORICAL_DRIVERS:
        contingency = pd.crosstab(df[col], df["Churn"])
        chi2, p_value, _, _ = stats.chi2_contingency(contingency)
        v = cramers_v(chi2, contingency.values.sum(), *contingency.shape)
        rows.append({
            "feature": col,
            "test": "chi-square",
            "chi2": round(chi2, 2),
            "p_value": p_value,
            "significant_at_0.05": bool(p_value < 0.05),
            "cramers_v": round(v, 3),
        })
    out = pd.DataFrame(rows)
    out["p_value_holm"] = holm_adjust(out["p_value"])
    out["significant_after_holm"] = out["p_value_holm"] < 0.05
    return out.sort_values("cramers_v", ascending=False).reset_index(drop=True)


def run_ttests(df: pd.DataFrame) -> pd.DataFrame:
    churned = df.loc[df["Churn"] == "Yes"]
    retained = df.loc[df["Churn"] == "No"]
    rows = []
    for col in NUMERIC_DRIVERS:
        t_stat, p_value = stats.ttest_ind(churned[col], retained[col], equal_var=False)
        rows.append({
            "feature": col,
            "test": "Welch t-test",
            "mean_churned": round(churned[col].mean(), 2),
            "mean_retained": round(retained[col].mean(), 2),
            "t_stat": round(t_stat, 2),
            "p_value": p_value,
            "significant_at_0.05": bool(p_value < 0.05),
        })
    out = pd.DataFrame(rows)
    out["p_value_holm"] = holm_adjust(out["p_value"])
    out["significant_after_holm"] = out["p_value_holm"] < 0.05
    return out


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(PROCESSED_CSV)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    chi_df = run_chi_square_tests(df)
    t_df = run_ttests(df)
    chi_df.to_csv(RESULTS_DIR / "chi_square_results.csv", index=False)
    t_df.to_csv(RESULTS_DIR / "ttest_results.csv", index=False)
    return chi_df, t_df


if __name__ == "__main__":
    chi_results, t_results = run()
    print("Chi-square tests (categorical drivers vs. Churn), ranked by Cramer's V:")
    print(chi_results.to_string(index=False))
    print("\nWelch t-tests (numeric drivers, churned vs. retained):")
    print(t_results.to_string(index=False))

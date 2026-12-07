"""
visualizations.py
-------------------
Generates every chart image referenced in the README and the
retention playbook. Uses the non-interactive Agg backend so this runs
cleanly in a headless environment / CI, not just inside a notebook.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"
TABLES_DIR = BASE_DIR / "outputs" / "analysis" / "tables"
FIG_DIR = BASE_DIR / "outputs" / "analysis" / "figures"

sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#CBD2D9"})
CHURN_COLOR = "#D64545"
RETAINED_COLOR = "#1F8A70"
NEUTRAL_COLOR = "#2B4C7E"
PALETTE = {"Yes": CHURN_COLOR, "No": RETAINED_COLOR}
TENURE_ORDER = ["0-12 months", "13-24 months", "25-48 months", "49+ months"]


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_churn_overview(df: pd.DataFrame) -> None:
    counts = df["Churn"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        counts,
        labels=[f"{label} ({count:,})" for label, count in counts.items()],
        autopct="%1.1f%%",
        colors=[PALETTE[label] for label in counts.index],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax.set_title("Customer Churn Overview (n = %d)" % len(df))
    _save(fig, "01_churn_overview.png")


def plot_churn_by_contract(df: pd.DataFrame) -> None:
    rate = (df.groupby("Contract")["ChurnFlag"].mean() * 100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=rate.values, y=rate.index, ax=ax, color=NEUTRAL_COLOR)
    ax.set_xlabel("Churn rate (%)")
    ax.set_ylabel("")
    ax.set_title("Churn Rate by Contract Type")
    for i, v in enumerate(rate.values):
        ax.text(v + 0.7, i, f"{v:.1f}%", va="center", fontsize=10)
    ax.set_xlim(0, max(rate.values) * 1.2)
    _save(fig, "02_churn_by_contract.png")


def plot_churn_by_tenure_bucket(df: pd.DataFrame) -> None:
    rate = (
        df.groupby("TenureBucket", observed=True)["ChurnFlag"].mean().reindex(TENURE_ORDER) * 100
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=rate.index, y=rate.values, ax=ax, color=NEUTRAL_COLOR)
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel("")
    ax.set_title("Churn Rate by Tenure Bucket")
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.7, f"{v:.1f}%", ha="center", fontsize=10)
    ax.set_ylim(0, max(rate.values) * 1.2)
    _save(fig, "03_churn_by_tenure_bucket.png")


def plot_churn_by_payment_method(df: pd.DataFrame) -> None:
    rate = (df.groupby("PaymentMethod")["ChurnFlag"].mean() * 100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=rate.values, y=rate.index, ax=ax, color=NEUTRAL_COLOR)
    ax.set_xlabel("Churn rate (%)")
    ax.set_ylabel("")
    ax.set_title("Churn Rate by Payment Method")
    for i, v in enumerate(rate.values):
        ax.text(v + 0.7, i, f"{v:.1f}%", va="center", fontsize=10)
    ax.set_xlim(0, max(rate.values) * 1.2)
    _save(fig, "04_churn_by_payment_method.png")


def plot_monthly_charges_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Monthly Charges: Churned vs. Retained")
    ax.set_xlabel("")
    _save(fig, "05_monthly_charges_box.png")


def plot_tenure_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.boxplot(data=df, x="Churn", y="tenure", hue="Churn", palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Tenure (months): Churned vs. Retained")
    ax.set_xlabel("")
    ax.set_ylabel("Tenure (months)")
    _save(fig, "06_tenure_box.png")


def plot_top_drivers(drivers_df: pd.DataFrame, top_n: int = 12) -> None:
    top = drivers_df.reindex(
        drivers_df["coefficient"].abs().sort_values(ascending=False).index
    ).head(top_n)
    top = top.sort_values("coefficient")
    colors = [CHURN_COLOR if c > 0 else RETAINED_COLOR for c in top["coefficient"]]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(top["feature"], top["coefficient"], color=colors)
    ax.axvline(0, color="#4A5568", linewidth=0.8)
    ax.set_xlabel("Standardized logistic regression coefficient\n(red = pushes toward churn, green = protective)")
    ax.set_title("Top Churn Drivers (multivariate logistic regression)")
    # Methodological footnote: stated on the chart because the omission is deliberate.
    fig.text(0.01, 0.005, "MonthlyCharges and TotalCharges are excluded: both are (near-)linear combinations of "
             "other features, which makes coefficients unstable.", fontsize=7.5, color="#5B6472", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "07_top_churn_drivers.png")


def plot_revenue_lost(df: pd.DataFrame) -> None:
    revenue = (df[df["Churn"] == "Yes"].groupby("Contract")["MonthlyCharges"].sum() * 12).sort_values(
        ascending=False
    )
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(x=revenue.index, y=revenue.values, ax=ax, color=CHURN_COLOR)
    ax.set_ylabel("Annualised revenue lost ($)")
    ax.set_xlabel("")
    ax.set_title("Annual Revenue Lost to Churn by Contract Type")
    ax.yaxis.set_major_formatter(lambda v, pos: f"${v/1000:,.0f}K" if v > 0 else "$0")
    for i, v in enumerate(revenue.values):
        ax.text(i, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(revenue.values) * 1.15)
    _save(fig, "08_revenue_lost_by_contract.png")


def run() -> None:
    df = pd.read_csv(PROCESSED_CSV)
    plot_churn_overview(df)
    plot_churn_by_contract(df)
    plot_churn_by_tenure_bucket(df)
    plot_churn_by_payment_method(df)
    plot_monthly_charges_distribution(df)
    plot_tenure_distribution(df)
    plot_revenue_lost(df)
    try:
        drivers_df = pd.read_csv(TABLES_DIR / "logistic_regression_drivers.csv")
        plot_top_drivers(drivers_df)
    except FileNotFoundError:
        print("  [skip] logistic_regression_drivers.csv not found -- run churn_driver_model.py first")
    print(f"Figures saved to {FIG_DIR}")


if __name__ == "__main__":
    run()

"""
churn_driver_model.py
----------------------
Logistic-regression driver model for the *analysis* phase of the project.

Its job is to rank churn drivers in a multivariate setting (does a driver
still matter once every other feature is in the room?) and to sanity-check
the univariate chi-square / t-test findings from statistical_tests.py.
It is NOT the predictive model -- that lives in ``src/churn_ml``.

Multicollinearity guard
~~~~~~~~~~~~~~~~~~~~~~~
``MonthlyCharges`` is deliberately excluded from the design matrix.  In this
dataset the monthly bill is almost a price list: it can be reconstructed
from the service columns with R^2 ~ 0.999, which gives it a variance
inflation factor (VIF) in the hundreds.  A feature like that does not add
information, it just makes every coefficient around it unstable (it also
inflates the fibre-optic and no-internet coefficients).  ``TotalCharges`` is
excluded for the same reason (it is ~ tenure x MonthlyCharges).

Rather than just asserting that, this module *measures* it on every run:
``price_collinearity_check`` (R^2, VIF, AUC with/without the column, shift in
the fibre coefficient) and ``compute_vif`` (VIF of every retained column)
are written to outputs/tables/ and a warning fires if any retained feature
exceeds ``MAX_ACCEPTABLE_VIF``.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"
RESULTS_DIR = BASE_DIR / "outputs" / "analysis" / "tables"

# MonthlyCharges and TotalCharges are excluded on purpose -- see module docstring.
FEATURES_NUMERIC = ["tenure"]
FEATURES_CATEGORICAL = [
    "Contract", "PaymentMethod", "InternetService", "TechSupport",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "StreamingTV",
    "StreamingMovies", "PaperlessBilling", "Partner", "Dependents",
    "SeniorCitizenLabel", "gender", "MultipleLines", "PhoneService",
]
# The columns that together determine the list price a customer pays.
SERVICE_COLUMNS = [
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "PhoneService", "MultipleLines",
]
RANDOM_STATE = 42
MAX_ACCEPTABLE_VIF = 10.0  # common rule of thumb: > 10 = severe collinearity


def build_feature_matrix(
    df: pd.DataFrame, include_monthly_charges: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    numeric = FEATURES_NUMERIC + (["MonthlyCharges"] if include_monthly_charges else [])
    x_numeric = df[numeric].copy()
    x_categorical = pd.get_dummies(df[FEATURES_CATEGORICAL], drop_first=True).astype(int)
    x = pd.concat([x_numeric, x_categorical], axis=1)
    return x, df["ChurnFlag"]


def compute_vif(x: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factor of every column: 1 / (1 - R^2 of that column
    regressed on all the others).  Scale-invariant, so no standardising needed."""
    values = x.astype(float).to_numpy()
    rows = []
    for j, col in enumerate(x.columns):
        others = np.delete(values, j, axis=1)
        r2 = LinearRegression().fit(others, values[:, j]).score(others, values[:, j])
        rows.append({"feature": col, "r_squared_on_others": r2, "vif": 1.0 / max(1.0 - r2, 1e-12)})
    out = pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
    out["r_squared_on_others"] = out["r_squared_on_others"].round(4)
    out["vif"] = out["vif"].round(2)
    return out


def _fit_split(x: pd.DataFrame, y: pd.Series):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler().fit(x_train)
    # class_weight="balanced" only shifts the intercept for ranking drivers; the
    # slopes (what we interpret) are essentially unchanged.  The predictive model
    # in src/churn_ml deliberately does NOT use class weights (see its README).
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(scaler.transform(x_train), y_train)
    proba = model.predict_proba(scaler.transform(x_test))[:, 1]
    pred = model.predict(scaler.transform(x_test))
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
        "n_train": len(x_train),
        "n_test": len(x_test),
    }
    coefficients = pd.Series(model.coef_[0], index=x.columns, name="coefficient")
    return model, metrics, coefficients


def train_and_rank_drivers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    x, y = build_feature_matrix(df)
    _, metrics, coefficients = _fit_split(x, y)
    drivers = (
        coefficients.to_frame()
        .assign(odds_ratio=lambda d: np.exp(d["coefficient"]))
        .reindex(coefficients.abs().sort_values(ascending=False).index)
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    drivers["coefficient"] = drivers["coefficient"].round(3)
    drivers["odds_ratio"] = drivers["odds_ratio"].round(3)
    return drivers, metrics


def price_collinearity_check(df: pd.DataFrame) -> pd.DataFrame:
    """Evidence for excluding MonthlyCharges: how much of it is explained by the
    service columns, and what happens to the model when it is included."""
    service_dummies = pd.get_dummies(df[SERVICE_COLUMNS], drop_first=True).astype(int)
    r2_services = LinearRegression().fit(service_dummies, df["MonthlyCharges"]).score(
        service_dummies, df["MonthlyCharges"]
    )

    x_with, y = build_feature_matrix(df, include_monthly_charges=True)
    x_without, _ = build_feature_matrix(df, include_monthly_charges=False)
    vif_with = compute_vif(x_with).set_index("feature")["vif"]
    _, metrics_with, coef_with = _fit_split(x_with, y)
    _, metrics_without, coef_without = _fit_split(x_without, y)

    fibre = "InternetService_Fiber optic"
    rows = [
        ("R^2 of MonthlyCharges explained by the service columns", r2_services),
        ("VIF of MonthlyCharges when included", vif_with["MonthlyCharges"]),
        ("VIF of fibre-optic dummy when MonthlyCharges is included", vif_with[fibre]),
        ("Max VIF of any retained feature (MonthlyCharges excluded)",
         compute_vif(x_without)["vif"].max()),
        ("Test ROC-AUC with MonthlyCharges", metrics_with["roc_auc"]),
        ("Test ROC-AUC without MonthlyCharges", metrics_without["roc_auc"]),
        ("Fibre-optic coefficient with MonthlyCharges", coef_with[fibre]),
        ("Fibre-optic coefficient without MonthlyCharges", coef_without[fibre]),
        ("MonthlyCharges coefficient when included", coef_with["MonthlyCharges"]),
    ]
    return pd.DataFrame(rows, columns=["check", "value"]).round({"value": 4})


def run() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(PROCESSED_CSV)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    drivers, metrics = train_and_rank_drivers(df)
    x, _ = build_feature_matrix(df)
    vif = compute_vif(x)
    if vif["vif"].max() > MAX_ACCEPTABLE_VIF:
        warnings.warn(
            f"Retained feature '{vif.iloc[0]['feature']}' has VIF {vif.iloc[0]['vif']:.1f} "
            f"(> {MAX_ACCEPTABLE_VIF}); coefficient ranking may be unreliable.",
            stacklevel=2,
        )
    drivers.to_csv(RESULTS_DIR / "logistic_regression_drivers.csv", index=False)
    pd.DataFrame([metrics]).to_csv(RESULTS_DIR / "logistic_regression_metrics.csv", index=False)
    vif.to_csv(RESULTS_DIR / "logistic_regression_vif.csv", index=False)
    price_collinearity_check(df).to_csv(
        RESULTS_DIR / "logistic_regression_collinearity_check.csv", index=False
    )
    return drivers, metrics


if __name__ == "__main__":
    drivers_df, model_metrics = run()
    print("Model performance (held-out 25% test split):")
    for k, v in model_metrics.items():
        print(f"  {k}: {v}")
    print("\nTop 15 churn drivers by |standardized coefficient|")
    print("(positive coefficient = pushes toward churn, odds_ratio > 1 = raises churn odds):")
    print(drivers_df.head(15).to_string(index=False))
    print("\nWhy MonthlyCharges is excluded (measured on this data):")
    print(price_collinearity_check(pd.read_csv(PROCESSED_CSV)).to_string(index=False))

"""Paths, seeds and feature roles shared by every churn_ml module."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

# --- paths -----------------------------------------------------------------
RAW_CSV = BASE_DIR / "data" / "raw" / "telco_customer_churn.csv"
CLEAN_CSV = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"
WAREHOUSE_DB = BASE_DIR / "data" / "processed" / "churn_warehouse.db"
SQL_FEATURES_DIR = BASE_DIR / "sql" / "features"
MODELS_DIR = BASE_DIR / "models"
ML_DIR = BASE_DIR / "outputs" / "ml"
ML_TABLES = ML_DIR / "tables"
ML_FIGURES = ML_DIR / "figures"
ML_CACHE = ML_DIR / "cache"           # Optuna trials etc. so re-runs are fast

# --- seeds / protocol --------------------------------------------------------
RANDOM_STATE = 42          # train/test split + model seeds
TEST_SIZE = 0.20           # held-out test set: used only for reporting, never to choose anything
CV_FOLDS = 5
TUNING_CV_SEED = 101       # CV folds used while tuning ...
EVAL_CV_SEED = 202         # ... are different from the folds used to report scores,
                           #     so reported CV numbers are not inflated by the search

TARGET = "ChurnFlag"
ID_COL = "customerID"

# --- feature roles (after cleaning) -----------------------------------------
CATEGORICAL_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
RAW_MODEL_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS

# Columns removed from the final model, with the evidence-based reason.
# (The reasons are verified by src/churn_ml/diagnostics.py on every run.)
DEFAULT_DROP = {
    "gender": "no association with churn (chi-square test, see diagnostics.csv) and a protected attribute",
    "SeniorCitizen": "protected attribute (age) that adds no measurable signal once the other features are in (feature_ablation.csv, set H vs D)",
    "TotalCharges": "redundant with tenure x MonthlyCharges (r ~ 1) and carries no label information: collinear, not leaky",
    "MonthlyCharges": "a price list: almost fully determined by the service columns (R^2 ~ 1, VIF in the hundreds); adds no information",
}

# Human-readable names + grouping used when reporting drivers to the business.
FEATURE_LABELS = {
    "Contract": "Contract type",
    "tenure": "Tenure",
    "InternetService": "Internet service type",
    "PaymentMethod": "Payment method",
    "PaperlessBilling": "Paperless billing",
    "OnlineSecurity": "Online security add-on",
    "TechSupport": "Tech support add-on",
    "OnlineBackup": "Online backup add-on",
    "DeviceProtection": "Device protection add-on",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "MultipleLines": "Multiple phone lines",
    "PhoneService": "Phone service",
    "Partner": "Has partner",
    "Dependents": "Has dependents",
    "SeniorCitizen": "Senior citizen",
}

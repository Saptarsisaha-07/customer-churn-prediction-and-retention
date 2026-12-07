"""Build the modelling table with SQL JOINs.

``build_warehouse`` splits the cleaned flat file into four normalised tables
(sql/features/00_schema.sql); ``load_model_table`` rebuilds one row per
customer with the JOIN in sql/features/01_model_table.sql.
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import config

CUSTOMER_COLS = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents"]
SUBSCRIPTION_COLS = [
    "customerID", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling",
]
BILLING_COLS = ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "PaymentMethod"]
LABEL_COLS = ["customerID", "Churn", "ChurnFlag"]


def build_warehouse(df_clean: pd.DataFrame, db_path: Path = config.WAREHOUSE_DB) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema = (config.SQL_FEATURES_DIR / "00_schema.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(schema)
        for table, cols in [
            ("customers", CUSTOMER_COLS), ("subscriptions", SUBSCRIPTION_COLS),
            ("billing", BILLING_COLS), ("churn_labels", LABEL_COLS),
        ]:
            df_clean[cols].to_sql(table, conn, if_exists="append", index=False)
        conn.commit()
    return db_path


def load_model_table(db_path: Path = config.WAREHOUSE_DB) -> pd.DataFrame:
    query = (config.SQL_FEATURES_DIR / "01_model_table.sql").read_text(encoding="utf-8")
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(query, conn)


def get_model_table(df_clean: pd.DataFrame, db_path: Path = config.WAREHOUSE_DB) -> pd.DataFrame:
    """Warehouse -> JOIN -> modelling table (the entry point the pipeline uses)."""
    build_warehouse(df_clean, db_path)
    return load_model_table(db_path)

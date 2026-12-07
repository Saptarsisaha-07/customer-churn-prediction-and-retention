"""
data_cleaning.py
-----------------
Loads the raw IBM Telco Customer Churn export and returns an
analysis-ready DataFrame.

Known data issues handled here (confirmed by inspecting the raw file
before writing this module -- see the project README for the exact
counts):

1. `TotalCharges` is shipped as text. 11 brand-new customers (tenure
   == 0) have a blank string instead of a number, which breaks a
   naive `astype(float)`.
2. Six service columns encode "customer has no internet service" (or
   "no phone service") as its own category, which is redundant with
   `InternetService` / `PhoneService` and just adds noise to any
   downstream grouping or model.
3. `tenure` is a raw month count; every business question in this
   project ("which segments churn most?") is easier to answer with a
   bucketed version of it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = BASE_DIR / "data" / "raw" / "telco_customer_churn.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"

SERVICE_COLUMNS_WITH_NO_INTERNET_FLAG = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

TENURE_BUCKET_BINS = [-1, 12, 24, 48, np.inf]
TENURE_BUCKET_LABELS = ["0-12 months", "13-24 months", "25-48 months", "49+ months"]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    notes = []

    # --- Fix TotalCharges dtype -------------------------------------------------
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # A blank TotalCharges on a tenure == 0 customer legitimately means "$0
    # billed so far" (they signed up but the first invoice hasn't landed yet).
    new_customer_mask = df["TotalCharges"].isna() & (df["tenure"] == 0)
    notes.append(f"TotalCharges: {new_customer_mask.sum()} blank values at tenure=0 set to 0.0")
    df.loc[new_customer_mask, "TotalCharges"] = 0.0
    # Any other unexpected blank: fall back to MonthlyCharges * tenure.
    still_na = df["TotalCharges"].isna()
    if still_na.any():
        notes.append(f"TotalCharges: {still_na.sum()} other blanks estimated as MonthlyCharges * tenure")
        df.loc[still_na, "TotalCharges"] = df.loc[still_na, "MonthlyCharges"] * df.loc[still_na, "tenure"]

    # --- Target variable ---------------------------------------------------------
    df["Churn"] = df["Churn"].astype(str).str.strip()
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

    # --- Collapse redundant "No internet/phone service" categories ---------------
    for col in SERVICE_COLUMNS_WITH_NO_INTERNET_FLAG:
        df[col] = df[col].replace({"No internet service": "No"})
    df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})

    # --- Readable label for the 0/1 SeniorCitizen flag ---------------------------
    df["SeniorCitizenLabel"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # --- Tenure buckets, used across the SQL / KPI / dashboard layers ------------
    df["TenureBucket"] = pd.cut(
        df["tenure"], bins=TENURE_BUCKET_BINS, labels=TENURE_BUCKET_LABELS
    )

    # --- De-dupe + sanity checks ---------------------------------------------------
    before = len(df)
    df = df.drop_duplicates(subset="customerID")
    notes.append(f"Duplicates dropped: {before - len(df)}")

    before = len(df)
    df = df[(df["MonthlyCharges"] >= 0) & (df["TotalCharges"] >= 0)]
    notes.append(f"Rows dropped for negative charges: {before - len(df)}")

    df.attrs["cleaning_notes"] = notes
    return df.reset_index(drop=True)


def save_processed(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run() -> pd.DataFrame:
    cleaned = clean(load_raw())
    save_processed(cleaned)
    return cleaned


if __name__ == "__main__":
    cleaned_df = run()
    print(f"Cleaned dataset: {cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} columns")
    for note in cleaned_df.attrs.get("cleaning_notes", []):
        print(f"  - {note}")

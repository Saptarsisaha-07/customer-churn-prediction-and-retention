"""Cleaning invariants and the SQL JOIN layer."""
import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from churn_ml import config, sql_features


def test_cleaned_data_basic_invariants(clean_df):
    assert clean_df.shape[0] == 7043
    assert clean_df["customerID"].is_unique
    assert clean_df.drop(columns=[]).isna().sum().sum() == 0
    assert set(clean_df["ChurnFlag"].unique()) == {0, 1}
    assert (clean_df["ChurnFlag"] == (clean_df["Churn"] == "Yes")).all()


def test_new_customers_have_zero_total_charges(clean_df):
    new = clean_df[clean_df["tenure"] == 0]
    assert len(new) == 11
    assert (new["TotalCharges"] == 0).all()


def test_collapsed_categories_are_gone(clean_df):
    for col in ["OnlineSecurity", "TechSupport", "StreamingTV", "MultipleLines"]:
        assert set(clean_df[col].unique()) <= {"Yes", "No"}


def test_sql_join_round_trip_is_lossless(clean_df, tmp_path):
    table = sql_features.get_model_table(clean_df, tmp_path / "wh.db")
    ref = clean_df[table.columns].sort_values("customerID").reset_index(drop=True)
    assert len(table) == len(clean_df) == 7043
    assert ref.astype(str).equals(table.astype(str))


def test_warehouse_enforces_integrity(clean_df, tmp_path):
    db = sql_features.build_warehouse(clean_df.head(20), tmp_path / "wh.db")
    with closing(sqlite3.connect(db)) as conn:
        counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ["customers", "subscriptions", "billing", "churn_labels"]}
        assert set(counts.values()) == {20}
        with pytest.raises(sqlite3.IntegrityError):          # CHECK constraint on the label
            conn.execute("INSERT INTO churn_labels VALUES ('x', 'Maybe', 5)")
        with pytest.raises(sqlite3.IntegrityError):          # primary key
            conn.execute("INSERT INTO customers SELECT * FROM customers LIMIT 1")


def test_analysis_cte_and_window_queries_run(clean_df, tmp_path):
    from churn_analysis import sql_analysis
    db = tmp_path / "analysis.db"
    sql_analysis.build_database(config.CLEAN_CSV, db)
    res = sql_analysis.run_all_queries(db_path=db, results_dir=tmp_path / "tables")
    assert "09_cohort_retention_windows" in res
    assert "10_decile_lift_cte" in res
    lift = res["10_decile_lift_cte"]
    assert len(lift) == 10
    assert lift["cum_churn_captured_pct"].iloc[-1] == pytest.approx(100.0, abs=0.01)
    assert lift["decile_lift"].iloc[0] > lift["decile_lift"].iloc[-1]

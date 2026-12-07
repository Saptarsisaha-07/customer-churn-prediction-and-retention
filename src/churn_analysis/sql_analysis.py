"""
sql_analysis.py
----------------
Loads the cleaned churn table into a local SQLite database
(data/processed/churn_analysis.db) and runs every *.sql file in /sql
against it, saving each result to outputs/tables/<query_name>.csv.

Using SQLite keeps the project runnable with zero external
infrastructure (no server, no credentials) while still exercising
real SQL: joins are unnecessary here because the table is already a
clean single fact table, but GROUP BY, CASE WHEN, HAVING and a window
function (RANK() OVER) are all used across the query set -- see /sql.
(The multi-table JOINs live in the ML phase: sql/features/ and
src/churn_ml/sql_features.py.)
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_CSV = BASE_DIR / "data" / "processed" / "churn_cleaned.csv"
DB_PATH = BASE_DIR / "data" / "processed" / "churn_analysis.db"
SQL_DIR = BASE_DIR / "sql" / "analysis"
RESULTS_DIR = BASE_DIR / "outputs" / "analysis" / "tables"

TABLE_NAME = "churn"


def build_database(csv_path: Path = PROCESSED_CSV, db_path: Path = DB_PATH) -> None:
    df = pd.read_csv(csv_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # closing(): sqlite3's own context manager only commits, it never closes --
    # a lingering handle can lock the .db file on Windows.
    with closing(sqlite3.connect(db_path)) as conn:
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
        conn.commit()


def run_all_queries(
    db_path: Path = DB_PATH, sql_dir: Path = SQL_DIR, results_dir: Path = RESULTS_DIR
) -> dict[str, pd.DataFrame]:
    results_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    with closing(sqlite3.connect(db_path)) as conn:
        for sql_file in sorted(sql_dir.glob("*.sql")):
            query = sql_file.read_text(encoding="utf-8")
            result_df = pd.read_sql_query(query, conn)
            result_df.to_csv(results_dir / f"{sql_file.stem}.csv", index=False)
            results[sql_file.stem] = result_df
    return results


def run() -> dict[str, pd.DataFrame]:
    build_database()
    return run_all_queries()


if __name__ == "__main__":
    for name, result_df in run().items():
        print(f"\n=== {name} ===")
        print(result_df.to_string(index=False))

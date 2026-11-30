"""Compile the SQL feature view and run a quick sanity check on it.

Usage:
    python src/build_features.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DB_PATH, SQL_FEATURES_PATH  # noqa: E402

VIEW = "v_engineered_icu_vitals"


def build_feature_view(db_path: Path = DB_PATH, sql_path: Path = SQL_FEATURES_PATH) -> None:
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Database missing at '{db_path}'. Run src/seed_db.py first.")

    conn = sqlite3.connect(db_path)
    conn.executescript(Path(sql_path).read_text())
    conn.commit()

    n_cols = len(pd.read_sql_query(f"SELECT * FROM {VIEW} LIMIT 1", conn).columns)
    sample = pd.read_sql_query(
        f"""SELECT patient_id, hour_idx, HR, SBP, hr_volatility_3h, temp_trend_4h,
                   shock_index, sirs_score, qsofa_vitals, SepsisLabel
            FROM {VIEW} WHERE HR IS NOT NULL LIMIT 5""",
        conn,
    )
    conn.close()

    print(f"View '{VIEW}' compiled with {n_cols} columns. Sample rows:")
    print(sample.to_string(index=False))


if __name__ == "__main__":
    build_feature_view()

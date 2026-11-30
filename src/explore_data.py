"""Exploratory SQL queries over the ICU warehouse.

Usage:
    python src/explore_data.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DB_PATH  # noqa: E402

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

QUERIES = {
    "Q1: Sepsis incidence by hospital (patient level)": """
        WITH patients AS (
            SELECT patient_id, cohort, MAX(SepsisLabel) AS septic, COUNT(*) AS icu_hours
            FROM icu_vitals GROUP BY patient_id, cohort
        )
        SELECT cohort,
               COUNT(*)                                AS patients,
               SUM(septic)                             AS septic_patients,
               ROUND(100.0 * SUM(septic) / COUNT(*), 2) AS pct_septic,
               ROUND(AVG(icu_hours), 1)                AS avg_icu_hours
        FROM patients GROUP BY cohort
        UNION ALL
        SELECT 'All', COUNT(*), SUM(septic), ROUND(100.0 * SUM(septic) / COUNT(*), 2),
               ROUND(AVG(icu_hours), 1)
        FROM patients;
    """,
    "Q2: Vital signs in septic-labelled vs other hours": """
        SELECT SepsisLabel,
               ROUND(AVG(HR), 1)   AS avg_hr,
               ROUND(AVG(Resp), 1) AS avg_resp,
               ROUND(AVG(Temp), 2) AS avg_temp_c,
               ROUND(AVG(SBP), 1)  AS avg_sbp,
               ROUND(AVG(MAP), 1)  AS avg_map
        FROM icu_vitals GROUP BY SepsisLabel;
    """,
    "Q3: How often each signal is missing (% of hours)": """
        SELECT COUNT(*) AS total_hours,
               ROUND(100.0 * SUM(HR IS NULL) / COUNT(*), 1)         AS hr_missing,
               ROUND(100.0 * SUM(Temp IS NULL) / COUNT(*), 1)       AS temp_missing,
               ROUND(100.0 * SUM(WBC IS NULL) / COUNT(*), 1)        AS wbc_missing,
               ROUND(100.0 * SUM(Creatinine IS NULL) / COUNT(*), 1) AS creatinine_missing,
               ROUND(100.0 * SUM(Lactate IS NULL) / COUNT(*), 1)    AS lactate_missing
        FROM icu_vitals;
    """,
    "Q4: When sepsis onset happens (hours into the ICU stay)": """
        WITH first_label AS (
            SELECT patient_id, MIN(hour_idx) + 6 AS onset_hour
            FROM icu_vitals WHERE SepsisLabel = 1 GROUP BY patient_id
        )
        SELECT COUNT(*) AS septic_patients,
               MIN(onset_hour) AS earliest,
               MAX(onset_hour) AS latest,
               ROUND(AVG(onset_hour), 1) AS average,
               SUM(onset_hour <= 12) AS onset_within_12h
        FROM first_label;
    """,
    "Q5: Sepsis rate by age group (patient level)": """
        WITH patients AS (
            SELECT patient_id, MAX(Age) AS age, MAX(SepsisLabel) AS septic
            FROM icu_vitals GROUP BY patient_id
        )
        SELECT CASE WHEN age < 40 THEN '1. under 40'
                    WHEN age < 60 THEN '2. 40-59'
                    WHEN age < 75 THEN '3. 60-74'
                    ELSE '4. 75+' END AS age_group,
               COUNT(*) AS patients,
               ROUND(100.0 * SUM(septic) / COUNT(*), 2) AS pct_septic
        FROM patients GROUP BY age_group ORDER BY age_group;
    """,
}


def main():
    if not DB_PATH.exists():
        sys.exit(f"Database not found at '{DB_PATH}'. Run src/seed_db.py first.")
    conn = sqlite3.connect(DB_PATH)
    for title, sql in QUERIES.items():
        print("=" * 80 + f"\n{title}\n" + "=" * 80)
        print(pd.read_sql_query(sql, conn).to_string(index=False), "\n")
    conn.close()


if __name__ == "__main__":
    main()

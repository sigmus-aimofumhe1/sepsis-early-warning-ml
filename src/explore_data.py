import os
import sqlite3
import pandas as pd

# Set terminal display options so large tables don't get truncated
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

DB_PATH = os.path.join("data", "sepsis_hospital.db")

def run_query(query, description):
    """Utility helper to execute and display SQL queries nicely."""
    print("=" * 80)
    print(f"{description}")
    print("=" * 80)
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(query, conn)
    conn.close()
    print(df.to_string(index=False))
    print("\n")

def main():
    if not os.path.exists(DB_PATH):
        print(f"Error: Database file not found at '{DB_PATH}'. Run 'python src/seed_db.py' first.")
        return

    # Query 1: Baseline Incidence Rate (Patient Level)
    q1 = """
    SELECT 
        SepsisLabel,
        COUNT(DISTINCT patient_id) AS patient_count,
        ROUND(100.0 * COUNT(DISTINCT patient_id) / (SELECT COUNT(DISTINCT patient_id) FROM icu_vitals), 2) AS pct_of_patients
    FROM icu_vitals
    GROUP BY SepsisLabel;
    """
    run_query(q1, "Q1: Baseline Sepsis Incidence Rate across Patient Cohort")

    # Query 2: Physiological Anomalies (Vitals Comparison)
    q2 = """
    SELECT 
        SepsisLabel,
        ROUND(AVG(HR), 2) AS avg_heart_rate,
        ROUND(AVG(Resp), 2) AS avg_resp_rate,
        ROUND(AVG(Temp), 2) AS avg_temp_c,
        ROUND(AVG(SBP), 2) AS avg_systolic_bp
    FROM icu_vitals
    GROUP BY SepsisLabel;
    """
    run_query(q2, "Q2: Baseline Vitals Breakdown (Sepsis vs. Non-Sepsis Hours)")

    # Query 3: Lab Measurement Sparsity (Null Ratio Check)
    # Justifies why forward-fill imputation (Step 7) is necessary!
    q3 = """
    SELECT 
        COUNT(*) AS total_hours,
        ROUND(100.0 * SUM(CASE WHEN Lactate IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS lactate_missing_pct,
        ROUND(100.0 * SUM(CASE WHEN WBC IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS wbc_missing_pct,
        ROUND(100.0 * SUM(CASE WHEN Creatinine IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS creatinine_missing_pct,
        ROUND(100.0 * SUM(CASE WHEN Temp IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS temp_missing_pct
    FROM icu_vitals;
    """
    run_query(q3, "Q3: Critical Parameter Sparsity Audit (% Missing Values)")

    # Query 4: Sepsis Onset Timeline (ICU Length of Stay)
    q4 = """
    SELECT 
        MIN(ICULOS) AS earliest_onset_hour,
        MAX(ICULOS) AS latest_onset_hour,
        ROUND(AVG(ICULOS), 2) AS avg_onset_hour
    FROM icu_vitals
    WHERE SepsisLabel = 1;
    """
    run_query(q4, "Q4: Sepsis Onset Timing (ICU Hours into Stay)")

    # Query 5: Age Risk Stratification
    q5 = """
    SELECT 
        CASE 
            WHEN Age < 40 THEN 'Under 40'
            WHEN Age BETWEEN 40 AND 60 THEN '40-60'
            WHEN Age BETWEEN 61 AND 75 THEN '61-75'
            ELSE 'Over 75'
        END AS age_bucket,
        COUNT(DISTINCT patient_id) AS total_patients,
        SUM(CASE WHEN SepsisLabel = 1 THEN 1 ELSE 0 END) AS sepsis_hours
    FROM icu_vitals
    GROUP BY age_bucket
    ORDER BY total_patients DESC;
    """
    run_query(q5, "Q5: Cohort Distribution & Risk Across Age Groups")

if __name__ == "__main__":
    main()
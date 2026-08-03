import os
import sqlite3
import pandas as pd

DB_PATH = os.path.join("data", "sepsis_hospital.db")
SQL_FILE_PATH = os.path.join("sql", "engineer_features.sql")

def build_feature_view():
    if not os.path.exists(DB_PATH):
        print(f"Error: Database file missing at '{DB_PATH}'. Please run 'python src/seed_db.py' first.")
        return

    if not os.path.exists(SQL_FILE_PATH):
        print(f"Error: SQL file missing at '{SQL_FILE_PATH}'.")
        return

    print("Reading SQL window feature definitions...")
    with open(SQL_FILE_PATH, "r") as f:
        sql_script = f.read()

    print("Connecting to database and compiling relational view...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Execute the SQL file statements
    cursor.executescript(sql_script)
    conn.commit()
    print("SQL View 'v_engineered_icu_vitals' created successfully!")

    # Quick validation check on the engineered view
    print("\nVerifying engineered feature output (first 5 records)...")
    sample_df = pd.read_sql_query("""
        SELECT patient_id, hour_idx, HR, SBP, hr_volatility_3h, temp_trend_4h, shock_index, SepsisLabel 
        FROM v_engineered_icu_vitals 
        LIMIT 5;
    """, conn)
    
    print("=" * 85)
    print(sample_df.to_string(index=False))
    print("=" * 85)

    conn.close()

if __name__ == "__main__":
    build_feature_view()
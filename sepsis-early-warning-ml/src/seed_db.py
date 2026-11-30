"""Load the raw PhysioNet .psv patient files into a SQLite warehouse.

Each .psv file holds one ICU stay, one row per hour. This script stacks them
into a single `icu_vitals` table, adds a patient id, an hour index and the
source hospital (cohort A = Beth Israel Deaconess, cohort B = Emory), and
builds the indexes the window-function feature view relies on.

Usage:
    python src/seed_db.py
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DB_PATH, LABEL, RAW_COLUMNS, RAW_DATA_DIR  # noqa: E402

CHUNK_SIZE = 500  # patient files per database write


def cohort_from_patient_id(patient_id: str) -> str:
    """PhysioNet training set A ids start with p0, set B ids with p1."""
    return "A" if patient_id.startswith("p0") else "B"


def create_schema(conn: sqlite3.Connection) -> None:
    columns_sql = ",\n        ".join(
        f"{col} {'INTEGER' if col in ('Gender', 'ICULOS', LABEL) else 'REAL'}"
        for col in RAW_COLUMNS
    )
    conn.executescript(f"""
    DROP VIEW IF EXISTS v_engineered_icu_vitals;
    DROP TABLE IF EXISTS icu_vitals;
    CREATE TABLE icu_vitals (
        patient_id TEXT NOT NULL,
        cohort TEXT NOT NULL,
        hour_idx INTEGER NOT NULL,
        {columns_sql},
        PRIMARY KEY (patient_id, hour_idx)
    );
    """)
    conn.commit()


def read_patient_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    patient_id = path.stem
    df = df[RAW_COLUMNS]
    df.insert(0, "patient_id", patient_id)
    df.insert(1, "cohort", cohort_from_patient_id(patient_id))
    df.insert(2, "hour_idx", range(len(df)))
    return df


def seed(raw_dir: Path = RAW_DATA_DIR, db_path: Path = DB_PATH) -> int:
    files = sorted(Path(raw_dir).glob("*.psv"))
    if not files:
        raise FileNotFoundError(
            f"No .psv files found in '{raw_dir}'. "
            "Run scripts/download_data.sh or copy the PhysioNet files there."
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    create_schema(conn)

    print(f"Found {len(files):,} patient files. Loading into {db_path.name}...")
    buffer = []
    for i, path in enumerate(files, start=1):
        buffer.append(read_patient_file(path))
        if i % CHUNK_SIZE == 0 or i == len(files):
            pd.concat(buffer, ignore_index=True).to_sql(
                "icu_vitals", conn, if_exists="append", index=False
            )
            buffer = []
            print(f"  loaded {i:,}/{len(files):,} files")

    conn.executescript("""
    CREATE INDEX IF NOT EXISTS ix_vitals_label ON icu_vitals (SepsisLabel);
    CREATE INDEX IF NOT EXISTS ix_vitals_cohort ON icu_vitals (cohort);
    ANALYZE;
    """)
    rows, patients = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT patient_id) FROM icu_vitals"
    ).fetchone()
    conn.close()
    print(f"Done: {rows:,} patient-hours from {patients:,} ICU stays.")
    return rows


if __name__ == "__main__":
    seed()

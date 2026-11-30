"""Score a single ICU stay hour by hour with the trained model.

The same SQL feature view used in training is applied to the new patient in
an in-memory SQLite database, so training and inference share one feature
definition.

Usage:
    python src/predict.py data/raw/p000009.psv
"""

import sqlite3
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import LABEL, MODEL_DIR, RAW_COLUMNS, SQL_FEATURES_PATH  # noqa: E402
from preprocess import forward_fill  # noqa: E402
from seed_db import cohort_from_patient_id, create_schema  # noqa: E402

MODEL_PATH = MODEL_DIR / "sepsis_model.joblib"


def load_bundle(path: Path = MODEL_PATH) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"No trained model at '{path}'. Run src/train_models.py first.")
    return joblib.load(path)


def engineer(raw: pd.DataFrame, patient_id: str = "p000000") -> pd.DataFrame:
    """Run the SQL feature view over one patient's hourly rows."""
    raw = raw.copy()
    if LABEL not in raw.columns:
        raw[LABEL] = 0
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    raw = raw[RAW_COLUMNS]
    raw.insert(0, "patient_id", patient_id)
    raw.insert(1, "cohort", cohort_from_patient_id(patient_id))
    raw.insert(2, "hour_idx", range(len(raw)))

    conn = sqlite3.connect(":memory:")
    create_schema(conn)
    raw.to_sql("icu_vitals", conn, if_exists="append", index=False)
    conn.executescript(Path(SQL_FEATURES_PATH).read_text())
    feats = pd.read_sql_query("SELECT * FROM v_engineered_icu_vitals ORDER BY hour_idx", conn)
    conn.close()
    return forward_fill(feats)


def score(raw: pd.DataFrame, bundle: dict, patient_id: str = "p000000") -> pd.DataFrame:
    """Return the engineered rows plus `risk` and `alert` columns."""
    feats = engineer(raw, patient_id)
    X = bundle["imputer"].transform(feats[bundle["features"]].astype("float32"))
    feats["risk"] = bundle["model"].predict_proba(X)[:, 1]
    feats["alert"] = (feats["risk"] >= bundle["threshold"]).astype(int)
    return feats


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python src/predict.py <patient.psv>")
    path = Path(sys.argv[1])
    out = score(pd.read_csv(path, sep="|"), load_bundle(), path.stem)
    first = out.loc[out.alert == 1, "ICULOS"]
    print(out[["ICULOS", "HR", "Resp", "Temp", "SBP", "risk", "alert"]].round(3).to_string(index=False))
    print(f"\nFirst alert at ICU hour {int(first.iloc[0])}." if len(first) else "\nNo alert fired.")

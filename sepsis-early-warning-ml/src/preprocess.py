"""Load the engineered feature view, split by patient, and impute.

Two rules keep the evaluation honest:
1. Patients, not rows, are split. All hours of one ICU stay land in exactly
   one of train / validation / test, so the model never sees a test
   patient's earlier hours during training.
2. Anything learned from data (fill-in medians, scaling) is fitted on the
   training patients only and then applied to validation and test.
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DB_PATH, ID_COLUMNS, LABEL, LABS, RANDOM_STATE, VITALS

VIEW = "v_engineered_icu_vitals"

# Carry the last reading forward for at most this many hours. Vitals are
# charted roughly hourly; labs are drawn about once a day.
VITAL_FFILL_HOURS = 4
LAB_FFILL_HOURS = 24


def load_feature_view(db_path: Path = DB_PATH, chunk_rows: int = 200_000) -> pd.DataFrame:
    """Read the feature view in chunks, storing numbers as float32.

    Reading 1.5M rows x 77 columns in one go creates ~100M Python objects and
    can exhaust memory on a laptop; chunking keeps peak memory low.
    """
    if not Path(db_path).exists():
        raise FileNotFoundError(
            f"Database not found at '{db_path}'. Run src/seed_db.py and src/build_features.py."
        )
    conn = sqlite3.connect(db_path)
    chunks = []
    for chunk in pd.read_sql_query(f"SELECT * FROM {VIEW}", conn, chunksize=chunk_rows):
        for col in chunk.columns:
            if col in ("patient_id", "cohort"):
                chunk[col] = chunk[col].astype("category")
            elif col in ("hour_idx", LABEL):
                chunk[col] = chunk[col].astype(np.int32)
            else:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype(np.float32)
        chunks.append(chunk)
    conn.close()
    df = pd.concat(chunks, ignore_index=True)
    for col in ("patient_id", "cohort"):
        df[col] = df[col].astype(str)
    df = df.sort_values(["patient_id", "hour_idx"]).reset_index(drop=True)
    mb = df.memory_usage(deep=True).sum() / 1e6
    print(f"Loaded {len(df):,} patient-hours from {df['patient_id'].nunique():,} ICU stays ({mb:,.0f} MB).")
    return df


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in ID_COLUMNS + [LABEL]]


def forward_fill(df: pd.DataFrame) -> pd.DataFrame:
    """Carry each patient's last reading forward, never across patients."""
    df = df.copy()
    groups = df.groupby("patient_id", sort=False)
    vitals = [c for c in VITALS if c in df.columns]
    labs = [c for c in LABS if c in df.columns]
    df[vitals] = groups[vitals].ffill(limit=VITAL_FFILL_HOURS)
    df[labs] = groups[labs].ffill(limit=LAB_FFILL_HOURS)
    return df


@dataclass
class PatientSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    features: list = field(default_factory=list)


def split_patients(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> PatientSplit:
    """Split stays into train / validation / test, stratified on whether the
    patient ever develops sepsis so each split has a similar septic share."""
    per_patient = df.groupby("patient_id")[LABEL].max()
    ids, septic = per_patient.index.values, per_patient.values

    stratify = septic if septic.sum() >= 2 else None
    trainval_ids, test_ids = train_test_split(
        ids, test_size=test_size, random_state=random_state, stratify=stratify
    )
    tv_septic = per_patient.loc[trainval_ids].values
    stratify = tv_septic if tv_septic.sum() >= 2 else None
    train_ids, val_ids = train_test_split(
        trainval_ids,
        test_size=val_size / (1 - test_size),
        random_state=random_state,
        stratify=stratify,
    )

    def part(selected):
        return df[df["patient_id"].isin(selected)].reset_index(drop=True)

    split = PatientSplit(part(train_ids), part(val_ids), part(test_ids), feature_columns(df))
    for name, d in [("train", split.train), ("val", split.val), ("test", split.test)]:
        n_pat = d["patient_id"].nunique()
        n_sep = d.groupby("patient_id")[LABEL].max().sum()
        print(f"  {name:<5} {n_pat:>6,} stays ({n_sep:,} septic) | {len(d):>9,} hours")
    return split


def split_train_val(df: pd.DataFrame, val_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Two-way patient split, used when the test set is a whole other hospital."""
    per_patient = df.groupby("patient_id")[LABEL].max()
    stratify = per_patient.values if per_patient.sum() >= 2 else None
    train_ids, val_ids = train_test_split(
        per_patient.index.values, test_size=val_size, random_state=random_state, stratify=stratify
    )
    return (
        df[df["patient_id"].isin(train_ids)].reset_index(drop=True),
        df[df["patient_id"].isin(val_ids)].reset_index(drop=True),
    )


class MedianImputer:
    """Fill remaining gaps with medians learned from the training patients."""

    def fit(self, X: pd.DataFrame) -> "MedianImputer":
        self.medians_ = X.median(numeric_only=True)
        # A column that is entirely missing in training gets 0
        self.medians_ = self.medians_.fillna(0.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.fillna(self.medians_)


def to_xy(df: pd.DataFrame, features: list):
    return df[features].astype(np.float32), df[LABEL].astype(int).values

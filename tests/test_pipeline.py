"""End-to-end and unit tests. They run on synthetic data, so the real
PhysioNet files are not needed.

    pytest -q
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import build_features  # noqa: E402
import seed_db  # noqa: E402
from evaluate import (  # noqa: E402
    DT_EARLY, DT_LATE, DT_OPTIMAL, normalized_utility, patient_level, patient_utility,
)
from preprocess import MedianImputer, forward_fill, split_patients  # noqa: E402
from synthetic import write_synthetic_dataset  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    write_synthetic_dataset(tmp / "raw", n_patients=60, seed=1)
    db_path = tmp / "test.db"
    seed_db.seed(tmp / "raw", db_path)
    build_features.build_feature_view(db_path)
    return db_path


def read_view(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM v_engineered_icu_vitals ORDER BY patient_id, hour_idx", conn)
    conn.close()
    return df


def test_seed_loads_every_hour(db, tmp_path):
    conn = sqlite3.connect(db)
    rows, patients = conn.execute("SELECT COUNT(*), COUNT(DISTINCT patient_id) FROM icu_vitals").fetchone()
    cohorts = dict(conn.execute("SELECT cohort, COUNT(DISTINCT patient_id) FROM icu_vitals GROUP BY cohort"))
    conn.close()
    assert patients == 60
    assert rows > 60 * 20
    assert set(cohorts) == {"A", "B"}


def test_features_never_look_ahead(db):
    """Changing a future reading must not change any earlier feature value."""
    df = read_view(db)
    pid = df.patient_id.iloc[0]
    conn = sqlite3.connect(db)
    conn.execute("UPDATE icu_vitals SET HR = 999 WHERE patient_id = ? AND hour_idx = 10", (pid,))
    conn.commit()
    conn.close()
    after = read_view(db)
    before_p = df[(df.patient_id == pid) & (df.hour_idx < 10)].reset_index(drop=True)
    after_p = after[(after.patient_id == pid) & (after.hour_idx < 10)].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_p, after_p)


def test_forward_fill_stays_within_patient():
    df = pd.DataFrame({
        "patient_id": ["a", "a", "b", "b"],
        "hour_idx": [0, 1, 0, 1],
        "HR": [80.0, np.nan, np.nan, 90.0],
        "WBC": [10.0, np.nan, np.nan, np.nan],
    })
    out = forward_fill(df)
    assert out.HR.tolist()[:2] == [80.0, 80.0]
    assert np.isnan(out.HR.iloc[2])  # patient b must not inherit patient a's value
    assert np.isnan(out.WBC.iloc[2])


def test_split_has_no_patient_overlap(db):
    split = split_patients(read_view(db))
    train, val, test = (set(d.patient_id) for d in (split.train, split.val, split.test))
    assert not (train & val) and not (train & test) and not (val & test)
    assert "SepsisLabel" not in split.features and "patient_id" not in split.features


def test_imputer_uses_training_medians_only():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    test = pd.DataFrame({"x": [np.nan, 100.0]})
    assert MedianImputer().fit(train).transform(test).x.tolist() == [2.0, 100.0]


def test_utility_matches_challenge_rules():
    labels = np.zeros(40, int)
    labels[20:] = 1  # onset t_sepsis = 26
    t_sepsis = 20 - DT_OPTIMAL
    # A perfect alert in the reward window scores the maximum
    best = np.zeros(40)
    best[t_sepsis + DT_EARLY: t_sepsis + DT_LATE + 1] = 1
    assert patient_utility(labels, best) > 0
    # Never alerting on a septic patient is penalised
    assert patient_utility(labels, np.zeros(40)) < 0
    # A false alarm on a healthy patient costs 0.05 per hour
    assert patient_utility(np.zeros(10, int), np.ones(10)) == pytest.approx(-0.5)


def test_normalized_utility_bounds():
    rows = []
    for i in range(20):
        lab = np.zeros(50, int)
        if i % 3 == 0:
            lab[30:] = 1
        rows.append(pd.DataFrame({"patient_id": f"p{i}", "hour_idx": range(50), "SepsisLabel": lab}))
    df = pd.concat(rows, ignore_index=True)
    assert normalized_utility(df.assign(alert=0)) == pytest.approx(0.0)
    pos = df.groupby("patient_id").cumcount()
    first = df.patient_id.map(df[df.SepsisLabel == 1].groupby("patient_id").hour_idx.min())
    t_sep = first - DT_OPTIMAL
    perfect = (pos >= t_sep + DT_EARLY) & (pos <= t_sep + DT_LATE)
    assert normalized_utility(df.assign(alert=perfect.astype(int))) == pytest.approx(1.0)


def test_lead_time():
    labels = np.zeros(30, int)
    labels[15:] = 1  # onset = hour 21
    alerts = np.zeros(30, int)
    alerts[12:] = 1
    df = pd.DataFrame({"patient_id": "p", "hour_idx": range(30), "SepsisLabel": labels, "alert": alerts})
    m = patient_level(df)
    assert m["median_lead_hours"] == 9
    assert m["patient_sensitivity"] == 1.0

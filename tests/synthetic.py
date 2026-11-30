"""Generate small synthetic PhysioNet-format .psv files for testing.

The values are random and clinically meaningless. They only exist so the
pipeline can be exercised end to end without the real dataset.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import LABS, RAW_COLUMNS  # noqa: E402

LAB_MEANS = {
    "WBC": 10, "Lactate": 1.5, "Creatinine": 1.1, "Platelets": 220,
    "BUN": 18, "Glucose": 130, "Bilirubin_total": 0.8,
}


def make_patient(rng: np.random.Generator, septic: bool) -> pd.DataFrame:
    hours = int(rng.integers(20, 60))
    onset = int(rng.integers(12, hours)) if septic else None
    t = np.arange(hours)
    drift = np.zeros(hours)
    if septic:
        drift = np.clip((t - (onset - 10)) / 10, 0, None)

    df = pd.DataFrame(index=t, columns=RAW_COLUMNS, dtype=float)
    df["HR"] = 85 + 20 * drift + rng.normal(0, 6, hours)
    df["Resp"] = 17 + 6 * drift + rng.normal(0, 2, hours)
    df["Temp"] = 37 + 1.2 * drift + rng.normal(0, 0.3, hours)
    df["SBP"] = 125 - 20 * drift + rng.normal(0, 8, hours)
    df["DBP"] = 65 - 8 * drift + rng.normal(0, 5, hours)
    df["MAP"] = (df["SBP"] + 2 * df["DBP"]) / 3
    df["O2Sat"] = 97 - 2 * drift + rng.normal(0, 1, hours)
    for lab in LABS:
        mean = LAB_MEANS.get(lab, 5.0)
        values = mean * (1 + 0.5 * drift) * rng.lognormal(0, 0.1, hours)
        keep = rng.random(hours) < 0.1
        df[lab] = np.where(keep, values, np.nan)
    # Vitals are sometimes missing too
    for col in ["HR", "Resp", "Temp", "SBP", "DBP", "MAP", "O2Sat"]:
        df.loc[rng.random(hours) < 0.15, col] = np.nan
    df["Age"] = round(float(rng.uniform(20, 90)), 2)
    df["Gender"] = int(rng.integers(0, 2))
    df["Unit1"] = float(rng.integers(0, 2))
    df["Unit2"] = 1 - df["Unit1"]
    df["HospAdmTime"] = -round(float(rng.uniform(0, 50)), 2)
    df["ICULOS"] = t + 1
    df["SepsisLabel"] = 0
    if septic:
        df.loc[t >= max(onset - 6, 0), "SepsisLabel"] = 1
    df["Gender"] = df["Gender"].astype(int)
    df["ICULOS"] = df["ICULOS"].astype(int)
    df["SepsisLabel"] = df["SepsisLabel"].astype(int)
    return df


def write_synthetic_dataset(out_dir: Path, n_patients: int = 120, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_patients):
        prefix = "p0" if i % 2 == 0 else "p1"
        pid = f"{prefix}{i:05d}"
        df = make_patient(rng, septic=rng.random() < 0.25)
        df.to_csv(out_dir / f"{pid}.psv", sep="|", index=False, na_rep="NaN")


if __name__ == "__main__":
    write_synthetic_dataset(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw"))

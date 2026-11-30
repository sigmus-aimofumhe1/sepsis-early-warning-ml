"""Exploratory charts of the engineered features.

Usage:
    python src/plot_eda.py
Charts are written to reports/figures/eda_*.png.
"""

import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DB_PATH, FIGURE_DIR  # noqa: E402
from report import SEPTIC, STABLE, TEXT_2  # noqa: E402  (also applies the shared chart style)

COLUMNS = [
    "patient_id", "SepsisLabel", "HR", "Resp", "Temp", "SBP", "MAP", "O2Sat",
    "hr_volatility_3h", "temp_trend_4h", "shock_index", "sirs_score", "lactate_max_24h",
]


def load(sample_patients: int = 8000) -> pd.DataFrame:
    if not DB_PATH.exists():
        sys.exit(f"Database missing at '{DB_PATH}'. Run seed_db.py and build_features.py first.")
    conn = sqlite3.connect(DB_PATH)
    ids = pd.read_sql_query(
        f"SELECT patient_id FROM (SELECT DISTINCT patient_id FROM icu_vitals) "
        f"ORDER BY RANDOM() LIMIT {sample_patients}", conn
    ).patient_id
    placeholders = ",".join("?" * len(ids))
    df = pd.read_sql_query(
        f"SELECT {', '.join(COLUMNS)} FROM v_engineered_icu_vitals WHERE patient_id IN ({placeholders})",
        conn, params=list(ids),
    )
    conn.close()
    return df


def overlay(ax, df, col, bins, xlabel):
    for label, color, name in [(0, STABLE, "Other hours"), (1, SEPTIC, "Septic-labelled hours")]:
        vals = df.loc[df.SepsisLabel == label, col].dropna()
        ax.hist(vals, bins=bins, density=True, histtype="step", color=color, lw=2, label=name)
    ax.set(xlabel=xlabel, ylabel="Share of hours (density)")
    ax.legend(fontsize=8)


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load()

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    overlay(axes[0, 0], df, "hr_volatility_3h", np.linspace(0, 30, 31), "HR volatility (3 h, bpm)")
    overlay(axes[0, 1], df, "shock_index", np.linspace(0.2, 1.6, 36), "Shock index (HR / SBP)")
    overlay(axes[1, 0], df, "Resp", np.linspace(5, 45, 41), "Respiratory rate (breaths/min)")
    overlay(axes[1, 1], df, "Temp", np.linspace(34, 41, 36), "Temperature (C)")
    fig.suptitle("Septic-labelled hours vs other hours", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "eda_distributions.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    rate = df.groupby("sirs_score").SepsisLabel.agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(rate.sirs_score, rate["mean"] * 100, color=STABLE, width=0.6)
    for x, m, n in zip(rate.sirs_score, rate["mean"], rate["size"]):
        ax.annotate(f"{m:.1%}\n({n:,} h)", (x, m * 100), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT_2)
    ax.grid(axis="x", visible=False)
    ax.set(title="Septic-labelled hours by SIRS criteria met", xlabel="SIRS criteria met in last 6 h",
           ylabel="% of hours labelled septic")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "eda_sirs.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved EDA charts to {FIGURE_DIR}")


if __name__ == "__main__":
    main()

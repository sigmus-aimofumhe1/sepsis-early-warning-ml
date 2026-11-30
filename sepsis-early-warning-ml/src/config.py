"""Shared paths and constants for the sepsis early-warning pipeline.

All paths are resolved relative to the repository root, so every script works
no matter which directory it is launched from.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "sepsis_hospital.db"
SQL_FEATURES_PATH = ROOT / "sql" / "engineer_features.sql"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42

# Columns in every PhysioNet/CinC 2019 .psv file, in file order.
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    "Platelets",
]
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
LABEL = "SepsisLabel"
RAW_COLUMNS = VITALS + LABS + DEMOGRAPHICS + [LABEL]

# Columns that identify a row rather than describe the patient.
ID_COLUMNS = ["patient_id", "cohort", "hour_idx"]

# In the PhysioNet 2019 labels, SepsisLabel switches to 1 six hours BEFORE the
# clinical onset time t_sepsis. So onset = first labelled hour + 6.
LABEL_LEAD_HOURS = 6

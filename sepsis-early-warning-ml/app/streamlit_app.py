"""Bedside-style demo: upload one patient's hourly .psv file and see the
model's sepsis risk score over the stay.

Run:
    streamlit run app/streamlit_app.py

This is a portfolio demo, not a medical device. Do not use it for patient care.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import LABEL, RAW_DATA_DIR  # noqa: E402
from predict import load_bundle, score  # noqa: E402

st.set_page_config(page_title="Sepsis Early Warning", layout="wide")
st.title("Sepsis early-warning risk monitor")
st.caption("Research demo trained on the PhysioNet/CinC 2019 ICU dataset. Not for clinical use.")


@st.cache_resource
def bundle():
    return load_bundle()


try:
    model = bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

source = st.radio("Patient data", ["Example patient from data/raw", "Upload a .psv file"], horizontal=True)
if source.startswith("Upload"):
    upload = st.file_uploader("Pipe-separated hourly file in PhysioNet format", type=["psv", "txt", "csv"])
    if upload is None:
        st.stop()
    raw, pid = pd.read_csv(upload, sep="|"), Path(upload.name).stem
else:
    files = sorted(RAW_DATA_DIR.glob("*.psv"))
    if not files:
        st.warning("No .psv files in data/raw. Upload one instead.")
        st.stop()
    path = st.selectbox("Patient", files, format_func=lambda p: p.stem)
    raw, pid = pd.read_csv(path, sep="|"), path.stem

result = score(raw, model, pid)
first_alert = result.loc[result.alert == 1, "ICULOS"]
has_label = LABEL in raw.columns and raw[LABEL].any()
onset = int(raw.loc[raw[LABEL] == 1, "ICULOS"].iloc[0]) + 6 if has_label else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", model["model_name"])
c2.metric("Hours in ICU", len(result))
c3.metric("Latest risk score", f"{result.risk.iloc[-1]:.2f}")
c4.metric("First alert (ICU hour)", int(first_alert.iloc[0]) if len(first_alert) else "none")
if onset is not None:
    msg = f"Recorded sepsis onset: ICU hour {onset}."
    if len(first_alert):
        msg += f" Alert lead time: {onset - int(first_alert.iloc[0])} h."
    st.info(msg)

st.subheader("Risk score by hour")
chart = result.set_index("ICULOS")[["risk"]].assign(threshold=model["threshold"])
st.line_chart(chart)

st.subheader("Vital signs")
vital = st.selectbox("Signal", ["HR", "Resp", "Temp", "MAP", "SBP", "O2Sat", "shock_index", "sirs_score"])
st.line_chart(result.set_index("ICULOS")[[vital]])

with st.expander("Hourly table"):
    cols = ["ICULOS", "HR", "Resp", "Temp", "MAP", "Lactate", "WBC", "sirs_score", "risk", "alert"]
    st.dataframe(result[cols].round(3))

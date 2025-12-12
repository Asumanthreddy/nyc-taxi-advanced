"""Light-weight Streamlit demo for predictions"""
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from src.features import add_time_features, haversine_distance

MODEL_PATH = "models/best_model.pkl"
st.title("NYC Taxi Trip Duration — Demo")
st.markdown("Upload CSV or use single-trip form to get predictions.")

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded, parse_dates=["pickup_datetime"]) if "pickup_datetime" in uploaded.name else pd.read_csv(uploaded)
    st.write(df.head())
    st.write("(Run batch predictions via API or local runner.)")

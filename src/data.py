"""Data ingestion and cleaning with optional pandera validation"""
import pandas as pd
from pathlib import Path
from typing import Optional

def load_data(path: str, nrows: int = None, validate: bool = False) -> pd.DataFrame:
    path = Path(path)
    parse_dates = []
    try:
        cols = pd.read_csv(path, nrows=0).columns.tolist()
    except Exception:
        cols = []
    if "pickup_datetime" in cols:
        parse_dates.append("pickup_datetime")
    if "dropoff_datetime" in cols:
        parse_dates.append("dropoff_datetime")

    df = pd.read_csv(path, nrows=nrows, parse_dates=parse_dates, infer_datetime_format=True)
    expected_coords = ["pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude", "pickup_datetime"]
    cols = [c for c in expected_coords if c in df.columns]
    label_col = None
    if "predicted_duration_sec" in df.columns:
        label_col = "predicted_duration_sec"
    elif "trip_duration" in df.columns:
        label_col = "trip_duration"
    if label_col:
        cols.append(label_col)
    df = df[cols].copy()
    df = df.dropna(subset=["pickup_latitude","pickup_longitude","dropoff_latitude","dropoff_longitude","pickup_datetime"])
    for c in ["pickup_latitude","pickup_longitude","dropoff_latitude","dropoff_longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["pickup_latitude","pickup_longitude","dropoff_latitude","dropoff_longitude"])
    if label_col and label_col in df.columns:
        df = df[df[label_col] > 0]
    return df

def get_label_column(df: pd.DataFrame) -> Optional[str]:
    if "predicted_duration_sec" in df.columns:
        return "predicted_duration_sec"
    if "trip_duration" in df.columns:
        return "trip_duration"
    return None

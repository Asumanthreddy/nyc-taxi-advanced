"""Feature engineering utilities"""
import numpy as np
import pandas as pd

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def add_time_features(df: pd.DataFrame, time_col: str = "pickup_datetime") -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[time_col])
    df["pickup_hour"] = dt.dt.hour
    df["pickup_day"] = dt.dt.day
    df["pickup_weekday"] = dt.dt.weekday
    df["pickup_month"] = dt.dt.month
    df["pickup_year"] = dt.dt.year
    df["pickup_minute"] = dt.dt.minute
    return df

def add_distance_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["haversine_km"] = haversine_distance(
        df["pickup_latitude"], df["pickup_longitude"],
        df["dropoff_latitude"], df["dropoff_longitude"]
    )
    return df

def prepare_features(df):
    df = add_time_features(df)
    df = add_distance_feature(df)
    feature_cols = ["haversine_km", "pickup_hour", "pickup_weekday", "pickup_month"]
    if "passenger_count" in df.columns:
        feature_cols.append("passenger_count")
    X = df[feature_cols].fillna(0)
    y = df["predicted_duration_sec"] if "predicted_duration_sec" in df.columns else (df["trip_duration"] if "trip_duration" in df.columns else None)
    return X, y

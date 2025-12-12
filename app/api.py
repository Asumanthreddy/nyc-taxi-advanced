"""FastAPI production inference service for the trained model."""
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import pandas as pd
from pathlib import Path
from src.features import prepare_features

MODEL_PATH = Path("models/best_model.pkl")
app = FastAPI(title="NYC Taxi Trip Duration API", version="1.0")

class TripInput(BaseModel):
    pickup_datetime: Optional[str] = None
    pickup_latitude: float = Field(..., ge=-90.0, le=90.0)
    pickup_longitude: float = Field(..., ge=-180.0, le=180.0)
    dropoff_latitude: float = Field(..., ge=-90.0, le=90.0)
    dropoff_longitude: float = Field(..., ge=-180.0, le=180.0)
    passenger_count: Optional[int] = Field(1, ge=0, le=100)

_model = None

def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model

@app.get("/health")
def health():
    return {"status": "ok", "model_exists": MODEL_PATH.exists()}

@app.post("/predict")
def predict(record: TripInput):
    try:
        model = load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    df = pd.DataFrame([record.dict()])
    X = prepare_features(df)[0]
    try:
        preds = model.predict(X.values)
    except Exception:
        preds = model.predict(X)
    return {"predicted_duration_sec": float(preds[0])}

@app.post("/predict_batch")
async def predict_batch(file: UploadFile = File(...)):
    try:
        model = load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    try:
        df = pd.read_csv(file.file, parse_dates=["pickup_datetime"])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {e}")
    X, _ = prepare_features(df)
    try:
        preds = model.predict(X.values)
    except Exception:
        preds = model.predict(X)
    out = df.copy().reset_index(drop=True)
    out["predicted_duration_sec"] = preds
    return out.to_dict(orient="records")

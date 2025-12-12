"""Modeling pipeline with LightGBM and selection logic"""
from typing import Optional
import os, json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    import optuna
except Exception:
    optuna = None

from src.features import prepare_features
from src.data import load_data, get_label_column

def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)

def evaluate(y_true, y_pred):
    return {"rmse": rmse(y_true, y_pred), "mae": mean_absolute_error(y_true, y_pred), "r2": r2_score(y_true, y_pred)}

def build_sklearn_pipeline(model):
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
    ttr = TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
    return ttr

def build_lgbm_ttr(params: Optional[dict] = None):
    if lgb is None:
        raise ImportError("lightgbm is not installed.")
    base_params = {"n_estimators": 1000, "learning_rate": 0.05, "random_state": 42, "n_jobs": -1}
    if params:
        base_params.update(params)
    lgbm = lgb.LGBMRegressor(**base_params)
    ttr = TransformedTargetRegressor(regressor=lgbm, func=np.log1p, inverse_func=np.expm1)
    return ttr

def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds = cross_val_predict(model, X.values, y.values, cv=kf, n_jobs=-1)
    metrics = evaluate(y.values, preds)
    return preds, metrics

def train_and_select(data_path: str, sample: Optional[int] = None, out_dir: str = "models", tune: bool = False, tune_trials: int = 30):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    df = load_data(data_path, nrows=sample)
    label_col = get_label_column(df)
    if label_col is None:
        raise RuntimeError("Label column not found.")
    X, y = prepare_features(df)
    X_train_full, X_hold, y_train_full, y_hold = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.1, random_state=42)
    results = {}
    print("Training Linear model...")
    lr = build_sklearn_pipeline(LinearRegression())
    preds_lr, metrics_lr = cross_validate_model(lr, X_train, y_train, n_splits=5)
    lr.fit(X_train_full.values, y_train_full.values)
    hold_preds_lr = lr.predict(X_hold.values)
    hold_metrics_lr = evaluate(y_hold.values, hold_preds_lr)
    joblib.dump(lr, os.path.join(out_dir, "linear_model.pkl"))
    results["linear"] = {"cv": metrics_lr, "holdout": hold_metrics_lr, "path": os.path.join(out_dir, "linear_model.pkl")}
    print("Training Random Forest...")
    rf = build_sklearn_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42))
    preds_rf, metrics_rf = cross_validate_model(rf, X_train, y_train, n_splits=5)
    rf.fit(X_train_full.values, y_train_full.values)
    hold_preds_rf = rf.predict(X_hold.values)
    hold_metrics_rf = evaluate(y_hold.values, hold_preds_rf)
    joblib.dump(rf, os.path.join(out_dir, "rf_model.pkl"))
    results["rf"] = {"cv": metrics_rf, "holdout": hold_metrics_rf, "path": os.path.join(out_dir, "rf_model.pkl")}
    lgb_params = None
    if tune and optuna is not None and lgb is not None:
        try:
            print(f"Tuning LightGBM (trials={tune_trials}) ...")
            best_params = tune_lgbm_optuna(X_train, y_train, n_trials=tune_trials)
            lgb_params = best_params
            print("Best LightGBM params:", lgb_params)
        except Exception as e:
            print("Tuning failed:", e)
            lgb_params = None
    if lgb is not None:
        print("Training LightGBM with early stopping...")
        lgbm_ttr = build_lgbm_ttr(lgb_params)
        fit_params = {"regressor__early_stopping_rounds": 50, "regressor__eval_set": [(X_val.values, y_val.values)], "regressor__verbose": False}
        lgbm_ttr.fit(X_train_full.values, y_train_full.values, **fit_params)
        preds_lgb, metrics_lgb = cross_validate_model(lgbm_ttr, X_train, y_train, n_splits=5)
        hold_preds_lgb = lgbm_ttr.predict(X_hold.values)
        hold_metrics_lgb = evaluate(y_hold.values, hold_preds_lgb)
        joblib.dump(lgbm_ttr, os.path.join(out_dir, "lgbm_model.pkl"))
        results["lgbm"] = {"cv": metrics_lgb, "holdout": hold_metrics_lgb, "path": os.path.join(out_dir, "lgbm_model.pkl")}
    else:
        print("lightgbm not installed; skipping LGBM model.")
    best_name = None
    best_rmse = float("inf")
    for name, r in results.items():
        rm = r["holdout"]["rmse"]
        if rm < best_rmse:
            best_rmse = rm
            best_name = name
    if best_name is None:
        raise RuntimeError("No models were trained.")
    best_path = results[best_name]["path"]
    best_model = joblib.load(best_path)
    joblib.dump(best_model, os.path.join(out_dir, "best_model.pkl"))
    metrics_out = {"selected": best_name, "selected_holdout_rmse": best_rmse, "results": results}
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
    metrics_out = convert(metrics_out)
    with open("outputs/metrics.json", "w") as f:
        import json
        json.dump(metrics_out, f, indent=2)
    print("Training complete. Best model:", best_name)
    return os.path.join(out_dir, "best_model.pkl"), metrics_out

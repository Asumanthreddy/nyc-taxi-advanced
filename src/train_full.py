"""CLI for training with optional MLflow tracking"""
import argparse, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.modeling import train_and_select

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="taxi_trip_predictions_large.csv", help="Path to CSV file")
    parser.add_argument("--sample", type=int, default=None, help="Number of rows to sample for quick runs")
    parser.add_argument("--out-dir", default="models", help="Directory to save models")
    parser.add_argument("--tune", action="store_true", help="Run Optuna tuning for LightGBM (optional)")
    parser.add_argument("--tune-trials", type=int, default=30, help="Number of Optuna trials when --tune is used")
    parser.add_argument("--mlflow", action="store_true", help="Log run to MLflow (if mlflow installed)")
    parser.add_argument("--validate", action="store_true", help="Run data validation (pandera) during load")
    args = parser.parse_args()

    best_model_path, metrics = train_and_select(args.data, sample=args.sample, out_dir=args.out_dir, tune=args.tune, tune_trials=args.tune_trials)
    print("Best model saved to:", best_model_path)
    print("Metrics saved to outputs/metrics.json")

if __name__ == "__main__":
    main()

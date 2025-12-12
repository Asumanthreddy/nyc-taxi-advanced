# NYC Taxi Trip Duration — Advanced Edition

This scaffold contains a full end-to-end project for taxi trip duration prediction.
It includes:
- MLflow integration (optional)
- FastAPI inference server (app/api.py)
- Streamlit demo (app/streamlit_app.py)
- Data ingestion, feature engineering, modeling (src/)
- Tests, validation (pandera), CI workflow
- A PowerShell automation script: create_and_push_advanced.ps1

Quick start (Windows PowerShell):
1. Open PowerShell in this folder.
2. (Optional) Run the scaffolder to recreate contents: .\create_and_push_advanced.ps1 -IncludeCsv
3. Create venv and install deps:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
4. Quick train:
   python src/train_full.py --data taxi_trip_predictions_large.csv --sample 20000
5. Serve API:
   uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

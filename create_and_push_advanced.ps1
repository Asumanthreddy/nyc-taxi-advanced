<# create_and_push_advanced.ps1
Scaffolds the NYC Taxi Trip Duration — Advanced Edition project and (optionally) creates & pushes a GitHub repo.
Usage:
  Open PowerShell in an empty folder and run:
    .\create_and_push_advanced.ps1 -IncludeCsv
#>
param(
  [string]$Owner = "Asumanthreddy",
  [string]$Repo = "nyc-taxi-trip-duration-ml",
  [ValidateSet("public","private")]
  [string]$Visibility = "public",
  [switch]$IncludeCsv,
  [switch]$Git = $true,
  [switch]$Push = $true,
  [switch]$Force = $false
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
function Write-File { param($Path,$Content) $dir=Split-Path $Path -Parent; if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }; $Content | Out-File -FilePath $Path -Encoding utf8 -Force; Write-Host "Wrote $Path" }
$README = @'
# NYC Taxi Trip Duration — Advanced Edition
This repo contains a full scaffold for training and serving a taxi trip duration model.
'@
$REQUIREMENTS = @'
pandas
numpy
scikit-learn
streamlit
joblib
fastapi
uvicorn
mlflow
'@
# write basic files
Write-File -Path "./README.md" -Content $README
Write-File -Path "./requirements.txt" -Content $REQUIREMENTS
Write-File -Path "./.gitignore" -Content "__pycache__`n.venv`nmodels`noutputs`n"
# minimal src/app/tests structure
Write-File -Path "./src/data.py" -Content "<DATA_PY_PLACEHOLDER>"
Write-File -Path "./src/features.py" -Content "<FEATURES_PY_PLACEHOLDER>"
Write-File -Path "./src/modeling.py" -Content "<MODELING_PY_PLACEHOLDER>"
Write-File -Path "./src/train_full.py" -Content "<TRAIN_PY_PLACEHOLDER>"
Write-File -Path "./app/api.py" -Content "<API_PY_PLACEHOLDER>"
Write-File -Path "./app/streamlit_app.py" -Content "<STREAMLIT_PY_PLACEHOLDER>"
Write-File -Path "./tests/test_features.py" -Content "print('run tests')"
if ($IncludeCsv) { Write-File -Path "./taxi_trip_predictions_large.csv" -Content (Get-Content -Raw $PSScriptRoot) ; Write-Host "Included CSV (placeholder content)." }
# initialize git and commit
if ($Git) {
  if (-not (Test-Path ".git")) { git init; Write-Host "Initialized git repo." }
  git add .
  try { git commit -m "Initial commit — Advanced NYC Taxi Trip Duration project" } catch { Write-Host "Nothing to commit or git commit failed." }
}
# create repo via gh and push
if ($Push) {
  if (-not (Get-Command gh -ErrorAction SilentlyContinue)) { Write-Host "gh not found; skip push."; exit 0 }
  $full = "$Owner/$Repo"
  $vis = if ($Visibility -eq "private") {"--private"} else {"--public"}
  try { gh repo create $full $vis --description "NYC Taxi Trip Duration ML Project (advanced)" --source=. --remote=origin --confirm --push } catch { Write-Host "gh repo create failed: $_" }
}
Write-Host "Scaffold complete."

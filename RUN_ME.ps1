# AETHER - one-click setup + benchmark (run this from inside the project folder)
# Right-click -> Run with PowerShell, OR in PowerShell type:  .\RUN_ME.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "`n=== AETHER setup ===" -ForegroundColor Cyan
Write-Host "Folder: $PSScriptRoot"

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Write-Host "Creating .venv ..."
    python -m venv .venv
}
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -m pip freeze | Set-Content -Encoding utf8 requirements-lock.txt
& ".\.venv\Scripts\python.exe" --version
& ".\.venv\Scripts\python.exe" -c "import gymnasium, stable_baselines3; print('gymnasium', gymnasium.__version__); print('stable_baselines3', stable_baselines3.__version__)"

Write-Host "`n=== Unit tests ===" -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m tests.test_evaluate
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed - stop and send me the output above." }

Write-Host "`n=== Evaluating v0.2 baseline (50 eps) ===" -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m src.evaluate --model models/best/best_model --episodes 50 --seed-start 10000 --output results/eval_v02_baseline_v4_10000_50eps.csv --overwrite

Write-Host "`n=== Evaluating v0.3 (50 eps) ===" -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m src.evaluate --model models/v03/best/best_model --episodes 50 --seed-start 10000 --output results/eval_v03_v4_10000_50eps.csv --overwrite

Write-Host "`n=== Evaluating v0.4 (50 eps) ===" -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m src.evaluate --model models/v04/aether_v04_final --episodes 50 --seed-start 10000 --output results/eval_v04_v4_10000_50eps.csv --overwrite

Write-Host "`n=== DONE ===" -ForegroundColor Green
Write-Host "Results are in the results\ folder."
Write-Host "Next (separate commands, when you are ready):"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python -m src.play --model models/best/best_model --episodes 3"
Write-Host "  streamlit run app.py"
Write-Host "`nPress Enter to close..."
Read-Host

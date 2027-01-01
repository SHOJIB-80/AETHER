# AETHER v0.5 fine-tune runner (run from project root, venv active OR not)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".\.venv\Scripts\python.exe")) { python -m venv .venv }
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

Write-Host "`n=== v0.5 fine-tune: 150k steps, lr 5e-5 (baseline untouched) ===" -ForegroundColor Cyan
Write-Host "This takes roughly 5-15 minutes. Checkpoints every 10k steps."
& ".\.venv\Scripts\python.exe" -m src.train_v05 --timesteps 150000 --lr 0.00005 --eval-freq 10000 --checkpoint-freq 10000 --run-name v05

Write-Host "`n=== Evaluating baseline vs v05 checkpoints (dev seeds 10000-10049) ===" -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m src.evaluate --model models/best/best_model --episodes 50 --seed-start 10000 --output results/eval_v02_baseline_v4_10000_50eps.csv --overwrite
foreach ($m in (Get-ChildItem "models\v05\checkpoints\*.zip" | Sort-Object Name)) {
    $name = $m.BaseName
    & ".\.venv\Scripts\python.exe" -m src.evaluate --model $m.FullName --episodes 50 --seed-start 10000 --output "results/eval_${name}_10000_50eps.csv" --overwrite
}
& ".\.venv\Scripts\python.exe" -m src.evaluate --model models/v05/aether_v05_final --episodes 50 --seed-start 10000 --output results/eval_v05_final_10000_50eps.csv --overwrite

Write-Host "`n=== Held-out check: best-looking checkpoint vs baseline (seeds 20000-20049) ===" -ForegroundColor Cyan
Write-Host "Pick the checkpoint with best SETTLED + gentle touchdown + on-pad legs above,"
Write-Host "then re-run ONE line like:"
Write-Host "  .\.venv\Scripts\python.exe -m src.evaluate --model models/v05/checkpoints/aether_v05_80000_steps --episodes 50 --seed-start 20000 --output results/eval_HELDOUT.csv --overwrite"
Write-Host "`n=== DONE === results are in results\ folder. Send me that folder's CSVs."
Read-Host

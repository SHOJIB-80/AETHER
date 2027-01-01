from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

ENV_ID = "LunarLander-v3"
DEFAULT_TIMESTEPS = 500_000

for folder in (LOG_DIR, MODEL_DIR, RESULTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

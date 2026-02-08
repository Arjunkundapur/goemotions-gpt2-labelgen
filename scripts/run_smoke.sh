#!/usr/bin/env bash
set -euo pipefail

echo "[smoke] Running unit tests..."
PYTHONPATH=. pytest -q

echo "[smoke] Checking import & predictor construction (requires trained model at artifacts/model)..."
python - <<'PY'
import os
from pathlib import Path
from inference.predictor import load_predictor_from_dir

model_dir = os.getenv("MODEL_DIR", "artifacts/model")
if Path(model_dir).exists():
    p = load_predictor_from_dir(model_dir)
    out = p.predict("I am so happy and grateful today!")
    print("[smoke] predict:", out["labels"], "warnings:", out["parsing_warnings"])
else:
    print("[smoke] model_dir missing; skip predictor smoke.")
PY

echo "[smoke] Done."

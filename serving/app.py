from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from inference.predictor import Predictor, load_predictor_from_dir
from ops.logging import get_logger
from serving.schemas import PredictRequest, PredictResponse

LOGGER = get_logger(__name__)
app = FastAPI(title="GoEmotions GPT-2 LabelGen API", version="1.0.0")

_PREDICTOR: Optional[Predictor] = None


def _get_model_dir() -> str:
    return os.getenv("MODEL_DIR", "artifacts/model")


@app.on_event("startup")
def _startup() -> None:
    global _PREDICTOR
    model_dir = _get_model_dir()
    if not Path(model_dir).exists():
        LOGGER.warning("MODEL_DIR does not exist yet: %s (API will error until trained model is present)", model_dir)
        _PREDICTOR = None
        return
    try:
        _PREDICTOR = load_predictor_from_dir(model_dir=model_dir, prompt_template_version=os.getenv("PROMPT_VERSION", "v1"))
        LOGGER.info("Loaded model from %s", model_dir)
    except Exception as e:
        LOGGER.exception("Failed to load predictor: %s", e)
        _PREDICTOR = None


@app.get("/health")
def health():
    return {"ok": _PREDICTOR is not None, "model_dir": _get_model_dir()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if _PREDICTOR is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train a model and/or set MODEL_DIR correctly.")
    try:
        out = _PREDICTOR.predict(req.text)
        if not req.return_raw:
            out["raw_decoded"] = None
        return JSONResponse(content=PredictResponse(**out).model_dump())
    except Exception:
        LOGGER.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed.")

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    return_raw: bool = Field(default=False, description="Include raw decoded generation in response")


class PredictResponse(BaseModel):
    labels: List[str]
    scores: Optional[Dict[str, float]] = None

    model_name_or_path: str
    label_ontology_hash: str
    prompt_template_version: str
    timestamp: int
    parsing_warnings: List[str] = Field(default_factory=list)

    unknown_rate: float = 0.0
    raw_decoded: Optional[str] = None

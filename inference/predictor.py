from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from data.ontology import LabelOntology, load_ontology
from data.prompting import DELIMITER, get_prompt_template
from inference.parsing import ParsedLabels, parse_generated_labels
from ops.logging import get_logger

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class PredictConfig:
    model_dir: Path
    prompt_template_version: str = "v1"
    max_new_tokens: int = 24
    do_sample: bool = False
    num_beams: int = 1
    abstain_enabled: bool = True
    abstain_min_labels: int = 1
    abstain_max_unknown_rate: float = 0.34


class Predictor:
    def __init__(self, cfg: PredictConfig):
        self.cfg = cfg
        if not cfg.model_dir.exists():
            raise FileNotFoundError(f"Model dir not found: {cfg.model_dir}")

        self.tokenizer = AutoTokenizer.from_pretrained(str(cfg.model_dir))
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = GPT2LMHeadModel.from_pretrained(str(cfg.model_dir))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        ont_path = cfg.model_dir / "label_ontology.json"
        if not ont_path.exists():
            raise FileNotFoundError(f"label_ontology.json missing in model dir: {ont_path}")
        self.ontology: LabelOntology = load_ontology(ont_path)

        meta_path = cfg.model_dir / "metadata.json"
        self.metadata: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as e:
                LOGGER.warning("Failed reading metadata.json: %s", e)

        self.template = get_prompt_template(cfg.prompt_template_version)

    @property
    def model_name_or_path(self) -> str:
        return str(self.cfg.model_dir)

    @property
    def label_ontology_hash(self) -> str:
        return self.ontology.hash()

    def _generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=int(self.cfg.max_new_tokens),
                do_sample=bool(self.cfg.do_sample),
                num_beams=int(self.cfg.num_beams),
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0], skip_special_tokens=True)

    def predict(self, text: str) -> Dict[str, Any]:
        ts = int(time.time())
        parsing_warnings: List[str] = []

        prompt = self.template.format(text)
        decoded = self._generate(prompt)

        parsed: ParsedLabels = parse_generated_labels(decoded, DELIMITER, self.ontology)
        parsing_warnings.extend(parsed.warnings)

        unk_rate = (parsed.unknown_count / max(1, parsed.total_parsed))
        if self.cfg.abstain_enabled:
            if parsed.total_parsed == 0:
                parsed = parsed.abstain("empty_generation_segment")
            elif len(parsed.labels) < self.cfg.abstain_min_labels:
                parsed = parsed.abstain(f"too_few_labels(min={self.cfg.abstain_min_labels})")
            elif unk_rate > self.cfg.abstain_max_unknown_rate:
                parsed = parsed.abstain(f"unknown_rate_too_high({unk_rate:.2f})")

        scores: Optional[Dict[str, float]] = None
        if parsed.labels:
            w = 1.0 / len(parsed.labels)
            scores = {l: w for l in parsed.labels}

        return {
            "labels": parsed.labels,
            "scores": scores,
            "raw_decoded": decoded,
            "unknown_rate": float(unk_rate),
            "model_name_or_path": self.model_name_or_path,
            "label_ontology_hash": self.label_ontology_hash,
            "prompt_template_version": self.cfg.prompt_template_version,
            "timestamp": ts,
            "parsing_warnings": parsing_warnings,
        }


def load_predictor_from_dir(model_dir: str, prompt_template_version: str = "v1") -> Predictor:
    return Predictor(PredictConfig(model_dir=Path(model_dir), prompt_template_version=prompt_template_version))

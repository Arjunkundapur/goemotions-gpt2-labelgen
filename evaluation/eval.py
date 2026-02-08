from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer, GPT2LMHeadModel

from data.ontology import load_ontology
from data.prompting import DELIMITER, get_prompt_template
from evaluation.metrics import compute_metrics
from inference.parsing import ParsedLabels, parse_generated_labels
from ops.logging import get_logger

LOGGER = get_logger(__name__)


def _load_yaml(path: str) -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _take_first(ds, n: Optional[int]):
    if n is None:
        return ds
    n = int(n)
    return ds.select(range(min(n, len(ds))))


def _generate_one(model, tokenizer, prompt: str, gen_max_new_tokens: int, do_sample: bool, num_beams: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=int(gen_max_new_tokens),
            do_sample=bool(do_sample),
            num_beams=int(num_beams),
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


def _sanity_check_golden(ontology_labels: List[str], parsed: List[ParsedLabels]) -> Dict[str, Any]:
    total = len(parsed)
    any_labels = sum(1 for p in parsed if len(p.labels) > 0)
    unknown_any = sum(1 for p in parsed if p.unknown_count > 0)
    return {
        "golden_total": total,
        "golden_any_labels_rate": (any_labels / total) if total else 0.0,
        "golden_unknown_any_rate": (unknown_any / total) if total else 0.0,
        "ontology_size": len(ontology_labels),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = _load_yaml(args.config)
    model_dir = Path(cfg["model_dir"])
    artifacts_dir = Path(cfg.get("artifacts_dir", "artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    ontology_path = model_dir / "label_ontology.json"
    if not ontology_path.exists():
        ontology_path = artifacts_dir / "label_ontology.json"
    ontology = load_ontology(ontology_path)

    prompt_version = cfg.get("prompt_template_version", "v1")
    tmpl = get_prompt_template(prompt_version)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(str(model_dir))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    ds = load_dataset(cfg["dataset_name"], cfg["dataset_config"])[cfg.get("split", "test")]
    ds = _take_first(ds, cfg.get("max_examples"))

    gen_cfg = {
        "gen_max_new_tokens": int(cfg.get("gen_max_new_tokens", 24)),
        "do_sample": bool(cfg.get("do_sample", False)),
        "num_beams": int(cfg.get("num_beams", 1)),
    }

    gold_labels: List[List[str]] = []
    pred_labels: List[List[str]] = []

    unknown_total = 0
    parsed_total = 0
    abstain_cfg = cfg.get("abstain", {"enabled": False})

    predictions_jsonl = artifacts_dir / f"predictions_{cfg.get('split','test')}.jsonl"
    with predictions_jsonl.open("w", encoding="utf-8") as f:
        for ex in ds:
            text = (ex.get("text") or "").strip()
            prompt = tmpl.format(text)

            decoded = _generate_one(model, tokenizer, prompt, **gen_cfg)
            parsed: ParsedLabels = parse_generated_labels(decoded, DELIMITER, ontology)

            # gold ids -> names
            raw_ids = ex.get("labels", [])
            gold = []
            for idx in raw_ids:
                idx = int(idx)
                if 0 <= idx < len(ontology.labels):
                    gold.append(ontology.labels[idx])

            if bool(abstain_cfg.get("enabled", False)):
                max_unk = float(abstain_cfg.get("max_unknown_rate", 0.34))
                min_labels = int(abstain_cfg.get("min_labels", 1))
                unk_rate = (parsed.unknown_count / max(1, parsed.total_parsed))
                if len(parsed.labels) < min_labels or unk_rate > max_unk:
                    parsed = parsed.abstain(reason=f"abstain(min_labels={min_labels}, unk_rate={unk_rate:.2f})")

            gold_labels.append(gold)
            pred_labels.append(parsed.labels)

            unknown_total += parsed.unknown_count
            parsed_total += parsed.total_parsed

            f.write(json.dumps({
                "text": text,
                "gold": gold,
                "pred": parsed.labels,
                "decoded": decoded,
                "warnings": parsed.warnings,
                "unknown_count": parsed.unknown_count,
                "total_parsed": parsed.total_parsed,
            }, ensure_ascii=False) + "\n")

    metrics = compute_metrics(gold_labels, pred_labels, ontology.labels)
    unknown_rate = (unknown_total / max(1, parsed_total))

    golden_path = Path(__file__).with_name("golden_set.json")
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    golden_parsed: List[ParsedLabels] = []
    for ex in golden:
        decoded = _generate_one(model, tokenizer, tmpl.format(ex["text"]), **gen_cfg)
        golden_parsed.append(parse_generated_labels(decoded, DELIMITER, ontology))

    report = {
        "timestamp": int(time.time()),
        "model_dir": str(model_dir),
        "label_ontology_hash": ontology.hash(),
        "prompt_template_version": prompt_version,
        "split": cfg.get("split", "test"),
        "max_examples": cfg.get("max_examples"),
        "generation": gen_cfg,
        "unknown_rate": float(unknown_rate),
        "metrics": metrics.to_dict(),
        "golden_sanity": _sanity_check_golden(ontology.labels, golden_parsed),
        "predictions_path": str(predictions_jsonl),
    }

    out_path = artifacts_dir / f"metrics_{cfg.get('split','test')}.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    LOGGER.info("Wrote metrics: %s", out_path)
    LOGGER.info("Micro F1=%.4f Macro F1=%.4f UnknownRate=%.4f", metrics.micro_f1, metrics.macro_f1, unknown_rate)


if __name__ == "__main__":
    main()

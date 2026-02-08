from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    GPT2LMHeadModel,
    Trainer,
    TrainingArguments,
    set_seed,
)

from data.dataset import load_goemotions, make_lm_text_dataset
from data.ontology import save_ontology
from ops.logging import get_logger


LOGGER = get_logger(__name__)


@dataclass
class TrainConfig:
    run_name: str
    output_dir: str
    artifacts_dir: str

    model_name_or_path: str
    dataset_name: str
    dataset_config: str

    max_length: int
    train_max_examples: Optional[int]
    eval_max_examples: Optional[int]

    prompt_template_version: str
    seed: int
    training: Dict[str, Any]


def _load_config(path: str) -> TrainConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TrainConfig(**data)


def _set_repro(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _tokenize_dataset(tokenizer, ds: Dataset, max_length: int) -> Dataset:
    def _tok(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["lm_text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    tokenized = ds.map(
        _tok,
        batched=True,
        remove_columns=[c for c in ds.column_names if c not in ("lm_text", "target_csv")],
    )
    return tokenized


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    cfg = _load_config(args.config)
    _set_repro(cfg.seed)

    artifacts_dir = Path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_goemotions(cfg.dataset_name, cfg.dataset_config)
    ontology = loaded.ontology
    ontology_path = artifacts_dir / "label_ontology.json"
    save_ontology(ontology, ontology_path)

    meta = {
        "run_name": cfg.run_name,
        "model_name_or_path": cfg.model_name_or_path,
        "dataset_name": cfg.dataset_name,
        "dataset_config": cfg.dataset_config,
        "prompt_template_version": cfg.prompt_template_version,
        "label_ontology_path": str(ontology_path),
        "label_ontology_hash": ontology.hash(),
        "timestamp": int(time.time()),
    }
    (artifacts_dir / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    LOGGER.info("Loading tokenizer/model: %s", cfg.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(cfg.model_name_or_path)

    LOGGER.info("Preparing datasets...")
    train_ds = make_lm_text_dataset(
        loaded.ds["train"],
        ontology=ontology,
        template_version=cfg.prompt_template_version,
        max_examples=cfg.train_max_examples,
    )
    val_ds = make_lm_text_dataset(
        loaded.ds["validation"],
        ontology=ontology,
        template_version=cfg.prompt_template_version,
        max_examples=cfg.eval_max_examples,
    )

    train_tok = _tokenize_dataset(tokenizer, train_ds, cfg.max_length)
    val_tok = _tokenize_dataset(tokenizer, val_ds, cfg.max_length)

    def _add_labels(ex: Dict[str, Any]) -> Dict[str, Any]:
        input_ids = ex["input_ids"]
        labels = [tok if tok != tokenizer.pad_token_id else -100 for tok in input_ids]
        return {"labels": labels}

    train_tok = train_tok.map(_add_labels)
    val_tok = val_tok.map(_add_labels)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    use_fp16 = bool(cfg.training.get("fp16_if_gpu", False) and torch.cuda.is_available())
    use_bf16 = bool(cfg.training.get("bf16_if_gpu", False) and torch.cuda.is_available())
    if use_fp16 and use_bf16:
        LOGGER.warning("Both fp16 and bf16 requested; disabling bf16.")
        use_bf16 = False

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        run_name=cfg.run_name,
        num_train_epochs=float(cfg.training.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(cfg.training.get("per_device_train_batch_size", 4)),
        per_device_eval_batch_size=int(cfg.training.get("per_device_eval_batch_size", 4)),
        gradient_accumulation_steps=int(cfg.training.get("gradient_accumulation_steps", 1)),
        learning_rate=float(cfg.training.get("learning_rate", 5e-5)),
        warmup_ratio=float(cfg.training.get("warmup_ratio", 0.0)),
        weight_decay=float(cfg.training.get("weight_decay", 0.0)),
        logging_steps=int(cfg.training.get("logging_steps", 50)),
        evaluation_strategy=str(cfg.training.get("eval_strategy", "steps")),
        eval_steps=int(cfg.training.get("eval_steps", 500)),
        save_strategy=str(cfg.training.get("save_strategy", "steps")),
        save_steps=int(cfg.training.get("save_steps", 500)),
        save_total_limit=int(cfg.training.get("save_total_limit", 2)),
        fp16=use_fp16,
        bf16=use_bf16,
        max_grad_norm=float(cfg.training.get("max_grad_norm", 1.0)),
        dataloader_num_workers=int(cfg.training.get("dataloader_num_workers", 0)),
        report_to=str(cfg.training.get("report_to", "none")),
        remove_unused_columns=True,
        seed=int(cfg.seed),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    resume_ckpt = cfg.training.get("resume_from_checkpoint")
    LOGGER.info("Training...")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    LOGGER.info("Saving final model to: %s", cfg.output_dir)
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "label_ontology.json").write_text(ontology_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "metadata.json").write_text((artifacts_dir / "metadata.json").read_text(encoding="utf-8"), encoding="utf-8")

    LOGGER.info("Done.")


if __name__ == "__main__":
    main()

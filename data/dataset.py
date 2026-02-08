from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from datasets import Dataset, DatasetDict, load_dataset

from data.ontology import LabelOntology, canonicalize_labels, labels_to_csv, ontology_from_dataset_feature
from data.prompting import build_training_example


@dataclass(frozen=True)
class LoadedData:
    ds: DatasetDict
    ontology: LabelOntology


def load_goemotions(dataset_name: str, dataset_config: str) -> LoadedData:
    ds = load_dataset(dataset_name, dataset_config)
    if "train" not in ds or "validation" not in ds or "test" not in ds:
        raise ValueError(f"Unexpected splits in dataset: {list(ds.keys())}")
    if "labels" not in ds["train"].features:
        raise ValueError("Dataset missing expected 'labels' feature.")
    ontology = ontology_from_dataset_feature(ds["train"].features["labels"])
    return LoadedData(ds=ds, ontology=ontology)


def _take_first_n(dataset: Dataset, n: Optional[int]) -> Dataset:
    if n is None:
        return dataset
    n = int(n)
    if n <= 0:
        return dataset.select([])
    return dataset.select(range(min(n, len(dataset))))


def make_lm_text_dataset(
    ds: Dataset,
    ontology: LabelOntology,
    template_version: str,
    max_examples: Optional[int] = None,
) -> Dataset:
    ds = _take_first_n(ds, max_examples)

    def _map(ex: Dict) -> Dict:
        text = ex.get("text", "")
        raw_label_ids = ex.get("labels", [])
        raw_names = []
        for idx in raw_label_ids:
            if 0 <= int(idx) < len(ontology.labels):
                raw_names.append(ontology.labels[int(idx)])
        canon = canonicalize_labels(raw_names, ontology)
        target_csv = labels_to_csv(canon)
        lm_text = build_training_example(text=text, target_labels_csv=target_csv, template_version=template_version)
        return {"lm_text": lm_text, "target_csv": target_csv}

    return ds.map(_map, remove_columns=[c for c in ds.column_names if c not in ("text", "labels")])


def iter_text_and_gold_csv(ds: Dataset, ontology: LabelOntology) -> Iterable[Tuple[str, str]]:
    for ex in ds:
        text = ex.get("text", "")
        raw_label_ids = ex.get("labels", [])
        raw_names = []
        for idx in raw_label_ids:
            if 0 <= int(idx) < len(ontology.labels):
                raw_names.append(ontology.labels[int(idx)])
        canon = canonicalize_labels(raw_names, ontology)
        yield text, labels_to_csv(canon)

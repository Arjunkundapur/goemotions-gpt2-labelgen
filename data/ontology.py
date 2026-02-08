from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


@dataclass(frozen=True)
class LabelOntology:
    version: str
    labels: List[str]

    @property
    def label_set(self) -> set[str]:
        return set(self.labels)

    def to_dict(self) -> Dict:
        return {"version": self.version, "labels": self.labels, "hash": self.hash()}

    def hash(self) -> str:
        payload = json.dumps({"version": self.version, "labels": self.labels}, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def ontology_from_dataset_feature(label_feature) -> LabelOntology:
    """
    GoEmotions dataset has a 'labels' feature that is a Sequence(ClassLabel).
    We freeze the ClassLabel names as our canonical ontology.
    """
    if not hasattr(label_feature, "feature") or not hasattr(label_feature.feature, "names"):
        raise ValueError("Unexpected label feature structure; expected Sequence(ClassLabel) with .feature.names")
    names = list(label_feature.feature.names)
    if not names:
        raise ValueError("No label names found in dataset features.")
    return LabelOntology(version="go_emotions_raw_v1", labels=names)


def save_ontology(ontology: LabelOntology, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ontology.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def load_ontology(path: Path) -> LabelOntology:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "labels" not in data or "version" not in data:
        raise ValueError(f"Invalid ontology file: {path}")
    return LabelOntology(version=str(data["version"]), labels=list(data["labels"]))


def normalize_label(label: str) -> str:
    return (label or "").strip().lower().replace(" ", "_")


def canonicalize_labels(raw_labels: Sequence[str], ontology: LabelOntology) -> List[str]:
    canon = []
    allowed = {normalize_label(x): x for x in ontology.labels}
    for lb in raw_labels:
        key = normalize_label(lb)
        if key in allowed:
            canon.append(allowed[key])
    seen = set()
    out = []
    for x in canon:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def labels_to_csv(labels: Sequence[str]) -> str:
    return ", ".join([x.strip() for x in labels if x and x.strip()])

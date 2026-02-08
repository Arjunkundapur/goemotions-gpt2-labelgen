from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List

from data.ontology import LabelOntology, normalize_label


@dataclass(frozen=True)
class ParsedLabels:
    labels: List[str]
    warnings: List[str]
    unknown_count: int
    total_parsed: int
    raw_segment: str

    def abstain(self, reason: str) -> "ParsedLabels":
        return replace(self, labels=[], warnings=self.warnings + [f"abstained:{reason}"])


def _extract_after_delimiter(text: str, delimiter: str) -> str:
    if not text:
        return ""
    idx = text.rfind(delimiter)
    if idx < 0:
        return ""
    return text[idx + len(delimiter):].strip()


def parse_generated_labels(generated_text: str, delimiter: str, ontology: LabelOntology) -> ParsedLabels:
    warnings: List[str] = []
    segment = _extract_after_delimiter(generated_text or "", delimiter)
    if not segment:
        return ParsedLabels(labels=[], warnings=["empty_or_missing_delimiter"], unknown_count=0, total_parsed=0, raw_segment="")

    segment = segment.splitlines()[0].strip()
    parts = [p.strip() for p in segment.split(",")]
    parts = [p for p in parts if p]

    allowed_norm = {normalize_label(x): x for x in ontology.labels}
    labels: List[str] = []
    unknown_count = 0

    for p in parts:
        key = normalize_label(p)
        if key in allowed_norm:
            labels.append(allowed_norm[key])
        else:
            unknown_count += 1
            warnings.append(f"unknown_label:{p}")

    seen = set()
    uniq: List[str] = []
    for l in labels:
        if l not in seen:
            uniq.append(l)
            seen.add(l)

    return ParsedLabels(
        labels=uniq,
        warnings=warnings,
        unknown_count=unknown_count,
        total_parsed=len(parts),
        raw_segment=segment,
    )

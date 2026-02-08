from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import f1_score


@dataclass
class MultiLabelMetrics:
    micro_f1: float
    macro_f1: float
    per_label_f1: Dict[str, float]
    support_per_label: Dict[str, int]

    def to_dict(self) -> Dict:
        return {
            "micro_f1": self.micro_f1,
            "macro_f1": self.macro_f1,
            "per_label_f1": self.per_label_f1,
            "support_per_label": self.support_per_label,
        }


def _binarize(gold: List[List[str]], pred: List[List[str]], label_list: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    idx = {l: i for i, l in enumerate(label_list)}
    y_true = np.zeros((len(gold), len(label_list)), dtype=np.int32)
    y_pred = np.zeros((len(pred), len(label_list)), dtype=np.int32)
    for r, lbs in enumerate(gold):
        for l in lbs:
            if l in idx:
                y_true[r, idx[l]] = 1
    for r, lbs in enumerate(pred):
        for l in lbs:
            if l in idx:
                y_pred[r, idx[l]] = 1
    return y_true, y_pred


def compute_metrics(gold: List[List[str]], pred: List[List[str]], label_list: List[str]) -> MultiLabelMetrics:
    y_true, y_pred = _binarize(gold, pred, label_list)
    micro = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_label_f1 = {label_list[i]: float(per[i]) for i in range(len(label_list))}
    support = y_true.sum(axis=0).tolist()
    support_per_label = {label_list[i]: int(support[i]) for i in range(len(label_list))}
    return MultiLabelMetrics(micro_f1=micro, macro_f1=macro, per_label_f1=per_label_f1, support_per_label=support_per_label)

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def build_compute_metrics(task_name: str):
    task_name = task_name.lower()

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics = {"accuracy": float(accuracy_score(labels, preds))}
        if task_name in {"mrpc", "qqp"}:
            metrics["f1"] = float(f1_score(labels, preds))
            metrics["combined_score"] = (metrics["accuracy"] + metrics["f1"]) / 2.0
        return metrics

    return compute_metrics


def primary_metric_name(task_name: str) -> str:
    if task_name.lower() in {"mrpc", "qqp"}:
        return "combined_score"
    return "accuracy"

# Author: Haoqin Zhang
# Module: classification metrics

"""Classification metrics computed on numpy arrays."""

from __future__ import annotations

import numpy as np


def accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    return float((predictions == targets).mean())


def macro_f1(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    scores = []
    for class_idx in range(num_classes):
        tp = float(((predictions == class_idx) & (targets == class_idx)).sum())
        fp = float(((predictions == class_idx) & (targets != class_idx)).sum())
        fn = float(((predictions != class_idx) & (targets == class_idx)).sum())
        denom = 2.0 * tp + fp + fn
        if denom <= 0:
            scores.append(0.0)
            continue
        scores.append(2.0 * tp / denom)
    return float(np.mean(scores))


def confusion_matrix(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets, predictions):
        matrix[int(t), int(p)] += 1
    return matrix

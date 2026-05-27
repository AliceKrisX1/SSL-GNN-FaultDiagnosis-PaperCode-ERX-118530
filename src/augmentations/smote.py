# Author: Haoqin Zhang
# Module: smote oversampling

"""Synthetic minority oversampling adapted for time-series windows."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def smote_oversample(
    data: np.ndarray,
    labels: np.ndarray,
    samples_per_class: int,
    k_neighbors: int = 5,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng(0)
    flattened = data.reshape(data.shape[0], -1)
    synthetic_data = []
    synthetic_labels = []
    for class_idx in np.unique(labels):
        positions = np.where(labels == class_idx)[0]
        class_pool = flattened[positions]
        existing = class_pool.shape[0]
        needed = max(0, samples_per_class - existing)
        if needed == 0 or existing < 2:
            continue
        distances = np.linalg.norm(class_pool[:, None, :] - class_pool[None, :, :], axis=-1)
        np.fill_diagonal(distances, np.inf)
        neighbours = np.argsort(distances, axis=-1)[:, : max(1, min(k_neighbors, existing - 1))]
        for _ in range(needed):
            anchor = int(rng.integers(0, existing))
            neighbour = int(rng.choice(neighbours[anchor]))
            lam = float(rng.uniform(0.0, 1.0))
            synthetic = class_pool[anchor] + lam * (class_pool[neighbour] - class_pool[anchor])
            synthetic_data.append(synthetic.reshape(data.shape[1:]))
            synthetic_labels.append(class_idx)
    if not synthetic_data:
        return data, labels
    return (
        np.concatenate([data, np.stack(synthetic_data, axis=0)], axis=0),
        np.concatenate([labels, np.asarray(synthetic_labels, dtype=labels.dtype)], axis=0),
    )

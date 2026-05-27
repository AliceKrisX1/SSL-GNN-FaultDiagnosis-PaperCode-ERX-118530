# Author: Haoqin Zhang
# Module: torch datasets

"""Window-level and graph-sample dataset wrappers."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .node_construction import build_node_features


class BearingWindowDataset(Dataset):
    """Raw window dataset returning ``(window, label)`` pairs."""

    def __init__(self, data: np.ndarray, labels: np.ndarray) -> None:
        if data.ndim == 2:
            data = data[:, np.newaxis, :]
        self.data = data.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.data[index]), torch.tensor(self.labels[index], dtype=torch.long)


class GraphSampleDataset(Dataset):
    """Yields per-window node feature tensors and labels."""

    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        num_sub: int,
        sub_overlap: float,
        stft_window: int,
        stft_hop: int,
    ) -> None:
        if data.ndim == 2:
            data = data[:, np.newaxis, :]
        self.data = data.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.num_sub = num_sub
        self.sub_overlap = sub_overlap
        self.stft_window = stft_window
        self.stft_hop = stft_hop

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        window = self.data[index]
        node_input = build_node_features(
            window=window,
            num_sub=self.num_sub,
            sub_overlap=self.sub_overlap,
            stft_window=self.stft_window,
            stft_hop=self.stft_hop,
        )
        return (
            torch.from_numpy(node_input),
            torch.from_numpy(window),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def make_few_shot_indices(labels: np.ndarray, shots_per_class: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Sample ``shots_per_class`` labelled indices; remaining indices form the unlabelled split."""
    labelled = []
    unlabelled = []
    for class_index in np.unique(labels):
        positions = np.where(labels == class_index)[0]
        rng.shuffle(positions)
        labelled.extend(positions[:shots_per_class].tolist())
        unlabelled.extend(positions[shots_per_class:].tolist())
    return np.asarray(labelled, dtype=np.int64), np.asarray(unlabelled, dtype=np.int64)

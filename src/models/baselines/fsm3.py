# Author: Haoqin Zhang
# Module: fsm3 baseline

"""Few-shot metric meta-learning baseline with a prototype matching head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FSM3Network(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.embed = nn.Linear(128, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x).squeeze(-1)
        return F.normalize(self.embed(feats), dim=-1)


def compute_prototypes(support_embeddings: torch.Tensor, support_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    prototypes = torch.zeros(num_classes, support_embeddings.shape[-1], device=support_embeddings.device)
    counts = torch.zeros(num_classes, device=support_embeddings.device)
    for embedding, label in zip(support_embeddings, support_labels):
        prototypes[label] += embedding
        counts[label] += 1.0
    return prototypes / counts.clamp(min=1.0).unsqueeze(-1)


def prototype_logits(query_embeddings: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    return -torch.cdist(query_embeddings, prototypes)

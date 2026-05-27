# Author: Haoqin Zhang
# Module: fixmatch baseline

"""Backbone classifier compatible with the FixMatch semi-supervised algorithm."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixMatchClassifier(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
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
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).squeeze(-1))


def fixmatch_unlabelled_loss(
    logits_strong: torch.Tensor,
    logits_weak: torch.Tensor,
    confidence_threshold: float,
) -> torch.Tensor:
    with torch.no_grad():
        probs_weak = F.softmax(logits_weak, dim=-1)
        max_probs, pseudo_labels = probs_weak.max(dim=-1)
        mask = (max_probs >= confidence_threshold).float()
    loss = F.cross_entropy(logits_strong, pseudo_labels, reduction="none")
    return (loss * mask).mean()

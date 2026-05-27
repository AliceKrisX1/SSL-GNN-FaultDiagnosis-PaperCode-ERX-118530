# Author: Haoqin Zhang
# Module: mixmatch baseline

"""Backbone classifier compatible with the MixMatch semi-supervised algorithm."""

from __future__ import annotations

import torch
import torch.nn as nn


class MixMatchClassifier(nn.Module):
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


def sharpen(probabilities: torch.Tensor, temperature: float) -> torch.Tensor:
    sharpened = probabilities.pow(1.0 / max(temperature, 1e-6))
    return sharpened / sharpened.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def mixmatch_batch(
    labelled_inputs: torch.Tensor,
    labelled_targets: torch.Tensor,
    unlabelled_inputs: torch.Tensor,
    unlabelled_pseudo: torch.Tensor,
    alpha: float = 0.75,
) -> tuple:
    beta = torch.distributions.Beta(alpha, alpha).sample().item()
    lam = max(beta, 1.0 - beta)
    combined_x = torch.cat([labelled_inputs, unlabelled_inputs], dim=0)
    combined_y = torch.cat([labelled_targets, unlabelled_pseudo], dim=0)
    perm = torch.randperm(combined_x.size(0), device=combined_x.device)
    mixed_x = lam * combined_x + (1.0 - lam) * combined_x[perm]
    mixed_y = lam * combined_y + (1.0 - lam) * combined_y[perm]
    return mixed_x, mixed_y

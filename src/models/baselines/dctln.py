# Author: Haoqin Zhang
# Module: deep convolutional transfer learning baseline

"""Feature backbone with maximum mean discrepancy alignment branch."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def gaussian_kernel(source: torch.Tensor, target: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    diff = source.unsqueeze(1) - target.unsqueeze(0)
    distance = (diff ** 2).sum(dim=-1)
    return torch.exp(-distance / (2.0 * sigma ** 2 + 1e-8))


def mmd_loss(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    k_ss = gaussian_kernel(source, source).mean()
    k_tt = gaussian_kernel(target, target).mean()
    k_st = gaussian_kernel(source, target).mean()
    return k_ss + k_tt - 2.0 * k_st


class DCTLN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, feature_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.projector = nn.Linear(128, feature_dim)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x).squeeze(-1)
        return self.projector(feats)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.encode(x)
        return self.classifier(feats), feats

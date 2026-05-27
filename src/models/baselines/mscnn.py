# Author: Haoqin Zhang
# Module: multi-scale cnn baseline

"""Multi-scale 1D CNN branches concatenated for classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class _Branch(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MultiScaleCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.branch_small = _Branch(in_channels, 32, 3)
        self.branch_medium = _Branch(in_channels, 32, 7)
        self.branch_large = _Branch(in_channels, 32, 15)
        self.classifier = nn.Sequential(
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = torch.cat(
            [self.branch_small(x), self.branch_medium(x), self.branch_large(x)],
            dim=-1,
        )
        return self.classifier(feats)

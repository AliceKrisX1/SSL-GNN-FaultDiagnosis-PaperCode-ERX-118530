# Author: Haoqin Zhang
# Module: feature extractor

"""Stacked 1D convolutional encoder followed by an L2-normalised projection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureExtractor(nn.Module):
    """Three convolutional blocks plus a linear projection onto the unit hypersphere."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: Sequence[int] = (32, 64, 128),
        kernel_size: int = 7,
        output_dim: int = 128,
    ) -> None:
        super().__init__()
        layers = []
        prev = in_channels
        for channels in hidden_channels:
            layers.append(nn.Conv1d(prev, channels, kernel_size=kernel_size, padding=kernel_size // 2))
            layers.append(nn.BatchNorm1d(channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool1d(2))
            prev = channels
        self.conv = nn.Sequential(*layers)
        self.flatten = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(prev, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            batch, nodes, channels, length = x.shape
            x = x.reshape(batch * nodes, channels, length)
            features = self.proj(self.flatten(self.conv(x)).squeeze(-1))
            features = F.normalize(features, dim=-1)
            return features.reshape(batch, nodes, -1)
        features = self.proj(self.flatten(self.conv(x)).squeeze(-1))
        return F.normalize(features, dim=-1)

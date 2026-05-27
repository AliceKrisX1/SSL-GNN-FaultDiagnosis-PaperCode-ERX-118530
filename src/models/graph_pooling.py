# Author: Haoqin Zhang
# Module: graph pooling

"""Hierarchical pooling that concatenates mean and max readouts."""

from __future__ import annotations

import torch
import torch.nn as nn


class HierarchicalGraphPooling(nn.Module):
    def __init__(self, hidden_dim: int, projected_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_dim * 2, projected_dim)

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        mean_pool = node_features.mean(dim=-2)
        max_pool = node_features.max(dim=-2).values
        merged = torch.cat([mean_pool, max_pool], dim=-1)
        return self.projection(merged)

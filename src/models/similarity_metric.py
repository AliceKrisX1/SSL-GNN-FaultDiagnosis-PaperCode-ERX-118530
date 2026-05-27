# Author: Haoqin Zhang
# Module: bilinear similarity

"""Bilinear cosine similarity used by the adaptive graph structure learner."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BilinearSimilarity(nn.Module):
    """Cosine similarity of nodes after a learnable linear projection W_phi."""

    def __init__(self, input_dim: int, projection_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_dim, projection_dim, bias=False)

    def forward(self, node_features: torch.Tensor) -> torch.Tensor:
        projected = self.projection(node_features)
        normalised = F.normalize(projected, dim=-1)
        similarity = torch.matmul(normalised, normalised.transpose(-1, -2))
        return similarity

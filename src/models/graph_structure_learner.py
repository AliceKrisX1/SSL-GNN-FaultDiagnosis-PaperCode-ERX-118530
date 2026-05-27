# Author: Haoqin Zhang
# Module: adaptive graph structure learner

"""Differentiable graph construction with sparsity and smoothness terms."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .similarity_metric import BilinearSimilarity


class AdaptiveGraphLearner(nn.Module):
    """Row-wise softmax of bilinear similarity, symmetrised into a soft adjacency matrix."""

    def __init__(self, input_dim: int, projection_dim: int, temperature: float = 0.3) -> None:
        super().__init__()
        self.similarity = BilinearSimilarity(input_dim=input_dim, projection_dim=projection_dim)
        self.temperature = nn.Parameter(torch.tensor(float(temperature)), requires_grad=False)

    def forward(self, node_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.similarity(node_features) / self.temperature.clamp(min=1e-3)
        adjacency = F.softmax(scores, dim=-1)
        adjacency = 0.5 * (adjacency + adjacency.transpose(-1, -2))
        sparsity = self._off_diagonal_l1(adjacency)
        return adjacency, sparsity

    @staticmethod
    def _off_diagonal_l1(adjacency: torch.Tensor) -> torch.Tensor:
        num_nodes = adjacency.shape[-1]
        mask = 1.0 - torch.eye(num_nodes, device=adjacency.device, dtype=adjacency.dtype)
        return (adjacency.abs() * mask).sum(dim=(-1, -2)).mean()


def laplacian_smoothness(node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    degree = adjacency.sum(dim=-1)
    laplacian = torch.diag_embed(degree) - adjacency
    smoothness = torch.matmul(node_features.transpose(-1, -2), torch.matmul(laplacian, node_features))
    return smoothness.diagonal(dim1=-2, dim2=-1).sum(dim=-1).mean()


def fixed_knn_graph(node_features: torch.Tensor, k: int = 4) -> torch.Tensor:
    distances = torch.cdist(node_features, node_features)
    topk = distances.topk(k + 1, largest=False, dim=-1).indices
    adjacency = torch.zeros_like(distances)
    src = torch.arange(node_features.shape[-2], device=node_features.device)
    for batch_idx in range(node_features.shape[0]):
        adjacency[batch_idx, src.unsqueeze(-1).expand_as(topk[batch_idx]), topk[batch_idx]] = 1.0
    adjacency = 0.5 * (adjacency + adjacency.transpose(-1, -2))
    return adjacency

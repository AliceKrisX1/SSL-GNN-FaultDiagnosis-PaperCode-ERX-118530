# Author: Haoqin Zhang
# Module: graph convolution

"""Kipf and Welling style graph convolutional layers with self-loops."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
    num_nodes = adjacency.shape[-1]
    identity = torch.eye(num_nodes, device=adjacency.device, dtype=adjacency.dtype)
    augmented = adjacency + identity
    degree = augmented.sum(dim=-1)
    d_inv_sqrt = torch.pow(degree.clamp(min=1e-8), -0.5)
    d_mat = torch.diag_embed(d_inv_sqrt)
    return torch.matmul(torch.matmul(d_mat, augmented), d_mat)


class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_features: torch.Tensor, adjacency_norm: torch.Tensor) -> torch.Tensor:
        message = torch.matmul(adjacency_norm, node_features)
        return self.dropout(F.relu(self.linear(message)))


class GCNStack(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        layers = []
        prev = in_dim
        for _ in range(num_layers):
            layers.append(GraphConvolution(prev, hidden_dim, dropout=dropout))
            prev = hidden_dim
        self.layers = nn.ModuleList(layers)

    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        adjacency_norm = normalize_adjacency(adjacency)
        out = node_features
        for layer in self.layers:
            out = layer(out, adjacency_norm)
        return out

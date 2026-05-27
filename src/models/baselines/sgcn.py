# Author: Haoqin Zhang
# Module: simple gcn baseline

"""GCN baseline operating on a fixed similarity graph of node embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..graph_convolution import GCNStack
from ..graph_structure_learner import fixed_knn_graph


class SGCN(nn.Module):
    def __init__(self, in_channels: int, num_nodes: int, num_classes: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.node_proj = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.gcn = GCNStack(in_dim=32, hidden_dim=hidden_dim, num_layers=2)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        chunk = length // self.num_nodes
        nodes = []
        for n in range(self.num_nodes):
            seg = x[..., n * chunk : (n + 1) * chunk]
            feat = self.node_proj(seg).squeeze(-1)
            nodes.append(feat)
        node_features = torch.stack(nodes, dim=1)
        adjacency = fixed_knn_graph(node_features, k=min(3, self.num_nodes - 1))
        propagated = self.gcn(node_features, adjacency)
        pooled = propagated.mean(dim=1)
        return self.classifier(pooled)

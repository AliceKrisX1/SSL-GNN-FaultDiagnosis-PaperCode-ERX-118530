# Author: Haoqin Zhang
# Module: multi-receptive-field gcn baseline

"""Multi-receptive-field GCN that aggregates k-step propagations of a fixed graph."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..graph_convolution import normalize_adjacency
from ..graph_structure_learner import fixed_knn_graph


class MRFGCN(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_nodes: int,
        node_dim: int,
        num_classes: int,
        hops: Sequence[int] = (1, 2, 3),
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(node_dim),
        )
        self.hops = list(hops)
        self.hop_proj = nn.ModuleList([nn.Linear(node_dim * 32, hidden_dim) for _ in self.hops])
        self.classifier = nn.Linear(hidden_dim * len(self.hops), num_classes)
        self.num_nodes = num_nodes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        chunk = x.shape[-1] // self.num_nodes
        node_segments = x[..., : self.num_nodes * chunk].reshape(batch, x.shape[1], self.num_nodes, chunk)
        node_features = []
        for n in range(self.num_nodes):
            seg = node_segments[:, :, n, :]
            feat = self.node_encoder(seg)
            node_features.append(feat.flatten(1))
        nodes = torch.stack(node_features, dim=1)
        adjacency = fixed_knn_graph(nodes, k=min(3, self.num_nodes - 1))
        adjacency_norm = normalize_adjacency(adjacency)
        hop_features = []
        power = nodes
        for idx, hop in enumerate(self.hops):
            target = nodes
            for _ in range(hop):
                target = torch.matmul(adjacency_norm, target)
            pooled = target.mean(dim=1)
            hop_features.append(F.relu(self.hop_proj[idx](pooled)))
        merged = torch.cat(hop_features, dim=-1)
        return self.classifier(merged)

# Author: Haoqin Zhang
# Module: ssl gnn framework

"""End-to-end framework combining feature extraction, graph learning, GCN and classifier."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .feature_extractor import FeatureExtractor
from .graph_structure_learner import AdaptiveGraphLearner, laplacian_smoothness, fixed_knn_graph
from .graph_convolution import GCNStack
from .graph_pooling import HierarchicalGraphPooling
from .classifier_head import ClassifierHead


@dataclass
class FrameworkOutputs:
    logits: torch.Tensor
    adjacency: torch.Tensor
    sparsity_term: torch.Tensor
    laplacian_term: torch.Tensor
    pooled: torch.Tensor


class SemiSupervisedGNNFramework(nn.Module):
    def __init__(
        self,
        in_channels: int,
        node_feature_channels: int,
        node_freq_bins: int,
        hidden_dim: int = 128,
        projection_dim: int = 128,
        num_gcn_layers: int = 3,
        gcn_dropout: float = 0.2,
        graph_temperature: float = 0.3,
        num_classes: int = 10,
        use_adaptive_graph: bool = True,
    ) -> None:
        super().__init__()
        self.feature_extractor = FeatureExtractor(
            in_channels=node_feature_channels,
            output_dim=hidden_dim,
        )
        self.use_adaptive_graph = use_adaptive_graph
        self.graph_learner = AdaptiveGraphLearner(
            input_dim=hidden_dim,
            projection_dim=projection_dim,
            temperature=graph_temperature,
        )
        self.gcn = GCNStack(in_dim=hidden_dim, hidden_dim=hidden_dim, num_layers=num_gcn_layers, dropout=gcn_dropout)
        self.pooling = HierarchicalGraphPooling(hidden_dim=hidden_dim, projected_dim=hidden_dim)
        self.classifier = ClassifierHead(input_dim=hidden_dim, num_classes=num_classes)
        self.in_channels = in_channels
        self.node_feature_channels = node_feature_channels
        self.node_freq_bins = node_freq_bins
        self.hidden_dim = hidden_dim

    def encode_nodes(self, node_input: torch.Tensor) -> torch.Tensor:
        # node_input: (batch, num_nodes, channels, freq, frames)
        batch, num_nodes, channels, freq, frames = node_input.shape
        flat = node_input.reshape(batch * num_nodes, channels, freq * frames)
        features = self.feature_extractor(flat)
        return features.reshape(batch, num_nodes, -1)

    def forward(
        self,
        node_input: torch.Tensor,
        precomputed_adjacency: Optional[torch.Tensor] = None,
    ) -> FrameworkOutputs:
        node_features = self.encode_nodes(node_input)
        if precomputed_adjacency is not None:
            adjacency = precomputed_adjacency
            sparsity = torch.tensor(0.0, device=node_features.device)
        elif self.use_adaptive_graph:
            adjacency, sparsity = self.graph_learner(node_features)
        else:
            adjacency = fixed_knn_graph(node_features, k=min(4, node_features.shape[-2] - 1))
            sparsity = torch.tensor(0.0, device=node_features.device)
        laplacian_term = laplacian_smoothness(node_features, adjacency)
        propagated = self.gcn(node_features, adjacency)
        pooled = self.pooling(propagated)
        logits = self.classifier(pooled)
        return FrameworkOutputs(
            logits=logits,
            adjacency=adjacency,
            sparsity_term=sparsity,
            laplacian_term=laplacian_term,
            pooled=pooled,
        )

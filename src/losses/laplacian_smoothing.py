# Author: Haoqin Zhang
# Module: laplacian smoothing penalty

"""Trace formulation of the graph Laplacian smoothness term."""

from __future__ import annotations

import torch


def laplacian_penalty(node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
    degree = adjacency.sum(dim=-1)
    laplacian = torch.diag_embed(degree) - adjacency
    quad = torch.matmul(node_features.transpose(-1, -2), torch.matmul(laplacian, node_features))
    return quad.diagonal(dim1=-2, dim2=-1).sum(dim=-1).mean()

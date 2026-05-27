# Author: Haoqin Zhang
# Module: sparsity penalty

"""L1 sparsity penalty on the off-diagonal edges of a soft adjacency matrix."""

from __future__ import annotations

import torch


def sparsity_penalty(adjacency: torch.Tensor) -> torch.Tensor:
    num_nodes = adjacency.shape[-1]
    mask = 1.0 - torch.eye(num_nodes, device=adjacency.device, dtype=adjacency.dtype)
    return (adjacency.abs() * mask).sum(dim=(-1, -2)).mean()

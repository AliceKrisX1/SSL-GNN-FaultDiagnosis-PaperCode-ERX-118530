# Author: Haoqin Zhang
# Module: graph view augmentation

"""Weak and strong augmentation views applied at the graph level."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class WeakAugConfig:
    feature_noise_std: float = 0.01
    edge_jitter_std: float = 0.01


@dataclass
class StrongAugConfig:
    feature_mask_prob: float = 0.2
    edge_perturb_std: float = 0.05
    time_shift_max: int = 32
    amplitude_min: float = 0.8
    amplitude_max: float = 1.2


def weak_view(node_features: torch.Tensor, adjacency: torch.Tensor, cfg: WeakAugConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    noise = torch.randn_like(node_features) * cfg.feature_noise_std
    edge_noise = torch.randn_like(adjacency) * cfg.edge_jitter_std
    perturbed_adj = (adjacency + edge_noise).clamp(min=0.0)
    return node_features + noise, perturbed_adj


def strong_view(
    node_features: torch.Tensor,
    adjacency: torch.Tensor,
    raw_window: torch.Tensor,
    cfg: StrongAugConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = (torch.rand_like(node_features) > cfg.feature_mask_prob).float()
    masked_features = node_features * mask
    edge_noise = torch.randn_like(adjacency) * cfg.edge_perturb_std
    perturbed_adj = (adjacency + edge_noise).clamp(min=0.0)
    shift = int(torch.randint(-cfg.time_shift_max, cfg.time_shift_max + 1, (1,)).item())
    amplitude = float(torch.empty(1).uniform_(cfg.amplitude_min, cfg.amplitude_max).item())
    shifted = torch.roll(raw_window, shifts=shift, dims=-1) * amplitude
    return masked_features, perturbed_adj, shifted

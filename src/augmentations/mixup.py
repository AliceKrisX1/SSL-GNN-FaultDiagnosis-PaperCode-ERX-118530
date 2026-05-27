# Author: Haoqin Zhang
# Module: mixup augmentation

"""Mixup interpolation for inputs and one-hot labels."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def mixup_signals(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    one_hot = torch.zeros(targets.shape[0], num_classes, device=inputs.device)
    one_hot.scatter_(1, targets.view(-1, 1), 1.0)
    perm = torch.randperm(inputs.shape[0], device=inputs.device)
    mixed_inputs = lam * inputs + (1.0 - lam) * inputs[perm]
    mixed_targets = lam * one_hot + (1.0 - lam) * one_hot[perm]
    return mixed_inputs, mixed_targets

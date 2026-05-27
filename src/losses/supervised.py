# Author: Haoqin Zhang
# Module: supervised loss

"""Standard supervised cross-entropy loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def supervised_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)

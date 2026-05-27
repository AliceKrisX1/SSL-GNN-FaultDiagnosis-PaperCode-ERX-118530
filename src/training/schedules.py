# Author: Haoqin Zhang
# Module: schedules

"""Learning rate and unsupervised weight scheduling helpers."""

from __future__ import annotations

import math

import torch


def linear_warmup(epoch: int, warmup_epochs: int, target: float = 1.0) -> float:
    if warmup_epochs <= 0:
        return target
    return float(min(epoch + 1, warmup_epochs) / warmup_epochs) * target


def cosine_annealing_lr(optimizer: torch.optim.Optimizer, total_epochs: int) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

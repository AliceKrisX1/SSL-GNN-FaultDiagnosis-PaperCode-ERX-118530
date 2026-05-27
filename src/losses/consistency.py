# Author: Haoqin Zhang
# Module: consistency loss

"""Confidence-filtered consistency loss between weak and strong views."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def consistency_loss(
    logits_weak: torch.Tensor,
    logits_strong: torch.Tensor,
    confidence_threshold: float,
) -> torch.Tensor:
    with torch.no_grad():
        weak_probs = F.softmax(logits_weak, dim=-1)
        max_probs, pseudo_labels = weak_probs.max(dim=-1)
        mask = (max_probs >= confidence_threshold).float()
    per_sample = F.cross_entropy(logits_strong, pseudo_labels, reduction="none")
    if mask.sum() < 1e-6:
        return per_sample.mean() * 0.0
    return (per_sample * mask).sum() / mask.sum().clamp(min=1.0)

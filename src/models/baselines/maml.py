# Author: Haoqin Zhang
# Module: maml network

"""Lightweight backbone used by the model-agnostic meta-learning baseline."""

from __future__ import annotations

from typing import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAMLNetwork(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, hidden: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm1d(hidden)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.max_pool1d(h, 2)
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.max_pool1d(h, 2)
        h = F.relu(self.bn3(self.conv3(h)))
        h = self.pool(h).squeeze(-1)
        return self.classifier(h)

    def functional_forward(self, x: torch.Tensor, weights: "OrderedDict[str, torch.Tensor]") -> torch.Tensor:
        h = F.conv1d(x, weights["conv1.weight"], weights["conv1.bias"], padding=2)
        h = F.batch_norm(h, None, None, weights["bn1.weight"], weights["bn1.bias"], training=True)
        h = F.relu(h)
        h = F.max_pool1d(h, 2)
        h = F.conv1d(h, weights["conv2.weight"], weights["conv2.bias"], padding=2)
        h = F.batch_norm(h, None, None, weights["bn2.weight"], weights["bn2.bias"], training=True)
        h = F.relu(h)
        h = F.max_pool1d(h, 2)
        h = F.conv1d(h, weights["conv3.weight"], weights["conv3.bias"], padding=2)
        h = F.batch_norm(h, None, None, weights["bn3.weight"], weights["bn3.bias"], training=True)
        h = F.relu(h)
        h = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
        return F.linear(h, weights["classifier.weight"], weights["classifier.bias"])

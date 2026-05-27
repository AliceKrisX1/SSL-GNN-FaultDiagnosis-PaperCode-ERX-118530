# Author: Haoqin Zhang
# Module: meta trainer

"""Episodic meta-learning trainer used by MAML and FSM3."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MetaTrainConfig:
    inner_steps: int = 5
    inner_lr: float = 0.01
    meta_lr: float = 1e-3
    episodes: int = 1000
    way: int = 5
    shot: int = 5
    query: int = 10


def _sample_episode(
    data: torch.Tensor,
    labels: torch.Tensor,
    way: int,
    shot: int,
    query: int,
    rng: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    classes = torch.unique(labels)
    indices = torch.randperm(classes.numel(), generator=rng)[:way]
    chosen = classes[indices]
    s_x, s_y, q_x, q_y = [], [], [], []
    for relabel, class_id in enumerate(chosen):
        positions = torch.nonzero(labels == class_id, as_tuple=False).squeeze(-1)
        permuted = positions[torch.randperm(positions.numel(), generator=rng)]
        support = permuted[:shot]
        query_pos = permuted[shot : shot + query]
        s_x.append(data[support])
        s_y.append(torch.full((support.numel(),), relabel, dtype=torch.long))
        q_x.append(data[query_pos])
        q_y.append(torch.full((query_pos.numel(),), relabel, dtype=torch.long))
    return (
        torch.cat(s_x, dim=0),
        torch.cat(s_y, dim=0),
        torch.cat(q_x, dim=0),
        torch.cat(q_y, dim=0),
    )


class MetaTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        config: MetaTrainConfig,
        logger: Optional[logging.Logger] = None,
        episode_loss: Optional[Callable[..., torch.Tensor]] = None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.meta_optimizer = torch.optim.Adam(self.model.parameters(), lr=config.meta_lr)
        self.logger = logger or logging.getLogger(__name__)
        self.episode_loss = episode_loss

    def _inner_loop(
        self,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
    ) -> "OrderedDict[str, torch.Tensor]":
        weights = OrderedDict(self.model.named_parameters())
        fast_weights = OrderedDict((name, value.clone()) for name, value in weights.items())
        for _ in range(self.config.inner_steps):
            logits = self.model.functional_forward(support_x, fast_weights)
            loss = F.cross_entropy(logits, support_y)
            grads = torch.autograd.grad(loss, fast_weights.values(), create_graph=True)
            fast_weights = OrderedDict(
                (name, param - self.config.inner_lr * grad)
                for (name, param), grad in zip(fast_weights.items(), grads)
            )
        return fast_weights

    def fit(self, data: torch.Tensor, labels: torch.Tensor) -> None:
        data = data.to(self.device)
        labels = labels.to(self.device)
        rng = torch.Generator(device=labels.device)
        rng.manual_seed(0)
        for episode in range(self.config.episodes):
            s_x, s_y, q_x, q_y = _sample_episode(
                data=data,
                labels=labels,
                way=self.config.way,
                shot=self.config.shot,
                query=self.config.query,
                rng=rng,
            )
            s_x = s_x.to(self.device)
            s_y = s_y.to(self.device)
            q_x = q_x.to(self.device)
            q_y = q_y.to(self.device)
            if hasattr(self.model, "functional_forward"):
                fast_weights = self._inner_loop(s_x, s_y)
                logits = self.model.functional_forward(q_x, fast_weights)
                loss = F.cross_entropy(logits, q_y)
            elif self.episode_loss is not None:
                loss = self.episode_loss(self.model, s_x, s_y, q_x, q_y)
            else:
                raise RuntimeError("model lacks functional_forward and no episode_loss provided")
            self.meta_optimizer.zero_grad()
            loss.backward()
            self.meta_optimizer.step()
            if episode % 100 == 0:
                self.logger.info("meta episode %d loss %.6f", episode, float(loss.detach().cpu()))

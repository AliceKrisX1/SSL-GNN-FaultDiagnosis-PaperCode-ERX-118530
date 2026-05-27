# Author: Haoqin Zhang
# Module: base trainer

"""Base trainer class with cosine annealing schedule and basic epoch loop."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .schedules import cosine_annealing_lr


@dataclass
class TrainState:
    epoch: int = 0
    best_metric: float = float("-inf")
    last_loss: float = 0.0


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        total_epochs: int = 200,
        logger: Optional[logging.Logger] = None,
        loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.total_epochs = total_epochs
        self.scheduler = cosine_annealing_lr(optimizer, total_epochs)
        self.logger = logger or logging.getLogger(__name__)
        self.state = TrainState()
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        running = 0.0
        count = 0
        for batch in loader:
            inputs, targets = batch[0].to(self.device), batch[-1].to(self.device)
            logits = self.model(inputs)
            loss = self.loss_fn(logits, targets)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            running += float(loss.detach().cpu()) * inputs.size(0)
            count += inputs.size(0)
        return running / max(count, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        correct = 0
        total = 0
        for batch in loader:
            inputs, targets = batch[0].to(self.device), batch[-1].to(self.device)
            logits = self.model(inputs)
            preds = logits.argmax(dim=-1)
            correct += int((preds == targets).sum().item())
            total += targets.numel()
        return correct / max(total, 1)

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> TrainState:
        for epoch in range(self.total_epochs):
            self.state.epoch = epoch
            loss = self.train_epoch(train_loader)
            self.scheduler.step()
            self.state.last_loss = loss
            if val_loader is not None:
                metric = self.evaluate(val_loader)
                if metric > self.state.best_metric:
                    self.state.best_metric = metric
            self.logger.info("epoch %d loss %.6f", epoch, loss)
        return self.state

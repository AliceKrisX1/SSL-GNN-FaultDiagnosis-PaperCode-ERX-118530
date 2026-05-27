# Author: Haoqin Zhang
# Module: ssl trainer

"""Semi-supervised trainer for the graph framework."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.graph_augmentation import StrongAugConfig, WeakAugConfig
from ..losses import consistency_loss, supervised_cross_entropy
from .schedules import cosine_annealing_lr, linear_warmup


@dataclass
class SSLTrainConfig:
    lambda_u: float = 1.0
    lambda_sparsity: float = 1e-3
    lambda_laplacian: float = 5e-4
    confidence_threshold: float = 0.95
    warmup_epochs: int = 30
    total_epochs: int = 200


class SSLGraphTrainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        config: SSLTrainConfig,
        logger: Optional[logging.Logger] = None,
        weak_cfg: Optional[WeakAugConfig] = None,
        strong_cfg: Optional[StrongAugConfig] = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.config = config
        self.scheduler = cosine_annealing_lr(optimizer, config.total_epochs)
        self.logger = logger or logging.getLogger(__name__)
        self.weak_cfg = weak_cfg or WeakAugConfig()
        self.strong_cfg = strong_cfg or StrongAugConfig()

    def _unsupervised_step(
        self,
        node_input: torch.Tensor,
        raw_window: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weak_noise = torch.randn_like(node_input) * self.weak_cfg.feature_noise_std
        weak_input = node_input + weak_noise
        mask = (torch.rand_like(node_input) > self.strong_cfg.feature_mask_prob).float()
        strong_input = node_input * mask
        outputs_weak = self.model(weak_input)
        outputs_strong = self.model(strong_input)
        loss_con = consistency_loss(outputs_weak.logits, outputs_strong.logits, self.config.confidence_threshold)
        return loss_con, outputs_weak.adjacency, outputs_strong.adjacency

    def train_epoch(
        self,
        labelled_loader: DataLoader,
        unlabelled_loader: DataLoader,
        epoch: int,
    ) -> float:
        self.model.train()
        unlabelled_iter = iter(unlabelled_loader)
        warmup = linear_warmup(epoch, self.config.warmup_epochs, target=self.config.lambda_u)
        running = 0.0
        count = 0
        for batch in labelled_loader:
            node_input, raw_window, targets = batch
            node_input = node_input.to(self.device)
            raw_window = raw_window.to(self.device)
            targets = targets.to(self.device)
            try:
                u_node_input, u_raw_window, _ = next(unlabelled_iter)
            except StopIteration:
                unlabelled_iter = iter(unlabelled_loader)
                u_node_input, u_raw_window, _ = next(unlabelled_iter)
            u_node_input = u_node_input.to(self.device)
            u_raw_window = u_raw_window.to(self.device)

            outputs_sup = self.model(node_input)
            loss_sup = supervised_cross_entropy(outputs_sup.logits, targets)
            loss_con, _, _ = self._unsupervised_step(u_node_input, u_raw_window)
            sparsity = outputs_sup.sparsity_term
            laplacian = outputs_sup.laplacian_term

            total = (
                loss_sup
                + warmup * loss_con
                + self.config.lambda_sparsity * sparsity
                + self.config.lambda_laplacian * laplacian
            )
            self.optimizer.zero_grad()
            total.backward()
            self.optimizer.step()
            running += float(total.detach().cpu()) * targets.size(0)
            count += targets.size(0)
        self.scheduler.step()
        return running / max(count, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        correct = 0
        total = 0
        for batch in loader:
            node_input, _, targets = batch
            node_input = node_input.to(self.device)
            targets = targets.to(self.device)
            outputs = self.model(node_input)
            preds = outputs.logits.argmax(dim=-1)
            correct += int((preds == targets).sum().item())
            total += targets.numel()
        return correct / max(total, 1)

    def fit(
        self,
        labelled_loader: DataLoader,
        unlabelled_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> float:
        best = 0.0
        for epoch in range(self.config.total_epochs):
            loss = self.train_epoch(labelled_loader, unlabelled_loader, epoch)
            self.logger.info("epoch %d loss %.6f", epoch, loss)
            if val_loader is not None:
                metric = self.evaluate(val_loader)
                if metric > best:
                    best = metric
        return best

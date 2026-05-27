# Author: Haoqin Zhang
# Module: diffusion trainer

"""Training routine for the class-conditional denoising diffusion model."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader

from ..losses import diffusion_mse_loss
from ..models import ConditionalDDPM


@dataclass
class DiffusionTrainConfig:
    total_epochs: int = 200
    learning_rate: float = 1e-4
    weight_decay: float = 0.0


class DiffusionTrainer:
    def __init__(
        self,
        ddpm: ConditionalDDPM,
        device: torch.device,
        config: DiffusionTrainConfig,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.ddpm = ddpm.to(device)
        self.device = device
        self.config = config
        self.optimizer = torch.optim.Adam(
            self.ddpm.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.logger = logger or logging.getLogger(__name__)

    def train_epoch(self, loader: DataLoader) -> float:
        self.ddpm.train()
        running = 0.0
        count = 0
        for batch in loader:
            inputs, targets = batch[0].to(self.device), batch[-1].to(self.device)
            predicted_noise, target_noise = self.ddpm(inputs, targets)
            loss = diffusion_mse_loss(predicted_noise, target_noise)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            running += float(loss.detach().cpu()) * inputs.size(0)
            count += inputs.size(0)
        return running / max(count, 1)

    def fit(self, loader: DataLoader) -> None:
        for epoch in range(self.config.total_epochs):
            loss = self.train_epoch(loader)
            self.logger.info("diffusion epoch %d loss %.6f", epoch, loss)

    @torch.no_grad()
    def sample(self, labels: torch.Tensor, length: int, channels: int) -> torch.Tensor:
        return self.ddpm.sample(
            num_samples=labels.shape[0],
            length=length,
            channels=channels,
            y=labels.to(self.device),
            device=self.device,
        )

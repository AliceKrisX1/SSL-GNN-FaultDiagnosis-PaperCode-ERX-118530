# Author: Haoqin Zhang
# Module: conditional gan augmentation

"""Class-conditional 1D GAN used as one of the augmentation baselines."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class _Generator(nn.Module):
    def __init__(self, latent_dim: int, num_classes: int, out_channels: int, out_length: int) -> None:
        super().__init__()
        self.label_embed = nn.Embedding(num_classes, latent_dim)
        self.project = nn.Linear(latent_dim, 64 * (out_length // 8))
        self.out_length = out_length
        self.net = nn.Sequential(
            nn.ConvTranspose1d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        embedded = self.label_embed(y)
        merged = z * embedded
        projected = self.project(merged).view(z.size(0), 64, self.out_length // 8)
        return self.net(projected)


class _Discriminator(nn.Module):
    def __init__(self, num_classes: int, in_channels: int) -> None:
        super().__init__()
        self.label_embed = nn.Embedding(num_classes, in_channels)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels * 2, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        embedded = self.label_embed(y).unsqueeze(-1).expand(-1, -1, x.size(-1))
        merged = torch.cat([x, embedded], dim=1)
        feats = self.net(merged).squeeze(-1)
        return self.classifier(feats)


class ConditionalGAN1D(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int,
        signal_length: int,
        latent_dim: int = 64,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.generator = _Generator(latent_dim, num_classes, in_channels, signal_length)
        self.discriminator = _Discriminator(num_classes, in_channels)

    def generate(self, num_samples: int, labels: torch.Tensor, device: torch.device) -> torch.Tensor:
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.generator(z, labels)

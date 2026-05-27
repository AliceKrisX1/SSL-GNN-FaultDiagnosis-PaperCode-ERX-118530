# Author: Haoqin Zhang
# Module: conditional diffusion generator

"""Class-conditional DDPM with a 1D U-Net denoising backbone."""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_or_linear_betas(timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.embed_proj = nn.Linear(embed_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.embed_proj(embed).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class DiffusionUNet1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        unet_channels: Sequence[int] = (64, 128, 256),
        time_embed_dim: int = 128,
        class_embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.class_embed = nn.Embedding(num_classes, class_embed_dim)
        cond_dim = time_embed_dim + class_embed_dim
        self.input_conv = nn.Conv1d(in_channels, unet_channels[0], kernel_size=3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev = unet_channels[0]
        for ch in unet_channels:
            self.down_blocks.append(ResidualBlock1D(prev, ch, cond_dim))
            self.downsamples.append(nn.Conv1d(ch, ch, kernel_size=4, stride=2, padding=1))
            prev = ch
        self.middle = ResidualBlock1D(prev, prev, cond_dim)
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for ch in reversed(unet_channels):
            self.upsamples.append(nn.ConvTranspose1d(prev, ch, kernel_size=4, stride=2, padding=1))
            self.up_blocks.append(ResidualBlock1D(ch * 2, ch, cond_dim))
            prev = ch
        self.output_conv = nn.Conv1d(prev, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        c_emb = self.class_embed(y)
        cond = torch.cat([t_emb, c_emb], dim=-1)
        h = self.input_conv(x)
        skips = []
        for block, down in zip(self.down_blocks, self.downsamples):
            h = block(h, cond)
            skips.append(h)
            h = down(h)
        h = self.middle(h, cond)
        for block, up, skip in zip(self.up_blocks, self.upsamples, reversed(skips)):
            h = up(h)
            if h.shape[-1] != skip.shape[-1]:
                diff = skip.shape[-1] - h.shape[-1]
                if diff > 0:
                    h = F.pad(h, (0, diff))
                else:
                    h = h[..., : skip.shape[-1]]
            h = torch.cat([h, skip], dim=1)
            h = block(h, cond)
        return self.output_conv(h)


class ConditionalDDPM(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        unet_channels: Sequence[int] = (64, 128, 256),
        time_embed_dim: int = 128,
        class_embed_dim: int = 64,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        betas = cosine_or_linear_betas(timesteps, beta_start, beta_end)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))
        self.network = DiffusionUNet1D(
            in_channels=in_channels,
            num_classes=num_classes,
            unet_channels=unet_channels,
            time_embed_dim=time_embed_dim,
            class_embed_dim=class_embed_dim,
        )

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        coef1 = self.sqrt_alpha_bar.gather(0, t).reshape(-1, 1, 1)
        coef2 = self.sqrt_one_minus_alpha_bar.gather(0, t).reshape(-1, 1, 1)
        return coef1 * x_0 + coef2 * noise

    def forward(self, x_0: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = x_0.shape[0]
        t = torch.randint(0, self.timesteps, (batch,), device=x_0.device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, noise)
        predicted_noise = self.network(x_t, t, y)
        return predicted_noise, noise

    @torch.no_grad()
    def sample(self, num_samples: int, length: int, channels: int, y: torch.Tensor, device: torch.device) -> torch.Tensor:
        x = torch.randn(num_samples, channels, length, device=device)
        for step in reversed(range(self.timesteps)):
            t = torch.full((num_samples,), step, device=device, dtype=torch.long)
            predicted_noise = self.network(x, t, y)
            alpha = self.alphas.gather(0, t).reshape(-1, 1, 1)
            alpha_bar = self.alpha_bar.gather(0, t).reshape(-1, 1, 1)
            beta = self.betas.gather(0, t).reshape(-1, 1, 1)
            coef = (1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)
            mean = (1.0 / torch.sqrt(alpha)) * (x - coef * predicted_noise)
            if step > 0:
                noise = torch.randn_like(x)
                x = mean + torch.sqrt(beta) * noise
            else:
                x = mean
        return x

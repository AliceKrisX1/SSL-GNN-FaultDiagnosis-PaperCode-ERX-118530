# Author: Haoqin Zhang
# Module: graph node construction

"""Convert a multi-channel window into a sequence of node-level embeddings."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from .preprocessing import split_sub_segments


def hamming_stft(segments: np.ndarray, window_length: int, hop_length: int) -> np.ndarray:
    """Compute STFT magnitude with a Hamming window for each sub-segment and channel."""
    num_sub, num_channels, seg_len = segments.shape
    window = np.hamming(window_length).astype(np.float32)
    out_frames = []
    for i in range(num_sub):
        per_channel = []
        for c in range(num_channels):
            signal = segments[i, c]
            num_frames = max(1, 1 + (seg_len - window_length) // hop_length)
            spectrogram = np.zeros((window_length // 2 + 1, num_frames), dtype=np.float32)
            for f in range(num_frames):
                start = f * hop_length
                end = start + window_length
                if end > seg_len:
                    frame = np.zeros(window_length, dtype=np.float32)
                    frame[: seg_len - start] = signal[start:seg_len]
                else:
                    frame = signal[start:end]
                spectrum = np.fft.rfft(frame * window)
                spectrogram[:, f] = np.abs(spectrum).astype(np.float32)
            per_channel.append(spectrogram)
        out_frames.append(np.stack(per_channel, axis=0))
    return np.stack(out_frames, axis=0)


def build_node_features(
    window: np.ndarray,
    num_sub: int,
    sub_overlap: float,
    stft_window: int,
    stft_hop: int,
) -> np.ndarray:
    segments = split_sub_segments(window, num_sub=num_sub, overlap=sub_overlap)
    spectrograms = hamming_stft(segments, window_length=stft_window, hop_length=stft_hop)
    return spectrograms.astype(np.float32)


class NodeEncoder(nn.Module):
    """Turn per-segment spectrograms into per-node embeddings of dimension ``out_dim``."""

    def __init__(self, in_channels: int, freq_bins: int, hidden: int = 64, out_dim: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden * 2, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(hidden * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(hidden * 2, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_nodes, channels, freq, frames)
        batch, num_nodes, channels, freq, frames = x.shape
        flat = x.reshape(batch * num_nodes, channels, freq, frames)
        feat = self.conv(flat).squeeze(-1).squeeze(-1)
        feat = self.proj(feat)
        return feat.reshape(batch, num_nodes, -1)

# Author: Haoqin Zhang
# Module: signal preprocessing

"""Sliding window segmentation and per-channel standardisation."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def sliding_window_split(signal: np.ndarray, window_length: int, overlap_ratio: float) -> np.ndarray:
    """Segment a multi-channel signal into overlapping windows.

    The input is expected with shape ``(channels, samples)``. The returned tensor
    has shape ``(num_windows, channels, window_length)``.
    """
    if signal.ndim == 1:
        signal = signal[np.newaxis, :]
    channels, total = signal.shape
    step = max(1, int(window_length * (1.0 - overlap_ratio)))
    indices = list(range(0, total - window_length + 1, step))
    windows = np.stack([signal[:, start : start + window_length] for start in indices], axis=0)
    return windows.astype(np.float32)


def standardize_signal(windows: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = windows.mean(axis=-1, keepdims=True)
    std = windows.std(axis=-1, keepdims=True)
    return (windows - mean) / (std + eps)


def split_sub_segments(window: np.ndarray, num_sub: int, overlap: float) -> np.ndarray:
    """Split one window into ``num_sub`` sub-segments along the time axis."""
    channels, length = window.shape
    base = length // num_sub
    stride = int(base * (1.0 - overlap))
    sub_len = base + (length - (num_sub - 1) * stride - base)
    sub_len = max(base, sub_len // 1)
    segments = []
    start = 0
    for _ in range(num_sub):
        end = min(start + base + int(base * overlap), length)
        if end - start < base:
            start = length - (base + int(base * overlap))
            end = length
        segments.append(window[:, start:end])
        start += stride
    segments = [seg[:, : base + int(base * overlap)] for seg in segments]
    target_len = segments[0].shape[-1]
    segments = [seg if seg.shape[-1] == target_len else np.pad(seg, ((0, 0), (0, target_len - seg.shape[-1]))) for seg in segments]
    return np.stack(segments, axis=0)


def add_white_gaussian_noise(window: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = np.mean(window ** 2)
    noise_power = power / (10.0 ** (snr_db / 10.0) + 1e-12)
    noise = rng.normal(0.0, np.sqrt(noise_power + 1e-12), size=window.shape).astype(window.dtype)
    return window + noise

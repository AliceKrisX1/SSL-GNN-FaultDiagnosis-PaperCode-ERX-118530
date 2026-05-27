# Author: Haoqin Zhang
# Module: simple signal transforms

"""Gaussian noise and time-shift / amplitude scaling augmentations."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def gaussian_noise_injection(window: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, std, size=window.shape).astype(window.dtype)
    return window + noise


def time_shift_amplitude_scale(
    window: np.ndarray,
    max_shift: int,
    amplitude_range: Tuple[float, float],
    rng: np.random.Generator,
) -> np.ndarray:
    shift = int(rng.integers(-max_shift, max_shift + 1))
    amplitude = float(rng.uniform(*amplitude_range))
    shifted = np.roll(window, shift=shift, axis=-1)
    return shifted * amplitude

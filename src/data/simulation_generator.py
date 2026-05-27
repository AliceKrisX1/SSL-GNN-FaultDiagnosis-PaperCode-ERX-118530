# Author: Haoqin Zhang
# Module: simulation generator

"""Procedural generator for four-channel bearing vibration signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class BearingGeometry:
    pitch_diameter_mm: float
    ball_diameter_mm: float
    number_of_balls: int
    contact_angle_deg: float

    def fault_frequencies(self, shaft_hz: float) -> Dict[str, float]:
        ratio = self.ball_diameter_mm / self.pitch_diameter_mm
        cos_alpha = float(np.cos(np.deg2rad(self.contact_angle_deg)))
        n = self.number_of_balls
        bpfi = 0.5 * n * shaft_hz * (1.0 + ratio * cos_alpha)
        bpfo = 0.5 * n * shaft_hz * (1.0 - ratio * cos_alpha)
        bsf = (self.pitch_diameter_mm / (2.0 * self.ball_diameter_mm)) * shaft_hz * (
            1.0 - (ratio * cos_alpha) ** 2
        )
        return {"inner_race": bpfi, "outer_race": bpfo, "ball": bsf}


def _colored_noise(length: int, snr_db: float, signal: np.ndarray, color: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=length).astype(np.float32)
    if color == "pink":
        freqs = np.fft.rfftfreq(length)
        freqs[0] = freqs[1]
        spectrum = np.fft.rfft(white) / np.sqrt(freqs)
        colored = np.fft.irfft(spectrum, n=length).astype(np.float32)
    else:
        colored = white
    power = np.mean(signal ** 2)
    noise_power = power / (10.0 ** (snr_db / 10.0) + 1e-12)
    scale = np.sqrt(noise_power / (np.mean(colored ** 2) + 1e-12))
    return colored * scale


def _impulse_train(length: int, sample_rate: float, fault_hz: float, damping: float, decay: float, rng: np.random.Generator) -> np.ndarray:
    period = sample_rate / max(fault_hz, 1e-3)
    times = np.arange(length, dtype=np.float32)
    signal = np.zeros(length, dtype=np.float32)
    impulse_times = np.arange(0.0, length, period)
    natural_freq = 4000.0
    omega_d = 2.0 * np.pi * natural_freq * np.sqrt(max(1.0 - damping ** 2, 1e-6))
    for t0 in impulse_times:
        jitter = rng.normal(0.0, period * 0.01)
        center = t0 + jitter
        if center < 0:
            continue
        dt = (times - center) / sample_rate
        mask = dt >= 0
        amplitude = rng.normal(1.0, 0.05)
        response = np.zeros_like(times)
        response[mask] = amplitude * np.exp(-decay * dt[mask]) * np.sin(omega_d * dt[mask])
        signal += response
    return signal


def generate_simulation_dataset(
    samples_per_class: int,
    num_channels: int,
    sample_rate: float,
    duration: float,
    shaft_hz: float,
    bearing: BearingGeometry,
    contact_stiffness: float,
    damping_ratio: float,
    load_force_n: float,
    noise_color: str,
    snr_db: float,
    fault_classes: List[str],
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(seed)
    length = int(sample_rate * duration)
    fault_freqs = bearing.fault_frequencies(shaft_hz)
    data_blocks: List[np.ndarray] = []
    label_blocks: List[int] = []
    classes = list(fault_classes)
    for class_index, name in enumerate(classes):
        for _ in range(samples_per_class):
            channels = []
            for channel_idx in range(num_channels):
                base = (
                    np.sin(2.0 * np.pi * shaft_hz * np.arange(length) / sample_rate)
                    + 0.3 * np.sin(4.0 * np.pi * shaft_hz * np.arange(length) / sample_rate)
                ).astype(np.float32)
                fault_signal = np.zeros(length, dtype=np.float32)
                if name in fault_freqs:
                    decay = damping_ratio * 4000.0
                    fault_signal = _impulse_train(
                        length=length,
                        sample_rate=sample_rate,
                        fault_hz=fault_freqs[name],
                        damping=damping_ratio,
                        decay=decay,
                        rng=rng,
                    )
                    amplitude_factor = np.sqrt(contact_stiffness / 1e9) * np.sqrt(load_force_n / 250.0)
                    fault_signal *= amplitude_factor
                channel_signal = base + fault_signal
                channel_signal *= 1.0 + 0.05 * channel_idx
                channel_signal += _colored_noise(length, snr_db, channel_signal, noise_color, rng)
                channels.append(channel_signal)
            sample = np.stack(channels, axis=0)
            data_blocks.append(sample)
            label_blocks.append(class_index)
    data = np.stack(data_blocks, axis=0)
    target = np.asarray(label_blocks, dtype=np.int64)
    return data, target, classes

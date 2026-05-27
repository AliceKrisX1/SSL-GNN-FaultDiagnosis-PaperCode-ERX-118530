# Author: Haoqin Zhang
# Module: cwru loader

"""Loader that turns cached .mat files into a window-level dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.io import loadmat

from .preprocessing import sliding_window_split, standardize_signal


def _find_field(content: Dict[str, Any], key_hint: str) -> np.ndarray:
    for key, value in content.items():
        if key.startswith("__"):
            continue
        if key_hint.lower() in key.lower():
            return np.asarray(value).squeeze()
    raise KeyError(f"Field with hint '{key_hint}' not found in mat file.")


def load_cwru_split(
    cache_dir: str,
    files_per_class: Dict[str, str],
    drive_end_key: str,
    fan_end_key: str,
    window_length: int,
    overlap_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    cache = Path(cache_dir)
    classes = sorted(files_per_class.keys())
    samples: List[np.ndarray] = []
    labels: List[int] = []
    for class_index, class_name in enumerate(classes):
        filename = files_per_class[class_name]
        mat_path = next(cache.rglob(filename))
        content = loadmat(str(mat_path))
        de_signal = _find_field(content, drive_end_key)
        fe_signal = _find_field(content, fan_end_key)
        common = min(de_signal.size, fe_signal.size)
        stacked = np.stack([de_signal[:common], fe_signal[:common]], axis=0)
        windows = sliding_window_split(stacked, window_length, overlap_ratio)
        windows = standardize_signal(windows)
        samples.append(windows)
        labels.extend([class_index] * windows.shape[0])
    data = np.concatenate(samples, axis=0)
    target = np.asarray(labels, dtype=np.int64)
    return data, target, classes

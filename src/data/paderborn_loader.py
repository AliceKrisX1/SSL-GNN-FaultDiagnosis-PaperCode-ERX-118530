# Author: Haoqin Zhang
# Module: paderborn loader

"""Loader for paderborn-style cached archives with vibration and current channels."""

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


def load_paderborn_split(
    cache_dir: str,
    files_per_class: Dict[str, str],
    acceleration_key: str,
    current_key: str,
    window_length: int,
    overlap_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    cache = Path(cache_dir)
    classes = sorted(files_per_class.keys())
    data_blocks: List[np.ndarray] = []
    label_blocks: List[int] = []
    for class_index, class_name in enumerate(classes):
        mat_path = next(cache.rglob(files_per_class[class_name]))
        content = loadmat(str(mat_path))
        acc_signal = _find_field(content, acceleration_key)
        cur_signal = _find_field(content, current_key)
        length = min(acc_signal.size, cur_signal.size)
        stacked = np.stack([acc_signal[:length], cur_signal[:length]], axis=0)
        windows = sliding_window_split(stacked, window_length, overlap_ratio)
        windows = standardize_signal(windows)
        data_blocks.append(windows)
        label_blocks.extend([class_index] * windows.shape[0])
    data = np.concatenate(data_blocks, axis=0)
    target = np.asarray(label_blocks, dtype=np.int64)
    return data, target, classes

# Author: Haoqin Zhang
# Module: checkpoint persistence

"""Helpers for saving and loading training checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(state: Dict[str, Any], path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)


def load_checkpoint(path: str, map_location: Optional[str] = None) -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)

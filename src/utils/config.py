# Author: Haoqin Zhang
# Module: configuration loading

"""YAML configuration loader with inheritance and command-line overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import yaml


def _deep_update(base: Dict[str, Any], extra: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    """Load a YAML config and recursively resolve the ``inherit`` field."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    parent = raw.pop("inherit", None)
    if parent is not None:
        parent_path = (path.parent / parent).resolve()
        base = load_config(parent_path)
        return _deep_update(base, raw)
    return raw


def _coerce(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def merge_overrides(config: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply ``key.sub=value`` overrides onto a loaded config."""
    out = copy.deepcopy(config)
    for token in overrides:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        keys = key.split(".")
        cursor = out
        for sub in keys[:-1]:
            cursor = cursor.setdefault(sub, {})
        cursor[keys[-1]] = _coerce(value)
    return out

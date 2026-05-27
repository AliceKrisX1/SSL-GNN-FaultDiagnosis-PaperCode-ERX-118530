# Author: Haoqin Zhang
# Module: multi-seed evaluator

"""Run a callable across multiple seeds and aggregate accuracy statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence

import numpy as np

from ..utils.seed import set_global_seed


@dataclass
class SeedResult:
    seed: int
    accuracy: float


class MultiSeedEvaluator:
    def __init__(self, seeds: Sequence[int]) -> None:
        self.seeds = list(seeds)

    def run(self, runner: Callable[[int], float]) -> dict:
        records: List[SeedResult] = []
        for seed in self.seeds:
            set_global_seed(seed)
            metric = float(runner(seed))
            records.append(SeedResult(seed=seed, accuracy=metric))
        values = np.array([r.accuracy for r in records], dtype=np.float64)
        return {
            "per_seed": [r.accuracy for r in records],
            "mean": float(values.mean()) if values.size else 0.0,
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        }

"""Plain cosine: the simplest possible semantic cache, a reference row.

Brute-force nearest neighbour over every stored vector; hit when the best cosine is at least the
threshold. No text checks, no eviction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NAME = "plain_cosine"
VARIANTS: dict[str, dict] = {"default": {}}


class PlainCosine:
    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.values: list[str] = []
        self.matrix: np.ndarray | None = None  # rows beyond len(values) are spare room

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        if not self.values:
            return None
        sims = self.matrix[: len(self.values)] @ np.asarray(vector, dtype=np.float32)
        best = int(sims.argmax())
        return self.values[best] if sims[best] >= self.threshold else None

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        n = len(self.values)
        if self.matrix is None:
            self.matrix = np.empty((64, len(vector)), dtype=np.float32)
        elif n == len(self.matrix):  # double, so filling the cache stays linear overall
            self.matrix = np.concatenate([self.matrix, np.empty_like(self.matrix)])
        self.matrix[n] = vector
        self.values.append(value)

    def close(self) -> None:
        self.values, self.matrix = [], None


def make(threshold: float, workdir: str | None = None, **options: Any) -> PlainCosine:
    return PlainCosine(threshold)


def VERSION() -> str:
    """It is part of this package, so it has this package's version."""
    from semcache_bench import __version__

    return __version__

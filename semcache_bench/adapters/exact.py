"""Exact match after light normalising: shows what meaning-matching adds.

Lowercase, collapse whitespace, strip trailing sentence punctuation. Vectors and the threshold
are ignored, so the cosine self-test does not apply.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NAME = "exact"
VARIANTS: dict[str, dict] = {"default": {}}
CHECK_UNITS = False
# Sentence punctuation only: stripping every symbol would turn "C#" into "C".
TRAILING = " ?!.,;:…。？！"


def normalise(text: str) -> str:
    cleaned = " ".join(text.lower().split())
    return cleaned.rstrip(TRAILING) or cleaned  # keep "???" distinct from an empty question


class Exact:
    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        return self.entries.get(normalise(text))

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        self.entries[normalise(text)] = value

    def close(self) -> None:
        self.entries = {}


def make(threshold: float, workdir: str | None = None, **options: Any) -> Exact:
    return Exact()


def VERSION() -> str:
    """It is part of this package, so it has this package's version."""
    from semcache_bench import __version__

    return __version__

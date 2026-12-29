"""Shared types. Every other module builds on these; see docs/SPEC.md.

A test is a stream of Items replayed through a Cache. The value stored for an item is its
group id; a reuse is right when the served value equals the new item's group.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class Item:
    """One question in the stream."""

    id: str
    text: str
    group: str  # truth: same group = same meaning
    vector: np.ndarray  # unit length, float32
    scored: bool = True  # False = warm-up row: stored, never graded


@dataclass(frozen=True)
class Pack:
    """One use case: a fixed, ordered stream plus how to read its results."""

    name: str
    use_case: str
    suggested_limit: float  # e.g. 0.02 = 2% wrong per reuse
    labels_note: str  # how labels were made, known noise
    embedding_model: str  # name of the model that made the vectors
    items: list[Item]
    licence_note: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class Cache(Protocol):
    """What an adapter's make() returns."""

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        """Return a stored value (a group id) or None for a miss."""

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        """Store value for this question."""

    def close(self) -> None:
        """Free resources. May do nothing."""


# An adapter is a module in semcache_bench.adapters with:
#   NAME: str
#   VARIANTS: dict[str, dict]            setting name -> options for make(), e.g. {"default": {}}
#   make(threshold: float, workdir: str | None = None, **options) -> Cache
#       threshold is a COSINE similarity; the adapter converts it to its tool's own unit.
#   VERSION() -> str                     the tool's installed version, for reports
# Optional:
#   CHECK_UNITS: bool = True             run the cosine self-test (0.93 hits at 0.92, misses at 0.94)
#   native(cosine: float) -> float       the tool's own threshold number, for reports
AdapterMake = Callable[..., Cache]


@dataclass(frozen=True)
class Record:
    """What happened to one scored item in one run."""

    id: str
    group: str
    could_hit: bool  # its group was already stored when it arrived (oracle would reuse)
    served: str | None  # value returned, None = miss
    lookup_s: float
    insert_s: float | None  # None when it was a hit (nothing stored)

    @property
    def hit(self) -> bool:
        return self.served is not None

    @property
    def right(self) -> bool:
        return self.served is not None and self.served == self.group


def unit(vectors: Iterable[Iterable[float]] | np.ndarray) -> np.ndarray:
    """Return float32 rows scaled to length 1 (zero rows stay zero)."""
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return a / n


THRESHOLDS: tuple[float, ...] = tuple(round(0.80 + 0.01 * i, 2) for i in range(19))  # 0.80..0.98
LIMITS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)

"""sulci (sulci-oss): SQLite backend, local only, telemetry off, no expiry.

Threshold = cosine similarity. No settings of its own to compare.
"""

from __future__ import annotations

import os
import shutil
from importlib.metadata import version
from tempfile import mkdtemp
from typing import Any

import numpy as np

NAME = "sulci"
VARIANTS: dict[str, dict] = {"default": {}}


class _Vectors:
    """Embedder that hands back the precomputed vector of the text being looked up or stored."""

    def __init__(self) -> None:
        self.vectors: dict[str, np.ndarray] = {}
        self.dimension = 0

    def embed(self, text: str) -> list[float]:
        return self.vectors[text].tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class Sulci:
    def __init__(self, threshold: float, workdir: str | None) -> None:
        os.environ["SULCI_QUIET"] = "1"
        os.environ["SULCI_TELEMETRY"] = "0"
        from sulci import Cache

        self.embedder = _Vectors()
        self.folder = mkdtemp(dir=workdir)  # a new folder: every threshold starts empty
        self.temporary = workdir is None
        self.cache = Cache(
            backend="sqlite",
            threshold=threshold,
            embedding_model=self.embedder,
            db_path=self.folder,
            ttl_seconds=None,
            telemetry=False,
        )

    def _remember(self, text: str, vector: np.ndarray) -> None:
        self.embedder.dimension = len(vector)
        self.embedder.vectors[text] = vector

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        self._remember(text, vector)
        return self.cache.get(text)[0]

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        self._remember(text, vector)
        self.cache.set(text, value)

    def close(self) -> None:
        if self.temporary:
            shutil.rmtree(self.folder, ignore_errors=True)


def make(threshold: float, workdir: str | None = None, **options: Any) -> Sulci:
    return Sulci(threshold, workdir)


def VERSION() -> str:
    import sulci  # noqa: F401

    return version("sulci")

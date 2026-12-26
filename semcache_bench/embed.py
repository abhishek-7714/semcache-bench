"""Turn texts into unit vectors. The benchmark embeds once, so every cache gets the same vectors."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from semcache_bench.core import unit


class Embedder(Protocol):
    """Anything with a model name and an embed() that returns one unit row per text."""

    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim) with unit rows."""


class FastEmbedder:
    """Local embedding with fastembed (install the "embed" extra)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                'fastembed is not installed. Install the "embed" extra: '
                "uv sync --extra embed (or pip install 'semcache-bench[embed]')."
            ) from exc
        self.name = model
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return unit(np.stack(list(self._model.embed(list(texts)))))

"""semanticcache (fork shubhambaghel34/semanticcache), import name ``semantic_cache``.

Threshold = cosine similarity. Its built-in guard is run strict, lenient and off:
"guards on" is the tool's default: when the guard cannot accept or reject a match from the words
alone it asks a verifier, and with none (as here) that is a miss. "guards lenient"
(verify_always=False) vetoes only outright rejections and very close borderline cases.

llm-semantic-cache uses the same import name, so the two need separate environments.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Any

import numpy as np

NAME = "semanticcache"
VARIANTS: dict[str, dict] = {
    "guards on": {},
    "guards lenient": {"verify_always": False},
    "guards off": {"guard": False},
}


def _tool() -> Any:
    import semantic_cache

    if not hasattr(semantic_cache, "SQLiteStore"):
        raise ImportError(
            "the installed 'semantic_cache' is not semanticcache: "
            "see requirements/semanticcache.txt"
        )
    return semantic_cache


class _Vectors:
    """Embedder that hands back the precomputed vector of the text being looked up or stored."""

    def __init__(self) -> None:
        self.vectors: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        return self.vectors[text]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self.vectors[t] for t in texts]


class SemanticCacheTool:
    def __init__(self, threshold: float, guard: bool, verify_always: bool) -> None:
        tool = _tool()
        self.embedder = _Vectors()
        self.cache = tool.SemanticCache(  # SQLiteStore() is in memory and uncapped
            embedder=self.embedder,
            store=tool.SQLiteStore(),
            threshold=threshold,
            guard=guard,
            verify_always=verify_always,
        )

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        self.embedder.vectors[text] = vector
        hit = self.cache.get(text)
        return None if hit is None else hit.response

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        self.embedder.vectors[text] = vector
        self.cache.set(text, value)

    def close(self) -> None:
        self.cache.close()


def make(threshold: float, workdir: str | None = None, **options: Any) -> SemanticCacheTool:
    return SemanticCacheTool(
        threshold, options.get("guard", True), options.get("verify_always", True)
    )


def VERSION() -> str:
    _tool()
    return version("semantic-cache")

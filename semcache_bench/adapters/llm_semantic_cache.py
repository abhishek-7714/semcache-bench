"""llm-semantic-cache (lucioduran/llm-semantic-cache), import name ``semantic_cache``.

Not packaged: put a clone on PYTHONPATH (Python 3.11+). Threshold = cosine similarity. No
settings of its own to compare. semanticcache uses the same import name, so the two need
separate environments.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NAME = "llm_semantic_cache"
VARIANTS: dict[str, dict] = {"default": {}}


def _tool() -> Any:
    import semantic_cache

    if not hasattr(semantic_cache, "Scope"):
        raise ImportError("the installed 'semantic_cache' is not llm-semantic-cache: "
                          "see requirements/llm_semantic_cache.txt")
    return semantic_cache


class LLMSemanticCache:
    def __init__(self, threshold: float) -> None:
        self.tool = _tool()
        self.threshold = threshold
        self.cache: Any = None

    def _open(self, dimensions: int) -> None:
        """Built on first use: the cache needs the vector size."""
        self.cache = self.tool.Cache(":memory:", model="benchmark", dimensions=dimensions,
                                     threshold=self.threshold)
        # One shared scope: the benchmark has no users or permissions to separate.
        self.scope = self.tool.Scope(user="u", permissions=("read",), version="1", entity="e",
                                     date="d")
        self.ticket = self.cache.ticket()

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        if self.cache is None:
            self._open(len(vector))
        hit = self.cache.lookup(self.scope, text, vector.tolist())
        return None if hit is None else hit.answer

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        if self.cache is None:
            self._open(len(vector))
        self.cache.put(self.scope, text, value, vector.tolist(), ttl=1e9, ticket=self.ticket)

    def close(self) -> None:
        if self.cache is not None:
            self.cache.close()
            self.cache = None


def make(threshold: float, workdir: str | None = None, **options: Any) -> LLMSemanticCache:
    return LLMSemanticCache(threshold)


def VERSION() -> str:
    """The project publishes no version number; requirements/ names the commit."""
    return getattr(_tool(), "__version__", "unversioned")

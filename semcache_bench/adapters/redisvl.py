"""RedisVL (redis/redis-vl-python) SemanticCache, against a Redis server with the search module.

Start one with: docker run -d -p 127.0.0.1:6399:6379 redis/redis-stack-server
REDIS_URL overrides the default, redis://127.0.0.1:6399.

Units: ``distance_threshold`` is the cosine distance 1 - cos, so cos >= c is distance <= 1 - c.
Its lookup and store times include the round trip to the server.
"""

from __future__ import annotations

import os
import uuid
from importlib.metadata import version
from typing import Any

import numpy as np

NAME = "redisvl"
VARIANTS: dict[str, dict] = {"default": {}}
DEFAULT_URL = "redis://127.0.0.1:6399"


def native(cosine: float) -> float:
    """RedisVL ``distance_threshold`` equivalent to a cosine similarity."""
    return 1 - cosine


class RedisVL:
    def __init__(self, threshold: float) -> None:
        import redisvl.extensions.cache.llm  # noqa: F401  (fail here, not at the first lookup)

        self.threshold = threshold
        self.cache: Any = None

    def _open(self, dimension: int) -> None:
        """Built on first use: the index needs the vector size."""
        from redisvl.extensions.cache.llm import SemanticCache
        from redisvl.utils.vectorize import CustomTextVectorizer

        # Only asked for the vector size: every lookup and store passes its own vector.
        def placeholder(_text: str) -> list[float]:
            return [1.0 / dimension**0.5] * dimension

        self.cache = SemanticCache(
            name=f"semcache_bench_{uuid.uuid4().hex}",  # its own index: starts empty
            distance_threshold=native(self.threshold),
            vectorizer=CustomTextVectorizer(embed=placeholder),
            redis_url=os.environ.get("REDIS_URL", DEFAULT_URL),
        )

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        if self.cache is None:
            self._open(len(vector))
        hits = self.cache.check(vector=vector.tolist(), num_results=1)
        return hits[0]["response"] if hits else None

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        if self.cache is None:
            self._open(len(vector))
        self.cache.store(text, value, vector=vector.tolist())

    def close(self) -> None:
        if self.cache is not None:
            self.cache.delete()  # drops the index and its entries from the server
            self.cache = None


def make(threshold: float, workdir: str | None = None, **options: Any) -> RedisVL:
    return RedisVL(threshold)


def VERSION() -> str:
    """The client library's version. The server's version is not included."""
    return version("redisvl")

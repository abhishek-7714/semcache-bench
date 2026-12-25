"""GPTCache (zilliztech/GPTCache): SQLite + FAISS data manager, SearchDistanceEvaluation.

Units: FAISS returns the squared L2 distance d = 2 - 2*cos on unit vectors.
SearchDistanceEvaluation(max_distance=4) scores 4 - d, and GPTCache hits when the score is at
least 4 * similarity_threshold. So cos >= c is similarity_threshold = (1 + c) / 2.
"""

from __future__ import annotations

import shutil
from importlib.metadata import version
from importlib.util import find_spec
from tempfile import mkdtemp
from typing import Any

import numpy as np

NAME = "gptcache"
VARIANTS: dict[str, dict] = {"default": {}}
# GPTCache keeps only 1,000 entries by default and evicts the rest; no other row here evicts.
MAX_SIZE = 10_000_000


def native(cosine: float) -> float:
    """GPTCache ``similarity_threshold`` equivalent to a cosine similarity."""
    return (1 + cosine) / 2


class _Closed:
    """Stands in for the data manager after close(). GPTCache registers an exit hook that closes
    it again; without this the hook keeps every finished cache in memory and writes to a folder
    that may be gone."""

    def close(self) -> None:
        pass


class GPTCache:
    def __init__(self, threshold: float, workdir: str | None) -> None:
        # GPTCache runs "pip install" by itself when one of these is missing. A benchmark must
        # not change the environment, so fail first.
        for module in ("faiss", "sqlalchemy"):
            if find_spec(module) is None:
                raise ImportError(f"gptcache needs {module}: see requirements/gptcache.txt")
        import gptcache  # noqa: F401  (fail here, not at the first lookup)

        self.threshold = threshold
        self.workdir = workdir
        self.folder: str | None = None
        self.cache: Any = None
        self.vectors: dict[str, np.ndarray] = {}

    def _open(self, dimension: int) -> None:
        """Built on first use: FAISS needs the vector size."""
        from gptcache import Cache, Config
        from gptcache.manager import manager_factory
        from gptcache.processor.pre import get_prompt
        from gptcache.similarity_evaluation import SearchDistanceEvaluation

        self.folder = mkdtemp(dir=self.workdir)  # a new folder: every threshold starts empty
        self.cache = Cache()
        self.cache.init(
            pre_embedding_func=get_prompt,
            embedding_func=lambda text, **_: self.vectors[text],
            # For "sqlite,faiss" the size cap is read from eviction_params only.
            data_manager=manager_factory("sqlite,faiss", data_dir=self.folder,
                                         eviction_params={"max_size": MAX_SIZE},
                                         vector_params={"dimension": dimension}),
            similarity_evaluation=SearchDistanceEvaluation(),
            config=Config(similarity_threshold=native(self.threshold)),
        )

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        from gptcache.adapter.api import get

        if self.cache is None:
            self._open(len(vector))
        self.vectors[text] = vector
        return get(text, cache_obj=self.cache)

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        from gptcache.adapter.api import put

        if self.cache is None:
            self._open(len(vector))
        self.vectors[text] = vector
        put(text, value, cache_obj=self.cache)

    def close(self) -> None:
        if self.cache is not None:
            self.cache.data_manager.close()  # flushes the index while the folder still exists
            self.cache.data_manager = _Closed()
            self.cache = None
        if self.folder and not self.workdir:
            shutil.rmtree(self.folder, ignore_errors=True)
        self.vectors = {}


def make(threshold: float, workdir: str | None = None, **options: Any) -> GPTCache:
    return GPTCache(threshold, workdir)


def VERSION() -> str:
    return version("gptcache")

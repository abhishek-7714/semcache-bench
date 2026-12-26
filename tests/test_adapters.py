"""The two built-in adapters, and the shape every adapter module must have."""

import importlib
import sys

import numpy as np
import pytest

from semcache_bench.adapters import exact, plain_cosine
from semcache_bench.core import unit

ADAPTERS = [
    "plain_cosine",
    "exact",
    "deja",
    "gptcache",
    "redisvl",
    "semanticcache",
    "sulci",
    "llm_semantic_cache",
]
TOOLS = ["deja", "gptcache", "redisvl", "semantic_cache", "sulci", "faiss", "sqlalchemy"]


def pair(cosine: float = 0.93) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors with the given cosine similarity."""
    a, b = unit([[1, 0, 0, 0], [cosine, np.sqrt(1 - cosine**2), 0, 0]])
    return a, b


@pytest.mark.parametrize("name", ADAPTERS)
def test_imports_without_the_tool(name, monkeypatch):
    for tool in TOOLS:
        monkeypatch.setitem(sys.modules, tool, None)  # makes "import <tool>" fail
    monkeypatch.delitem(sys.modules, f"semcache_bench.adapters.{name}", raising=False)
    module = importlib.import_module(f"semcache_bench.adapters.{name}")
    assert module.NAME == name
    assert module.VARIANTS and all(isinstance(o, dict) for o in module.VARIANTS.values())
    assert callable(module.make) and callable(module.VERSION)


@pytest.mark.parametrize("module", [plain_cosine, exact])
def test_builtin_version_and_miss_on_empty(module):
    assert module.VERSION()
    cache = module.make(0.9)
    assert cache.lookup("anything", pair()[0]) is None
    cache.close()


def test_plain_cosine_threshold_edge():
    a, b = pair(0.93)
    for threshold, expected in ((0.92, "g1"), (0.94, None)):
        cache = plain_cosine.make(threshold)
        cache.insert("how do I reset my password", "g1", a)
        assert cache.lookup("how can I reset my password", b) == expected
        cache.close()


def test_plain_cosine_returns_nearest_after_growing():
    vectors = unit(np.eye(200, dtype=np.float32))  # more rows than the first allocation
    cache = plain_cosine.make(0.9)
    for i, vector in enumerate(vectors):
        cache.insert(f"q{i}", f"g{i}", vector)
    for i in (0, 63, 64, 199):
        served = cache.lookup("?", vectors[i])
        assert served == f"g{i}" and isinstance(served, str)


def test_exact_normalises_case_spaces_and_trailing_punctuation():
    a, b = pair()
    cache = exact.make(0.99)
    cache.insert("How do I  reset my password?", "g1", a)
    served = cache.lookup("  how do i reset my PASSWORD ?! ", b)  # vector is ignored
    assert served == "g1" and isinstance(served, str)
    assert cache.lookup("how can i reset my password", a) is None


def test_exact_keeps_meaningful_symbols():
    a, _ = pair()
    cache = exact.make(0.9)
    cache.insert("what is C#", "g1", a)
    assert cache.lookup("what is C", a) is None
    assert exact.CHECK_UNITS is False

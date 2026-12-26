"""The real tools. Each is skipped when it is not installed (they need separate environments)."""

import socket
from urllib.parse import urlparse

import numpy as np
import pytest

from semcache_bench.core import unit

# adapter -> (import name, attribute that tells the two "semantic_cache" packages apart)
TOOLS = {
    "deja": ("deja", "Semantic"),
    "gptcache": ("gptcache", None),
    "redisvl": ("redisvl", None),
    "semanticcache": ("semantic_cache", "SQLiteStore"),
    "sulci": ("sulci", "Cache"),
    "llm_semantic_cache": ("semantic_cache", "Scope"),
}


def load(name):
    import importlib

    module = importlib.import_module(f"semcache_bench.adapters.{name}")
    import_name, attribute = TOOLS[name]
    tool = pytest.importorskip(import_name)
    if attribute and not hasattr(tool, attribute):
        pytest.skip(f"a different {import_name} is installed")
    if name == "redisvl":
        import os

        url = urlparse(os.environ.get("REDIS_URL", module.DEFAULT_URL))
        try:
            socket.create_connection((url.hostname, url.port or 6379), timeout=1).close()
        except OSError:
            pytest.skip("no Redis server")
    return module


def settings():
    """Every (adapter, setting) pair. VARIANTS can be read without the tool installed."""
    import importlib

    for name in TOOLS:
        for variant in importlib.import_module(f"semcache_bench.adapters.{name}").VARIANTS:
            yield name, variant


def pair(cosine: float = 0.93):
    a, b = unit([[1, 0, 0, 0, 0, 0, 0, 0], [cosine, np.sqrt(1 - cosine**2), 0, 0, 0, 0, 0, 0]])
    return a, b


@pytest.mark.parametrize("name,variant", list(settings()))
def test_threshold_edge(name, variant, tmp_path):
    module = load(name)
    a, b = pair(0.93)
    for threshold, expected in ((0.92, "g1"), (0.94, None)):
        cache = module.make(threshold, workdir=str(tmp_path), **module.VARIANTS[variant])
        cache.insert("how do I reset my password", "g1", a)
        assert cache.lookup("how can I reset my password", b) == expected
        cache.close()


@pytest.mark.parametrize("name,variant", list(settings()))
def test_repeat_hits_with_messy_text_and_starts_empty(name, variant, tmp_path):
    """A repeat is served as a string; a second cache in the same folder knows nothing."""
    module = load(name)
    a, _ = pair()
    text = "  What's   the CAFÉ's wifi password?!\n(room #2)  "
    for _ in range(2):
        cache = module.make(0.9, workdir=str(tmp_path), **module.VARIANTS[variant])
        assert cache.lookup(text, a) is None
        cache.insert(text, "g7", a)
        served = cache.lookup(text, a)
        assert served == "g7" and isinstance(served, str)
        cache.close()


@pytest.mark.parametrize("name", list(TOOLS))
def test_no_eviction_past_default_caps(name, tmp_path):
    """Some tools keep only 1,000 entries unless told otherwise; the first must survive."""
    module = load(name)
    vectors = unit(np.random.default_rng(0).standard_normal((1100, 64)))
    cache = module.make(0.95, workdir=str(tmp_path))
    for i, vector in enumerate(vectors):
        cache.insert(f"question number {i}", f"g{i}", vector)
    assert cache.lookup("question number 0", vectors[0]) == "g0"
    cache.close()


@pytest.mark.parametrize("name", list(TOOLS))
def test_version(name):
    version = load(name).VERSION()
    assert isinstance(version, str) and version

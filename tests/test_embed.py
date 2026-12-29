"""FastEmbedder against a stand-in fastembed module."""

import sys
import types

import numpy as np
import pytest

from semcache_bench.embed import FastEmbedder


def test_fast_embedder_returns_unit_rows(monkeypatch):
    class TextEmbedding:
        def __init__(self, model_name):
            self.model_name = model_name

        def embed(self, texts):
            return (np.array([3.0, 4.0]) for _ in texts)

    module = types.ModuleType("fastembed")
    module.TextEmbedding = TextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    embedder = FastEmbedder()
    assert embedder.name == "BAAI/bge-small-en-v1.5"
    out = embedder.embed(["a", "b"])
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.6, 0.8]], rtol=1e-6)


def test_missing_fastembed_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(ImportError, match="embed"):
        FastEmbedder()

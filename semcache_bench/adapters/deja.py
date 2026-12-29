"""deja (PyPI package ``deja-cache``): exact match first, then meaning, as in live use.

Threshold = cosine similarity. Settings: its default guards (negation, numbers), no guards, and
the default guards plus the opt-in ``word_order_guard`` (deja-cache 0.4.0 and later).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import numpy as np

NAME = "deja"
# deja keeps 10,000 entries by default and evicts the rest. No other row here evicts, and some
# packs are far larger, so the cap is lifted.
MAX_ENTRIES = 10_000_000


def _has_word_order_guard() -> bool:
    """Read the installed deja's guards file, without importing deja. True if deja is absent,
    so that the full list of settings is shown (make() fails then anyway)."""
    spec = find_spec("deja")
    if spec is None or not spec.origin:
        return True
    guards = Path(spec.origin).with_name("guards.py")
    return guards.exists() and "def word_order_guard" in guards.read_text(encoding="utf-8")


VARIANTS: dict[str, dict] = {"guards on": {}, "guards off": {"guards": False}}
if _has_word_order_guard():
    VARIANTS["word order guard"] = {"word_order": True}


class Deja:
    def __init__(
        self, threshold: float, workdir: str | None, guards: bool, word_order: bool
    ) -> None:
        import deja

        extra: dict[str, Any] = {}
        if word_order:
            extra["guards"] = [*deja.DEFAULT_GUARDS, deja.word_order_guard]
        elif not guards:
            extra["guards"] = []
        # A new folder per cache: every threshold must start empty.
        path = str(Path(mkdtemp(dir=workdir)) / "deja.db") if workdir else ":memory:"
        self.miss = deja.MISS
        self.cache = deja.Cache(
            path,
            max_entries=MAX_ENTRIES,
            semantic=deja.Semantic(mode="on", model="benchmark", threshold=threshold, **extra),
        )
        if not self.cache.enabled:
            raise RuntimeError("deja is switched off: unset DEJA_DISABLED to benchmark it")

    def lookup(self, text: str, vector: np.ndarray) -> str | None:
        hit = self.cache.get(text)
        if hit is self.miss:
            hit = self.cache.get_similar(text, vector.tolist())
        return None if hit is self.miss else hit

    def insert(self, text: str, value: str, vector: np.ndarray) -> None:
        self.cache.set(text, value, vector=vector.tolist())

    def close(self) -> None:
        self.cache.close()


def make(threshold: float, workdir: str | None = None, **options: Any) -> Deja:
    return Deja(threshold, workdir, options.get("guards", True), options.get("word_order", False))


def VERSION() -> str:
    import deja

    # The imported code's own version first: a source checkout on PYTHONPATH can shadow an
    # older installed copy, and the report must name the code that actually ran.
    ours = getattr(deja, "__version__", None)
    if ours:
        return str(ours)
    try:
        return version("deja-cache")
    except PackageNotFoundError:
        return "unknown"

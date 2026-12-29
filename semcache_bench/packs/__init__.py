"""Dataset packs. Each module defines load(...) -> core.Pack. See docs/SPEC.md."""

from __future__ import annotations

import importlib

from semcache_bench.core import Pack

# pack name (as in the spec) -> module name in this package
PACKS = {
    "synthetic": "synthetic",
    "mqp": "mqp",
    "paws": "paws",
    "qqp": "qqp",
    "vcache-search": "vcache_search",
    "vcache-lmarena": "vcache_lmarena",
    "byo": "byo",
}


def load(name: str, **kwargs) -> Pack:
    """Load a pack by name, passing kwargs to that module's load()."""
    if name not in PACKS:
        raise ValueError(f"unknown pack {name!r}; choose from {', '.join(PACKS)}")
    return importlib.import_module(f"{__name__}.{PACKS[name]}").load(**kwargs)

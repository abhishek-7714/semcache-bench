"""Shared loader for the vCache stream datasets, which ship vectors and group ids."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from semcache_bench.core import Item, unit
from semcache_bench.packs import _parquet

EMBEDDING_MODEL = "gte-large (vectors shipped with the dataset, column emb_gte)"


def _vector(value: object) -> np.ndarray:
    """emb_gte is stored as a bracketed text string; a real list column also works."""
    if isinstance(value, str):
        value = json.loads(value)
    return unit(np.asarray(value, dtype=np.float32))[0]


def stream_items(path: Path, group_column: str, limit: int | None) -> list[Item]:
    """Every row is one scored question, in file order, grouped by the dataset's set id."""
    columns = ["id", group_column, "prompt", "emb_gte"]
    return [
        Item(id=str(row_id), text=str(prompt), group=str(group), vector=_vector(emb))
        for row_id, group, prompt, emb in _parquet.rows(path, columns, limit)
    ]

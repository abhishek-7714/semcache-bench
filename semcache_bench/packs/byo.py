"""Bring your own traffic: a JSONL file with one question per line (format in SPEC.md)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from semcache_bench.core import Item, Pack, unit
from semcache_bench.embed import Embedder

LICENCE = "Your own data; its terms are yours. Nothing is downloaded or uploaded."


def _read(path: Path, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if limit is not None and len(rows) >= limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in ("id", "text", "group") if k not in row]
            if missing:
                raise ValueError(f"{path} line {number}: missing {', '.join(missing)}")
            if row.get("phase") not in (None, "warmup"):
                raise ValueError(f'{path} line {number}: "phase" can only be "warmup"')
            rows.append(row)
    return rows


def _check_vector(row_id: object, vector: object) -> None:
    """Reject vectors that would silently distort scores: empty, all zero, or not finite."""
    a = np.asarray(vector, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"row {row_id!r}: vector must be a non-empty list of numbers")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"row {row_id!r}: vector has NaN or infinite values")
    if not np.any(a):
        raise ValueError(f"row {row_id!r}: vector is all zeros (it would never match anything)")


def load(
    path: str | Path,
    embedder: Embedder | None = None,
    limit: int | None = None,
    suggested_limit: float = 0.02,
    name: str = "byo",
) -> Pack:
    """Load your file in its own order. Rows without a vector are embedded with `embedder`."""
    rows = _read(Path(path), limit)
    vectors = [row.get("vector") for row in rows]
    todo = [i for i, v in enumerate(vectors) if v is None]
    if todo:
        if embedder is None:
            raise ValueError(f"{len(todo)} rows have no vector: pass an embedder")
        for i, v in zip(todo, embedder.embed([rows[i]["text"] for i in todo])):
            vectors[i] = v
    for row, vector in zip(rows, vectors):
        _check_vector(row["id"], vector)
    if len({len(v) for v in vectors}) > 1:
        raise ValueError("vectors differ in length (file vectors must match the embedder's)")

    items = [
        Item(
            id=str(row["id"]),
            text=str(row["text"]),
            group=str(row["group"]),
            vector=unit(vector)[0],
            scored=row.get("phase") != "warmup",
        )
        for row, vector in zip(rows, vectors)
    ]
    if not todo:
        model = "precomputed (from your file)"
    elif len(todo) == len(rows):
        model = embedder.name
    else:
        model = f"mixed: your file's vectors and {embedder.name}"
    return Pack(
        name=name,
        use_case="your own traffic",
        suggested_limit=suggested_limit,
        labels_note="Your own groups: same group = same meaning.",
        embedding_model=model,
        items=items,
        licence_note=LICENCE,
    )

"""Read a few columns of a parquet file in batches (pyarrow, the "parquet" extra)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path


def rows(path: Path, columns: list[str], limit: int | None = None) -> Iterator[tuple]:
    """Yield one tuple per row, in file order, reading only the named columns."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            'pyarrow is not installed. Install the "parquet" extra: '
            "uv sync --extra parquet (or pip install 'semcache-bench[parquet]')."
        ) from exc
    if limit is not None and limit <= 0:
        return
    count = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=columns):
        data = batch.to_pydict()
        for row in zip(*(data[c] for c in columns)):
            yield row
            count += 1
            if count == limit:
                return

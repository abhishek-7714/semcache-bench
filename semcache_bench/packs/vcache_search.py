"""vCache SemBenchmarkSearchQueries: a stream of real web searches, grouped by an LLM."""

from __future__ import annotations

from pathlib import Path

from semcache_bench import download
from semcache_bench.core import Pack
from semcache_bench.packs import _stream

URL = "https://huggingface.co/datasets/vCache/SemBenchmarkSearchQueries/resolve/main/train.parquet"
FILENAME = "vcache-search-train.parquet"  # about 2.4 GB
LICENCE = (
    "Card says Apache-2.0, but the queries come from ORCAS (non-commercial research only). "
    "Download only; never commit."
)


def load(path: str | Path | None = None, limit: int | None = None) -> Pack:
    """Load the stream in file order; every row is scored."""
    path = Path(path) if path else download.fetch(URL, FILENAME, licence_note=LICENCE)
    return Pack(
        name="vcache-search",
        use_case="web search",
        suggested_limit=0.02,
        labels_note=(
            "Groups made by an LLM (GPT-4.1-nano). Noisy: some near-identical queries are in "
            "different groups, so absolute error rates look worse than they are."
        ),
        embedding_model=_stream.EMBEDDING_MODEL,
        items=_stream.stream_items(path, "id_set", limit),
        licence_note=LICENCE,
    )

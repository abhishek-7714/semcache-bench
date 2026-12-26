"""vCache SemBenchmarkLmArena: chatbot prompts with machine-written rewordings."""

from __future__ import annotations

from pathlib import Path

from semcache_bench import download
from semcache_bench.core import Pack
from semcache_bench.packs import _stream

URL = "https://huggingface.co/datasets/vCache/SemBenchmarkLmArena/resolve/main/train.parquet"
FILENAME = "vcache-lmarena-train.parquet"  # about 6.6 GB
LICENCE = (
    "Card says Apache-2.0; the licence of the source prompts (LMArena) is unverified. "
    "Download only; never commit."
)


def load(path: str | Path | None = None, limit: int | None = None) -> Pack:
    """Load the stream in file order; every row is scored."""
    path = Path(path) if path else download.fetch(URL, FILENAME, licence_note=LICENCE)
    return Pack(
        name="vcache-lmarena",
        use_case="chatbot prompts",
        suggested_limit=0.02,
        labels_note=(
            "Rewordings written by an LLM (GPT-4.1-nano) from real prompts. Machine-made and "
            "noisy, so absolute error rates can look worse than they are."
        ),
        embedding_model=_stream.EMBEDDING_MODEL,
        items=_stream.stream_items(path, "ID_Set", limit),
        licence_note=LICENCE,
    )

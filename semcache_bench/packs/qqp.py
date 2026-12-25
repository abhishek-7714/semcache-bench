"""Quora Question Pairs (GLUE copy): general questions labelled duplicate or not."""

from __future__ import annotations

import csv
from pathlib import Path

from semcache_bench import download
from semcache_bench.core import Pack
from semcache_bench.embed import Embedder
from semcache_bench.packs import _parquet
from semcache_bench.packs._pairs import Pair, pair_pack, parse_label

# GLUE's validation split (40,430 pairs): labelled, and small enough to embed locally.
URL = (
    "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/qqp/"
    "validation-00000-of-00001.parquet"
)
FILENAME = "qqp-glue-validation.parquet"
LICENCE = "Quora's terms of service apply. Download only; never commit."


def _raw_rows(path: Path, limit: int | None):
    """(question1, question2, label) from parquet, or from a TSV/CSV with those headers."""
    if path.suffix == ".parquet":
        yield from _parquet.rows(path, ["question1", "question2", "label"], limit)
        return
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="," if path.suffix == ".csv" else "\t")
        fields = reader.fieldnames or []
        label = "is_duplicate" if "is_duplicate" in fields else "label"
        if not {"question1", "question2", label} <= set(fields):
            raise ValueError(f"{path}: need columns question1, question2, is_duplicate or label")
        for i, row in enumerate(reader):
            if limit is not None and i >= limit:
                return
            yield row["question1"], row["question2"], row[label]


def read_pairs(path: Path, limit: int | None = None) -> list[Pair]:
    """Labelled pairs in file order."""
    return [
        (f"qqp-{i}", str(q1), str(q2), parse_label(label, f"{path} pair {i + 1}"))
        for i, (q1, q2, label) in enumerate(_raw_rows(path, limit))
    ]


def load(
    embedder: Embedder | None = None,
    path: str | Path | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> Pack:
    """Load as a two-phase stream. path may be .parquet, .tsv (Quora's format) or .csv."""
    path = Path(path) if path else download.fetch(URL, FILENAME, licence_note=LICENCE)
    return pair_pack(
        read_pairs(path, limit),
        embedder,
        seed,
        name="qqp",
        use_case="general questions",
        suggested_limit=0.02,
        labels_note=(
            "Labelled by people at Quora, with known noise. A question recurs across pairs and "
            "only listed partners count as the same, so some good reuses are graded wrong."
        ),
        licence_note=LICENCE,
    )

"""PAWS-Wiki (labelled, final): same words, different order, sometimes a different meaning."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

from semcache_bench import download
from semcache_bench.core import Pack
from semcache_bench.embed import Embedder
from semcache_bench.packs._pairs import Pair, pair_pack, parse_label

# Google's own Hugging Face copy. The original storage.googleapis.com archive now returns 403.
URL = (
    "https://huggingface.co/datasets/google-research-datasets/paws/resolve/main/"
    "labeled_final/{split}-00000-of-00001.parquet"
)
FILENAME = "paws_labeled_final_{split}.parquet"
LICENCE = "Free to use (see the LICENSE file of google-research-datasets/paws)."


def _read_text(path: Path, split: str) -> str:
    """The text of a .tsv file, or of <split>.tsv inside the archive (read, never unpacked)."""
    if not path.name.endswith((".tar.gz", ".tgz")):
        return path.read_text(encoding="utf-8-sig")
    with tarfile.open(path) as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.rsplit("/", 1)[-1] == f"{split}.tsv":
                return tar.extractfile(member).read().decode("utf-8-sig")
        names = ", ".join(tar.getnames())
    raise ValueError(f"no {split}.tsv in {path}; it holds: {names}")


def _read_parquet(path: Path, limit: int | None) -> list[Pair]:
    """The Hugging Face parquet copy: columns id, sentence1, sentence2, label."""
    from semcache_bench.packs import _parquet

    columns = ["id", "sentence1", "sentence2", "label"]
    return [
        (f"paws-{i}", s1, s2, parse_label(str(label), f"{path} row id {i}"))
        for i, s1, s2, label in _parquet.rows(path, columns, limit)
    ]


def read_pairs(path: Path, split: str = "test", limit: int | None = None) -> list[Pair]:
    """Columns: id, sentence1, sentence2, label. No quoting: quote marks are plain text.

    Reads the parquet copy, a .tsv file, or <split>.tsv inside the original archive.
    """
    if path.suffix == ".parquet":
        return _read_parquet(path, limit)
    pairs: list[Pair] = []
    for i, line in enumerate(io.StringIO(_read_text(path, split), newline=None)):
        if limit is not None and len(pairs) >= limit:
            break
        row = line.rstrip("\n").split("\t")
        if row == [""] or (i == 0 and row[-1].strip().endswith("label")):
            continue
        if len(row) != 4:
            raise ValueError(f"{path} line {i + 1}: expected 4 columns, got {len(row)}")
        same = parse_label(row[3], f"{path} line {i + 1}")
        pairs.append((f"paws-{row[0]}", row[1], row[2], same))
    return pairs


def load(
    embedder: Embedder | None = None,
    path: str | Path | None = None,
    limit: int | None = None,
    seed: int = 0,
    split: str = "test",
) -> Pack:
    """Load one split (test by default) as a two-phase stream."""
    if not path:
        url, filename = URL.format(split=split), FILENAME.format(split=split)
        path = download.fetch(url, filename, licence_note=LICENCE)
    return pair_pack(
        read_pairs(Path(path), split, limit),
        embedder,
        seed,
        name="paws",
        use_case="word-order tricks",
        suggested_limit=0.01,
        labels_note=(
            "Labelled by people. Adversarial: many different-meaning pairs share almost all "
            "words, so error rates are far higher than on ordinary traffic."
        ),
        licence_note=LICENCE,
    )

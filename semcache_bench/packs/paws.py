"""PAWS-Wiki (labelled, final): same words, different order, sometimes a different meaning."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

from semcache_bench import download
from semcache_bench.core import Pack
from semcache_bench.embed import Embedder
from semcache_bench.packs._pairs import Pair, pair_pack, parse_label

URL = "https://storage.googleapis.com/paws/english/paws_wiki_labeled_final.tar.gz"
FILENAME = "paws_wiki_labeled_final.tar.gz"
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


def read_pairs(path: Path, split: str = "test", limit: int | None = None) -> list[Pair]:
    """Columns: id, sentence1, sentence2, label. No quoting: quote marks are plain text."""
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
    path = Path(path) if path else download.fetch(URL, FILENAME, licence_note=LICENCE)
    return pair_pack(
        read_pairs(path, split, limit),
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

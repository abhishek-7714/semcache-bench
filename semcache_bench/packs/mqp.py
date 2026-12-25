"""Medical Question Pairs (Curai): doctor-labelled pairs with hard look-alikes."""

from __future__ import annotations

import csv
from pathlib import Path

from semcache_bench import download
from semcache_bench.core import Pack
from semcache_bench.embed import Embedder
from semcache_bench.packs._pairs import Pair, pair_pack, parse_label

URL = "https://raw.githubusercontent.com/curai/medical-question-pair-dataset/master/mqp.csv"
FILENAME = "mqp.csv"
LICENCE = "No licence file in the source repository. Download only; never commit."


def read_pairs(path: Path, limit: int | None = None) -> list[Pair]:
    """Columns: dr_id, question_1, question_2, label. A header row is skipped if present."""
    pairs: list[Pair] = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.reader(f)):
            if limit is not None and len(pairs) >= limit:
                break
            if not row or (i == 0 and row[-1].strip().lower() == "label"):
                continue
            if len(row) != 4:
                raise ValueError(f"{path} row {i + 1}: expected 4 columns, got {len(row)}")
            same = parse_label(row[3], f"{path} row {i + 1}")
            pairs.append((f"mqp-{i}", row[1], row[2], same))
    return pairs


def load(
    embedder: Embedder | None = None,
    path: str | Path | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> Pack:
    """Load as a two-phase stream (store question_1, then score question_2)."""
    path = Path(path) if path else download.fetch(URL, FILENAME, licence_note=LICENCE)
    return pair_pack(
        read_pairs(path, limit),
        embedder,
        seed,
        name="mqp",
        use_case="medical questions",
        suggested_limit=0.005,
        labels_note=(
            "Labelled by doctors. Each question is only compared with its own partners, so a "
            "reuse of another pair's question counts as wrong even if a person would accept it."
        ),
        licence_note=LICENCE,
    )

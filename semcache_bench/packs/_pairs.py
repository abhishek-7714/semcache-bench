"""Shared code for pair datasets: two sentences and a "same meaning" label (see SPEC.md)."""

from __future__ import annotations

import random
from collections.abc import Iterable

from semcache_bench.core import Item, Pack, unit
from semcache_bench.embed import Embedder, FastEmbedder

Pair = tuple[str, str, str, bool]  # pair_id, text1, text2, same


def pairs_to_items(pairs: Iterable[Pair], embedder: Embedder, seed: int = 0) -> list[Item]:
    """Build the two-phase stream: warm-up with every text1, then score every text2.

    A text1 that appears in several pairs is stored once, under the first pair's id, and all
    its "same" partners get that id. Storing it twice under two ids would make the labels
    contradict each other (MQP uses every question in two pairs).
    """
    pairs = list(pairs)
    groups: dict[str, str] = {}  # text1 -> group
    warmup: list[tuple[str, str, str]] = []  # item id, text, group
    scored: list[tuple[str, str, str]] = []
    for pair_id, text1, text2, same in pairs:
        if text1 not in groups:
            groups[text1] = pair_id
            warmup.append((f"{pair_id}:w", text1, pair_id))
        scored.append((f"{pair_id}:q", text2, groups[text1] if same else f"{pair_id}:diff"))

    rng = random.Random(seed)
    rng.shuffle(warmup)
    rng.shuffle(scored)
    rows = warmup + scored
    if not rows:
        return []
    vectors = unit(embedder.embed([text for _, text, _ in rows]))
    return [
        Item(id=item_id, text=text, group=group, vector=vector, scored=i >= len(warmup))
        for i, ((item_id, text, group), vector) in enumerate(zip(rows, vectors))
    ]


def pair_pack(
    pairs: list[Pair],
    embedder: Embedder | None,
    seed: int,
    **pack_fields,
) -> Pack:
    """Make a Pack from labelled pairs, using the default local model if no embedder is given."""
    embedder = embedder or FastEmbedder()
    return Pack(
        items=pairs_to_items(pairs, embedder, seed),
        embedding_model=embedder.name,
        meta={"pairs": len(pairs), "seed": seed},
        **pack_fields,
    )


def parse_label(value: object, where: str) -> bool:
    """Read a 0/1 label; anything else is a broken file, not a "different" pair."""
    text = str(value).strip()
    if text not in ("0", "1"):
        raise ValueError(f"{where}: label must be 0 or 1, got {value!r}")
    return text == "1"

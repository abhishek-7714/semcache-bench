"""Shared code for pair datasets: two sentences and a "same meaning" label (see SPEC.md)."""

from __future__ import annotations

import random
from collections.abc import Iterable

from semcache_bench.core import Item, Pack, unit
from semcache_bench.embed import Embedder, FastEmbedder
from semcache_bench.textnorm import same_question_key

Pair = tuple[str, str, str, bool]  # pair_id, text1, text2, same


def _key(text: str) -> str:
    """Texts that are the same question: equal after cosmetic cleanup (see textnorm)."""
    return same_question_key(text)


def group_texts(pairs: list[Pair]) -> tuple[dict[str, str], int]:
    """Give every distinct text a group, and count label conflicts.

    Two texts are in one group when they are the same text, or when a pair labels them "same
    meaning", following chains through shared texts. Pair datasets reuse sentences across
    pairs (MQP, PAWS), so without this an identical repeat would be graded as a wrong reuse.
    A group is named after where its first text appeared ("<pair id>:a" or ":b"), so names
    are unique and stable.

    Returns (text key -> group, number of "different" pairs whose two texts ended up in one
    group because other labels link them). Those conflicts are reported in the pack's meta.
    """
    parent: dict[str, str] = {}
    first_pair: dict[str, str] = {}
    order: dict[str, int] = {}  # when each text was first seen

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for pair_id, text1, text2, same in pairs:
        for side, key in (("a", _key(text1)), ("b", _key(text2))):
            if key not in parent:
                parent[key] = key
                first_pair[key] = f"{pair_id}:{side}"  # unique: pair id + which sentence
                order[key] = len(order)
        if same:
            a, b = find(_key(text1)), find(_key(text2))
            if a != b:  # keep the root seen first, so group names follow file order
                keep, drop = sorted((a, b), key=order.__getitem__)
                parent[drop] = keep
    groups = {key: first_pair[find(key)] for key in parent}
    conflicts = sum(
        1 for _, t1, t2, same in pairs if not same and groups[_key(t1)] == groups[_key(t2)]
    )
    return groups, conflicts


def pairs_to_items(pairs: Iterable[Pair], embedder: Embedder, seed: int = 0) -> list[Item]:
    """Build the two-phase stream: warm-up with every distinct text1, then score every text2.

    The value of each item is its group from group_texts(): the same text, or texts linked by
    "same meaning" labels, share one group. A text1 seen in several pairs is stored once.
    """
    pairs = list(pairs)
    groups, _ = group_texts(pairs)
    stored: set[str] = set()
    warmup: list[tuple[str, str, str]] = []  # item id, text, group
    scored: list[tuple[str, str, str]] = []
    for pair_id, text1, text2, _same in pairs:
        if _key(text1) not in stored:
            stored.add(_key(text1))
            warmup.append((f"{pair_id}:w", text1, groups[_key(text1)]))
        scored.append((f"{pair_id}:q", text2, groups[_key(text2)]))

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
        meta={"pairs": len(pairs), "seed": seed, "label_conflicts": group_texts(pairs)[1]},
        **pack_fields,
    )


def parse_label(value: object, where: str) -> bool:
    """Read a 0/1 label; anything else is a broken file, not a "different" pair."""
    text = str(value).strip()
    if text not in ("0", "1"):
        raise ValueError(f"{where}: label must be 0 or 1, got {value!r}")
    return text == "1"

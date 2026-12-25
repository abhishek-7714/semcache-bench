"""A small made-up stream with hand-built vectors, for tests and demos (no model, no download).

Every item sits at a chosen cosine similarity to its topic's base question, so what a cache
should do at each threshold is known in advance.
"""

from __future__ import annotations

import random

import numpy as np

from semcache_bench.core import Item, Pack, unit

THINGS = (
    "password",
    "username",
    "invoice",
    "subscription",
    "delivery address",
    "profile photo",
    "language setting",
    "backup",
    "library card",
    "parking permit",
    "gym membership",
    "seat booking",
    "newsletter",
    "calendar",
    "voicemail",
    "warranty",
    "loyalty points",
    "meal plan",
    "locker code",
    "printer quota",
)
BASE = "how do i reset my {}"
REWORDINGS = ("what is the way to reset my {}", "{} reset steps please", "i need my {} reset")
TRICKS = ("how do i stop a reset of my {}", "who reset my {}", "how do i reset their {}")

# The ranges overlap on purpose: no threshold gets every rewording without some tricks.
REWORDING_SIMILARITY = (0.99, 0.97, 0.95, 0.93, 0.91, 0.89)
TRICK_SIMILARITY = (0.95, 0.91, 0.87, 0.85, 0.83)


def load(seed: int = 0, topics: int = 20, limit: int | None = None) -> Pack:
    """Build the stream. meta["similarity"] maps item id -> cosine to its topic's base question.

    Half the topics have their base question stored in a warm-up phase. The rest of the stream
    is shuffled: rewordings (same group), an exact repeat in capitals (similarity 1.0), tricks
    (new group each) and the other half's base questions. Different topics have similarity 0.
    """
    rng = random.Random(seed)
    dim = topics * 6  # one axis per topic, plus a private axis for each of its 5 variants
    warmup: list[tuple[str, str, str, np.ndarray, float]] = []
    rest: list[tuple[str, str, str, np.ndarray, float]] = []
    next_axis = topics

    for t in range(topics):
        thing = THINGS[t % len(THINGS)] + (f" {t // len(THINGS) + 1}" if t >= len(THINGS) else "")
        group = f"topic-{t}"
        base = np.zeros(dim)
        base[t] = 1.0

        def near(similarity: float, base: np.ndarray = base) -> np.ndarray:
            nonlocal next_axis
            v = base * similarity
            v[next_axis] = np.sqrt(1.0 - similarity**2)
            next_axis += 1
            return v

        (warmup if t % 2 == 0 else rest).append(
            (f"{group}:base", BASE.format(thing), group, base, 1.0)
        )
        rest.append((f"{group}:repeat", BASE.format(thing).upper(), group, base, 1.0))
        for i, template in enumerate(rng.sample(REWORDINGS, 3)):
            s = rng.choice(REWORDING_SIMILARITY)
            rest.append((f"{group}:reword-{i}", template.format(thing), group, near(s), s))
        for i, template in enumerate(rng.sample(TRICKS, 2)):
            s = rng.choice(TRICK_SIMILARITY)
            item_id = f"{group}:trick-{i}"
            rest.append((item_id, template.format(thing), item_id, near(s), s))

    rng.shuffle(warmup)
    rng.shuffle(rest)
    rows = (warmup + rest)[:limit]
    vectors = unit(np.stack([r[3] for r in rows])) if rows else []
    items = [
        Item(id=r[0], text=r[1], group=r[2], vector=v, scored=i >= len(warmup))
        for i, (r, v) in enumerate(zip(rows, vectors))
    ]
    return Pack(
        name="synthetic",
        use_case="tests only",
        suggested_limit=0.02,
        labels_note="Exact by construction. Made-up text and hand-built vectors.",
        embedding_model="none (hand-built vectors)",
        items=items,
        licence_note="Ours (MIT, committed with the code).",
        meta={"seed": seed, "similarity": {r[0]: r[4] for r in rows}},
    )

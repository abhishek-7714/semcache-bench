"""The scorecard: turn Records into the numbers defined in docs/SPEC.md."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from semcache_bench.core import LIMITS, Record

TIMING_KEYS = (
    "lookup_hit_p50_s",
    "lookup_hit_p95_s",
    "lookup_miss_p50_s",
    "lookup_miss_p95_s",
    "store_p50_s",
    "miss_overhead_p50_s",
)


def _ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None


def score(records: Sequence[Record]) -> dict[str, Any]:
    """Every scorecard number for one run. A number with nothing to divide by is None."""
    records = list(records)
    n = len(records)
    hits = [r for r in records if r.hit]
    misses = [r for r in records if not r.hit]
    reused = len(hits)
    right = sum(r.right for r in hits)
    wrong = reused - right
    could_hit = sum(r.could_hit for r in records)
    store = [r.insert_s for r in misses if r.insert_s is not None]
    overhead = [r.lookup_s + r.insert_s for r in misses if r.insert_s is not None]

    # Reuse rate in each tenth of the scored stream; None for a tenth with no questions.
    curve = []
    for i in range(10):
        part = records[i * n // 10 : (i + 1) * n // 10]
        curve.append(_ratio(sum(r.hit for r in part), len(part)))

    return {
        "n": n,
        "reused": reused,
        "right": right,
        "wrong": wrong,
        "could_hit": could_hit,
        "reuse_rate": _ratio(reused, n),
        "wrong_per_reuse": _ratio(wrong, reused),
        "wrong_per_request": _ratio(wrong, n),
        "precision": _ratio(right, reused),
        "recall": _ratio(right, could_hit),
        "f1": f1(_ratio(right, reused), _ratio(right, could_hit)),
        "repeat_rate": _ratio(could_hit, n),
        "lookup_hit_p50_s": _percentile([r.lookup_s for r in hits], 50),
        "lookup_hit_p95_s": _percentile([r.lookup_s for r in hits], 95),
        "lookup_miss_p50_s": _percentile([r.lookup_s for r in misses], 50),
        "lookup_miss_p95_s": _percentile([r.lookup_s for r in misses], 95),
        "store_p50_s": _percentile(store, 50),
        "miss_overhead_p50_s": _percentile(overhead, 50),
        "warmup_curve": curve,
    }


def f1(precision: float | None, recall: float | None) -> float | None:
    """Harmonic mean of precision and recall; None if either is unknown, 0 if both are 0."""
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def best_f1(sweep_points: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """The sweep point with the highest F1 (ties: higher precision). None if no F1 is known.

    F1 is recomputed from precision and recall, so run files saved before F1 existed work too.
    """
    scored = []
    for p in sweep_points:
        value = f1(p.get("precision"), p.get("recall"))
        if value is not None:
            scored.append({**p, "f1": value})
    if not scored:
        return None
    return max(scored, key=lambda p: (p["f1"], p["precision"]))


def wilson_upper(wrong: int, n: int, z: float = 1.96) -> float | None:
    """Upper end of the Wilson interval for wrong/n, so small samples are not over-trusted."""
    if n <= 0:
        return None
    p = wrong / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z2 / n))


def headline(
    sweep_points: Iterable[dict[str, Any]], limits: Iterable[float] = LIMITS
) -> dict[float, dict[str, Any] | None]:
    """For each error limit, the sweep point with the highest reuse rate that stays within it.

    A point that reused nothing served no wrong answer, so it qualifies with reuse rate 0.
    Ties go to fewer errors, then to the stricter threshold. None means no point qualifies.
    Each result is the whole point plus "wilson_upper" (None when nothing was reused).
    """
    points = [p for p in sweep_points if p["reuse_rate"] is not None]
    result: dict[float, dict[str, Any] | None] = {}
    for limit in limits:
        ok = [p for p in points if p["reused"] == 0 or p["wrong_per_reuse"] <= limit]
        if not ok:
            result[limit] = None
            continue
        best = max(
            ok,
            key=lambda p: (
                p["reuse_rate"],
                -(p["wrong_per_reuse"] or 0.0),
                p["threshold"] if p["threshold"] is not None else 0.0,
            ),
        )
        result[limit] = {**best, "wilson_upper": wilson_upper(best["wrong"], best["reused"])}
    return result

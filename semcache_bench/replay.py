"""Replay a pack's stream through a cache and record what happened (see docs/SPEC.md)."""

from __future__ import annotations

import hashlib
import inspect
import platform
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict
from typing import Any

import numpy as np

from semcache_bench import metrics
from semcache_bench.core import THRESHOLDS, AdapterMake, Item, Pack, Record, unit


class UnitCheckError(RuntimeError):
    """The adapter does not convert a cosine threshold to its tool's unit correctly."""


def run(
    pack: Pack,
    make: AdapterMake,
    threshold: float,
    options: dict[str, Any] | None = None,
    workdir: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[Record]:
    """Replay the stream once through a fresh cache and return one Record per scored item.

    `progress(done, total)` is called after every item, if given (callers throttle printing).

    Warm-up items are only stored. `could_hit` means the item's group appeared earlier in the
    stream, whatever this cache did with it. So every cache faces the same chances and recall is
    comparable across caches (a wrong reuse that kept a group out of the cache counts against it).
    """
    cache = make(threshold, workdir=workdir, **(options or {}))
    records: list[Record] = []
    seen: set[str] = set()
    total = len(pack.items)
    try:
        for done, item in enumerate(pack.items, 1):
            if progress is not None:
                progress(done, total)
            if not item.scored:
                cache.insert(item.text, item.group, item.vector)
                seen.add(item.group)
                continue
            could_hit = item.group in seen
            start = time.perf_counter()
            served = cache.lookup(item.text, item.vector)
            lookup_s = time.perf_counter() - start
            insert_s = None
            if served is None:
                start = time.perf_counter()
                cache.insert(item.text, item.group, item.vector)
                insert_s = time.perf_counter() - start
            seen.add(item.group)
            records.append(Record(item.id, item.group, could_hit, served, lookup_s, insert_s))
    finally:
        cache.close()
    return records


def check_units(make: AdapterMake, options: dict[str, Any] | None) -> None:
    """Prove the threshold is read as cosine similarity: 0.93 hits at 0.92, misses at 0.94.

    Without this, a tool that thinks in distances (or a rescaled score) would be swept at the
    wrong settings and compared unfairly. Adapters opt out with CHECK_UNITS = False.
    """
    if not getattr(inspect.getmodule(make), "CHECK_UNITS", True):
        return
    stored = np.zeros(8, dtype=np.float32)
    stored[0] = 1.0
    asked = np.zeros(8, dtype=np.float32)
    asked[0], asked[1] = 0.93, np.sqrt(1 - 0.93**2)
    asked = unit(asked)[0]
    for threshold, should_hit in ((0.92, True), (0.94, False)):
        with tempfile.TemporaryDirectory() as folder:
            cache = make(threshold, workdir=folder, **(options or {}))
            try:
                cache.insert("how do i reset my password", "unit-check", stored)
                served = cache.lookup("how can i reset my password", asked)
            finally:
                cache.close()
        expected = "unit-check" if should_hit else None
        if served != expected:
            raise UnitCheckError(
                f"unit check failed: two vectors with cosine 0.93 at threshold {threshold} "
                f"should {'hit' if should_hit else 'miss'}, but lookup returned {served!r}. "
                "Check how the adapter converts the cosine threshold to the tool's unit."
            )


def _reference_records(pack: Pack, reuse: bool) -> list[Record]:
    records: list[Record] = []
    seen: set[str] = set()
    for item in pack.items:
        if item.scored:
            could_hit = item.group in seen
            served = item.group if reuse and could_hit else None
            insert_s = 0.0 if served is None else None
            records.append(Record(item.id, item.group, could_hit, served, 0.0, insert_s))
        seen.add(item.group)
    return records


def oracle_records(pack: Pack) -> list[Record]:
    """The ceiling: reuse exactly when the group was seen before, never wrong. Timing is 0."""
    return _reference_records(pack, reuse=True)


def none_records(pack: Pack) -> list[Record]:
    """The floor: never reuse. Timing is 0."""
    return _reference_records(pack, reuse=False)


def fingerprint(items: Iterable[Item]) -> str:
    """Short hash of the stream, so reports never put different streams in one table."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(repr((item.id, item.text, item.group, item.scored)).encode())
        digest.update(np.asarray(item.vector, dtype=np.float32).tobytes())
    return digest.hexdigest()[:12]


def pack_info(pack: Pack) -> dict[str, Any]:
    """The pack facts a report header needs (everything except the items themselves)."""
    info = {key: value for key, value in asdict(_without_items(pack)).items() if key != "items"}
    info["n_items"] = len(pack.items)
    info["fingerprint"] = fingerprint(pack.items)
    return info


def _without_items(pack: Pack) -> Pack:
    # asdict() deep-copies every field; dropping the items first keeps large packs cheap.
    return Pack(**{**pack.__dict__, "items": []})


def machine_info() -> dict[str, str]:
    """Where the timings were measured."""
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }


def sweep(
    pack: Pack,
    adapter_module: Any,
    variant: str,
    thresholds: Iterable[float] = THRESHOLDS,
    workdir: str | None = None,
    keep_records: bool = False,
    progress: Callable[[int, int, float, int, int], None] | None = None,
) -> dict[str, Any]:
    """Run one adapter setting over all thresholds and return plain, JSON-ready data.

    Every threshold gets its own empty scratch folder (under `workdir` if given), so a cache
    that saves to disk cannot carry entries from one run into the next.
    `progress(step, steps, threshold, done, total)` reports where the sweep is, if given.
    """
    options = dict(adapter_module.VARIANTS[variant])
    make = adapter_module.make
    checked = getattr(adapter_module, "CHECK_UNITS", True)
    if checked:
        check_units(make, options)
    native = getattr(adapter_module, "native", None)
    points = []
    thresholds = list(thresholds)
    for step, threshold in enumerate(thresholds, 1):
        tick = None
        if progress is not None:

            def tick(done, total, step=step, threshold=threshold):
                progress(step, len(thresholds), threshold, done, total)

        with tempfile.TemporaryDirectory(dir=workdir) as folder:
            records = run(pack, make, threshold, options, workdir=folder, progress=tick)
        point: dict[str, Any] = {"threshold": threshold}
        if native is not None:
            point["native"] = native(threshold)
        point.update(metrics.score(records))
        if keep_records:
            point["records"] = [asdict(record) for record in records]
        points.append(point)
    return {
        "cache": adapter_module.NAME,
        "variant": variant,
        "options": options,
        "version": str(adapter_module.VERSION()),
        "units_checked": bool(checked),
        "pack": pack_info(pack),
        "machine": machine_info(),
        "points": points,
    }


def reference_runs(pack: Pack) -> list[dict[str, Any]]:
    """The oracle and none rows in the same shape as sweep() results."""
    info = pack_info(pack)
    machine = machine_info()
    runs = []
    for name, records in (("none", none_records(pack)), ("oracle", oracle_records(pack))):
        point = {"threshold": None, **metrics.score(records)}
        for key in metrics.TIMING_KEYS:
            point[key] = None  # nothing was measured, so do not report zeros as speed
        runs.append(
            {
                "cache": name,
                "variant": "reference",
                "options": {},
                "version": "-",
                "units_checked": False,
                "pack": info,
                "machine": machine,
                "points": [point],
            }
        )
    return runs

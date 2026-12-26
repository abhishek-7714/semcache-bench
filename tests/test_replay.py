"""Replay rules, with a tiny in-test cosine cache and made-up vectors."""

from typing import ClassVar

import numpy as np
import pytest

from semcache_bench import replay
from semcache_bench.core import Item, Pack, unit


class Cosine:
    """Nearest stored vector at or above the threshold."""

    closed = 0

    def __init__(self, threshold, workdir=None, scale=1.0):
        self.threshold = threshold * scale
        self.rows = []

    def lookup(self, text, vector):
        scored = [(float(vector @ v), value) for v, value in self.rows]
        best = max(scored, key=lambda row: row[0], default=None)
        return best[1] if best and best[0] >= self.threshold else None

    def insert(self, text, value, vector):
        self.rows.append((vector, value))

    def close(self):
        Cosine.closed += 1


class Adapter:
    NAME = "tiny"
    VARIANTS: ClassVar = {"default": {}, "loose": {"scale": 0.5}}
    make = Cosine

    @staticmethod
    def VERSION():
        return "0.0"

    @staticmethod
    def native(cosine):
        return 1 - cosine


def item(name, group, vector, scored=True):
    return Item(name, f"question {name}", group, unit(vector)[0], scored)


def pack(items):
    return Pack("tiny", "tests", 0.02, "made up", "hand-made", items)


STREAM = [
    item("w", "a", [1, 0, 0], scored=False),
    item("1", "a", [1, 0.01, 0]),  # right hit
    item("2", "b", [1, 0, 0.01]),  # wrong hit: b is not stored, but it has now been seen
    item("3", "b", [0, 1, 0]),  # miss, yet b could have hit (seen at 2): counts against recall
    item("4", "b", [0, 1, 0.01]),  # right hit
    item("5", "c", [0, 0, 1]),  # miss
]


def test_run_grades_hits_and_could_hit():
    before = Cosine.closed
    records = replay.run(pack(STREAM), Cosine, 0.9)
    assert [r.id for r in records] == ["1", "2", "3", "4", "5"]  # warm-up row not scored
    assert [r.served for r in records] == ["a", "a", None, "b", None]
    assert [r.right for r in records] == [True, False, False, True, False]
    assert [r.could_hit for r in records] == [True, False, True, True, False]  # same as oracle
    assert [r.insert_s is None for r in records] == [True, True, False, True, False]
    assert all(r.lookup_s >= 0 for r in records)
    assert Cosine.closed == before + 1


def test_reference_rows():
    oracle = replay.oracle_records(pack(STREAM))
    assert [r.served for r in oracle] == ["a", None, "b", "b", None]
    assert all(r.right for r in oracle if r.hit)
    none = replay.none_records(pack(STREAM))
    assert not any(r.hit for r in none)
    assert [r.could_hit for r in none] == [r.could_hit for r in oracle]
    assert all(r.lookup_s == 0 for r in oracle + none)


def test_check_units_accepts_cosine_and_rejects_other_units():
    replay.check_units(Cosine, {})
    with pytest.raises(replay.UnitCheckError, match="should hit"):
        replay.check_units(Cosine, {"scale": 1.05})
    with pytest.raises(replay.UnitCheckError, match="should miss"):
        replay.check_units(Cosine, {"scale": 0.5})


def test_check_units_skipped_by_module_flag(monkeypatch):
    monkeypatch.setitem(globals(), "CHECK_UNITS", False)
    replay.check_units(Cosine, {"scale": 0.5})


def test_sweep_returns_plain_points(tmp_path):
    result = replay.sweep(pack(STREAM), Adapter, "default", (0.9, 0.99999), str(tmp_path))
    assert [p["threshold"] for p in result["points"]] == [0.9, 0.99999]
    assert result["points"][0]["native"] == pytest.approx(0.1)
    assert result["points"][0]["wrong"] == 1
    assert "records" not in result["points"][0]
    assert result["pack"]["n_items"] == 6 and "items" not in result["pack"]
    assert list(tmp_path.iterdir()) == []  # scratch folders are removed
    kept = replay.sweep(pack(STREAM), Adapter, "default", (0.9,), keep_records=True)
    assert len(kept["points"][0]["records"]) == 5


def test_sweep_fails_on_bad_units():
    with pytest.raises(replay.UnitCheckError):
        replay.sweep(pack(STREAM), Adapter, "loose", (0.9,))


def test_fingerprint_changes_with_the_stream():
    other = STREAM[:-1] + [item("5", "c", np.array([0, 0.1, 1]))]
    assert replay.fingerprint(STREAM) != replay.fingerprint(other)
    assert replay.fingerprint(STREAM) == replay.fingerprint(list(STREAM))


def test_sweep_reports_progress():
    import types

    seen = []
    module = types.SimpleNamespace(
        NAME="cos", VARIANTS={"default": {}}, make=Cosine, VERSION=lambda: "1", CHECK_UNITS=False
    )
    replay.sweep(
        pack(STREAM), module, "default", thresholds=(0.9, 0.95), progress=lambda *a: seen.append(a)
    )
    assert seen[0] == (1, 2, 0.9, 1, len(STREAM))
    assert seen[-1] == (2, 2, 0.95, len(STREAM), len(STREAM))

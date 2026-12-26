import pytest

from semcache_bench import metrics
from semcache_bench.core import Record


def hit(served, group="g", could=True, t=0.001):
    return Record("x", group, could, served, t, None)


def miss(could=False, t=0.002, store=0.003):
    return Record("x", "g", could, None, t, store)


def test_score_numbers():
    s = metrics.score([hit("g"), hit("other", could=False), miss(could=True), miss()])
    assert (s["n"], s["reused"], s["right"], s["wrong"], s["could_hit"]) == (4, 2, 1, 1, 2)
    assert s["reuse_rate"] == 0.5
    assert s["wrong_per_reuse"] == 0.5
    assert s["wrong_per_request"] == 0.25
    assert s["precision"] == 0.5
    assert s["recall"] == 0.5
    assert s["repeat_rate"] == 0.5
    assert s["lookup_hit_p50_s"] == pytest.approx(0.001)
    assert s["lookup_miss_p95_s"] == pytest.approx(0.002)
    assert s["store_p50_s"] == pytest.approx(0.003)
    assert s["miss_overhead_p50_s"] == pytest.approx(0.005)


def test_warmup_curve_has_ten_tenths():
    s = metrics.score([miss()] * 10 + [hit("g")] * 10)
    assert s["warmup_curve"] == [0.0] * 5 + [1.0] * 5


def test_zero_divisions_are_none():
    empty = metrics.score([])
    assert empty["n"] == 0
    for key in ("reuse_rate", "wrong_per_reuse", "wrong_per_request", "recall", "repeat_rate"):
        assert empty[key] is None
    assert empty["warmup_curve"] == [None] * 10
    no_hits = metrics.score([miss()])
    assert no_hits["wrong_per_reuse"] is None and no_hits["precision"] is None
    assert no_hits["recall"] is None and no_hits["lookup_hit_p50_s"] is None
    assert metrics.score([hit("g")])["store_p50_s"] is None


def test_wilson_upper():
    assert metrics.wilson_upper(0, 0) is None
    assert metrics.wilson_upper(0, 100) == pytest.approx(0.03699, abs=1e-4)
    assert metrics.wilson_upper(5, 100) == pytest.approx(0.11175, abs=1e-4)
    assert metrics.wilson_upper(10, 10) == pytest.approx(1.0)


def point(threshold, reused, wrong, n=1000):
    return {
        "threshold": threshold,
        "reused": reused,
        "wrong": wrong,
        "reuse_rate": reused / n,
        "wrong_per_reuse": wrong / reused if reused else None,
    }


def test_headline_picks_best_point_within_each_limit():
    points = [point(0.80, 600, 60), point(0.90, 400, 4), point(0.95, 200, 0)]
    heads = metrics.headline(points)
    assert heads[0.005]["threshold"] == 0.95
    assert heads[0.01]["threshold"] == 0.90  # exactly 1% is within 1%
    assert heads[0.05]["threshold"] == 0.90  # 10% at 0.80 is over every limit
    assert heads[0.01]["wilson_upper"] == pytest.approx(metrics.wilson_upper(4, 400))


def test_headline_none_when_nothing_qualifies_and_zero_reuse_qualifies():
    assert metrics.headline([point(0.8, 10, 5)], (0.01,))[0.01] is None
    quiet = metrics.headline([point(0.8, 10, 5), point(0.98, 0, 0)], (0.01,))[0.01]
    assert quiet["reuse_rate"] == 0 and quiet["wilson_upper"] is None


def test_headline_tie_prefers_fewer_errors_then_stricter_threshold():
    points = [point(0.8, 100, 1), point(0.9, 100, 0), point(0.95, 100, 0)]
    assert metrics.headline(points, (0.05,))[0.05]["threshold"] == 0.95


def test_f1_and_best_f1():
    from semcache_bench.metrics import best_f1, f1

    assert f1(None, 0.5) is None and f1(0.0, 0.0) == 0.0
    assert f1(0.5, 0.5) == 0.5
    points = [
        {"threshold": 0.9, "precision": 0.6, "recall": 0.6},  # F1 0.6
        {"threshold": 0.95, "precision": 0.9, "recall": 0.45},  # F1 0.6, higher precision wins
        {"threshold": 0.98, "precision": None, "recall": 0.0},
    ]
    assert best_f1(points)["threshold"] == 0.95
    assert best_f1([{"threshold": 0.9, "precision": None, "recall": None}]) is None

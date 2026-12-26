import json
from typing import ClassVar

import pytest

from semcache_bench import replay, report
from semcache_bench.core import Item, Pack, unit


class Always:
    """Reuses the first stored value for everything, so it makes wrong reuses."""

    def __init__(self, threshold, workdir=None):
        self.value = None

    def lookup(self, text, vector):
        return self.value

    def insert(self, text, value, vector):
        self.value = self.value or value

    def close(self):
        pass


class Adapter:
    NAME = "always"
    VARIANTS: ClassVar = {"default": {}}
    CHECK_UNITS = False
    make = Always

    @staticmethod
    def VERSION():
        return "9.9"


def pack(name="demo", groups="abab", limit=0.02):
    items = [Item(str(i), f"q{i}", g, unit([1, i])[0]) for i, g in enumerate(groups)]
    return Pack(name, "a | pipe", limit, "made up labels", "hand-made", items, "ours")


def save(folder, p):
    for result in replay.reference_runs(p):
        report.write_run(result, folder)
    report.write_run(replay.sweep(p, Adapter, "default", (0.9, 0.95)), folder)


def test_report_has_header_rows_and_both_error_columns(tmp_path):
    save(tmp_path / "runs", pack())
    (tmp_path / "runs" / "junk.json").write_text("{not json")
    written = report.write_reports(tmp_path / "runs", tmp_path / "out")
    assert sorted(p.name for p in written) == ["demo.json", "demo.md"]
    text = (tmp_path / "out" / "demo.md").read_text()
    for expected in (
        "## Precision / recall",
        "## Best F1",
        "wrong per request",
        "| F1 |",
        "Repeat rate: 50.0% of 4",
        "Embedding model: hand-made",
        "made up labels",
        "always 9.9",
        "Machine: ",
        "### always (default)",
        "lookup hit p50/p95 ms",
    ):
        assert expected in text
    names = [line.split("|")[1].strip() for line in text.splitlines() if line.startswith("| ")]
    assert names[1:4] == ["none", "oracle", "always"]
    data = json.loads((tmp_path / "out" / "demo.json").read_text())
    assert [r["cache"] for r in data["rows"]] == ["none", "oracle", "always"]
    assert data["rows"][1]["headline"]["0.005"]["reuse_rate"] == 0.5
    assert data["rows"][2]["headline"]["0.05"] is None  # two of its three reuses are wrong
    assert data["rows"][1]["points"][0]["lookup_miss_p50_s"] is None


def test_precision_recall_cells_and_best_f1(tmp_path):
    save(tmp_path, pack())
    report.write_reports(tmp_path, tmp_path / "out")
    data = json.loads((tmp_path / "out" / "demo.json").read_text())
    always = next(r for r in data["rows"] if r["cache"] == "always")
    best = always["best_f1"]
    assert best["precision"] == pytest.approx(1 / 3) and best["recall"] == pytest.approx(0.5)
    assert best["f1"] == pytest.approx(0.4)  # 2 * (1/3) * (1/2) / (1/3 + 1/2)
    oracle = next(r for r in data["rows"] if r["cache"] == "oracle")
    assert oracle["best_f1"]["f1"] == 1.0
    text = (tmp_path / "out" / "demo.md").read_text()
    assert "33.3% / 50.0%" in text and "0.400" in text


def test_packs_and_different_streams_are_never_mixed(tmp_path):
    save(tmp_path / "a", pack("one"))
    save(tmp_path / "a", pack("two"))
    save(tmp_path / "b", pack("one", groups="aaaa"))
    for path in (tmp_path / "b").glob("*.json"):
        (tmp_path / "a" / f"other-{path.name}").write_text(path.read_text())
    written = report.write_reports(tmp_path / "a", tmp_path / "out")
    markdown = sorted(p.name for p in written if p.suffix == ".md")
    assert len(markdown) == 3
    assert markdown[-1] == "two.md" and all(n.startswith("one-") for n in markdown[:2])


def _fake_run(tmp_path, fingerprint, name="demo"):
    from semcache_bench.report import RUN_FORMAT

    run = {
        "format": RUN_FORMAT,
        "cache": "c",
        "variant": "v",
        "pack": {"name": name, "fingerprint": fingerprint},
        "points": [],
    }
    path = tmp_path / f"{len(list(tmp_path.glob('*.json')))}.json"
    path.write_text(json.dumps(run))
    return path


def test_same_pack_other_stream_does_not_overwrite(tmp_path):
    from semcache_bench import report as rep

    base = {"cache": "c", "variant": "v", "points": []}
    a = rep.write_run({**base, "pack": {"name": "synthetic", "fingerprint": "aaaaaa"}}, tmp_path)
    b = rep.write_run({**base, "pack": {"name": "synthetic", "fingerprint": "bbbbbb"}}, tmp_path)
    assert a != b and a.exists() and b.exists()


def test_bad_fingerprints_are_refused(tmp_path):
    from semcache_bench import report as rep

    bad = {
        "cache": "c",
        "variant": "v",
        "points": [],
        "pack": {"name": "d", "fingerprint": "x/../y"},
    }
    with pytest.raises(ValueError):
        rep.write_run(bad, tmp_path)
    runs = tmp_path / "runs"
    runs.mkdir()
    _fake_run(runs, "x/../../victim")
    loaded, skipped = rep.load_runs(runs)
    assert loaded == [] and skipped == ["0.json"]

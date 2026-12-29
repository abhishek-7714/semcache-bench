"""CLI with a fake pack and a fake cache written into a temporary package."""

import importlib
import json
import sys

import pytest

from semcache_bench import cli

PACK = """
from semcache_bench.core import Item, Pack, unit

def load(copies=2, label="x"):
    items = [Item(str(i), "hello", "g", unit([1, 0])[0]) for i in range(copies)]
    return Pack("fake", label, 0.02, "made up", "hand-made", items)
"""

ADAPTER = """
NAME = "fake-cache"
VARIANTS = {"default": {}, "other": {}}
CHECK_UNITS = False

class make:
    def __init__(self, threshold, workdir=None):
        self.seen = {}

    def lookup(self, text, vector):
        return self.seen.get(text)

    def insert(self, text, value, vector):
        self.seen[text] = value

    def close(self):
        pass

def VERSION():
    return "1.0"
"""


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    for package, files in (
        ("fake_packs", {"fake": PACK}),
        ("fake_adapters", {"fake_cache": ADAPTER, "broken": "import not_a_real_module_xyz"}),
    ):
        folder = tmp_path / package
        folder.mkdir()
        (folder / "__init__.py").write_text("")
        for name, source in files.items():
            (folder / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(cli, "PACKS_PKG", "fake_packs")
    monkeypatch.setattr(cli, "ADAPTERS_PKG", "fake_adapters")
    importlib.invalidate_caches()
    yield tmp_path
    for name in [m for m in sys.modules if m.startswith(("fake_packs", "fake_adapters"))]:
        del sys.modules[name]


def test_list_shows_modules_and_import_errors(fakes, capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "fake-cache  (settings: default, other)" in out
    assert "  fake\n" in out
    assert "broken  [import failed: ModuleNotFoundError" in out


def test_run_then_report(fakes):
    runs, out = fakes / "runs", fakes / "reports"
    argv = ["run", "--pack", "fake", "--pack-arg", "copies=4", "--pack-arg", "label=demo"]
    argv += ["--cache", "fake-cache", "--thresholds", "0.90,0.92", "--out", str(runs)]
    assert cli.main(argv) == 0
    names = sorted(p.name for p in runs.iterdir())
    mark = names[0].split("__")[1]  # the stream fingerprint is part of every file name
    assert names == [
        f"fake__{mark}__fake-cache__default.json",
        f"fake__{mark}__fake-cache__other.json",
        f"fake__{mark}__none__reference.json",
        f"fake__{mark}__oracle__reference.json",
    ]
    saved = json.loads((runs / f"fake__{mark}__fake-cache__default.json").read_text())
    assert saved["pack"]["fingerprint"] == mark
    assert [p["threshold"] for p in saved["points"]] == [0.9, 0.92]
    assert saved["points"][0]["n"] == 4 and saved["pack"]["use_case"] == "demo"
    assert cli.main(["report", "--runs", str(runs), "--out", str(out)]) == 0
    assert "fake-cache" in (out / "fake.md").read_text()


def test_variant_picks_one_setting(fakes):
    argv = ["run", "--pack", "fake", "--cache", "fake_cache", "--variant", "other"]
    assert cli.main(argv + ["--thresholds", "0.9", "--out", str(fakes / "r")]) == 0
    names = [p.name for p in (fakes / "r").glob("*__fake-cache__*.json")]
    assert len(names) == 1 and names[0].endswith("__fake-cache__other.json")


def test_errors_are_reported(fakes, capsys):
    base = ["run", "--pack", "fake", "--out", str(fakes / "r")]
    assert cli.main(base + ["--cache", "nope"]) == 1
    assert "failed to import: broken" in capsys.readouterr().err
    assert cli.main(base + ["--cache", "fake-cache", "--variant", "nope"]) == 1
    (fakes / "fake_adapters" / "missing.py").write_text(
        "VARIANTS = {'default': {}}\nCHECK_UNITS = False\n"
        "def make(t, workdir=None):\n    import not_installed_xyz\n"
    )
    importlib.invalidate_caches()
    capsys.readouterr()
    assert cli.main(base + ["--cache", "missing"]) == 1
    assert "not_installed_xyz" in capsys.readouterr().err
    assert cli.main(["report", "--runs", str(fakes), "--out", str(fakes / "o")]) == 1
    with pytest.raises(SystemExit):
        cli.main(base + ["--cache", "fake-cache", "--pack-arg", "novalue"])

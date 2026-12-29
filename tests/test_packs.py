"""Pack loaders against small made-up files; no downloads and no real model."""

import csv
import hashlib
import json
import sys
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest

from semcache_bench import download, packs
from semcache_bench.core import unit
from semcache_bench.packs import byo, mqp, paws, qqp, synthetic, vcache_lmarena, vcache_search
from semcache_bench.packs._pairs import pairs_to_items

FIXTURES = Path(__file__).parent / "fixtures"


class FakeEmbedder:
    """Deterministic vectors from a hash of the text; records its batches."""

    name = "fake"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return unit([list(hashlib.sha256(t.encode()).digest()[:3]) for t in texts])


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not download")

    monkeypatch.setattr(download, "fetch", refuse)


def check(pack):
    assert pack.licence_note and pack.labels_note and pack.embedding_model
    for item in pack.items:
        assert item.vector.dtype == np.float32
        assert np.linalg.norm(item.vector) == pytest.approx(1.0, abs=1e-5)
    assert len({i.id for i in pack.items}) == len(pack.items)


def test_pairs_to_items_groups_phases_and_seed():
    pairs = [(f"p{i}", f"a{i}", f"b{i}", i % 2 == 0) for i in range(10)]
    embedder = FakeEmbedder()
    items = pairs_to_items(pairs, embedder, seed=3)
    assert len(embedder.calls) == 1
    assert [i.scored for i in items] == [False] * 10 + [True] * 10
    by_text = {i.text: i for i in items}
    for i in range(10):
        assert by_text[f"a{i}"].group == f"p{i}:a"
        assert by_text[f"b{i}"].group == (f"p{i}:a" if i % 2 == 0 else f"p{i}:b")
    order = [i.text for i in items]
    assert order == [i.text for i in pairs_to_items(pairs, FakeEmbedder(), seed=3)]
    assert order != [i.text for i in pairs_to_items(pairs, FakeEmbedder(), seed=4)]


def test_repeated_first_sentence_is_stored_once():
    pairs = [("p0", "q", "other", False), ("p1", "q", "same", True)]
    items = pairs_to_items(pairs, FakeEmbedder())
    assert [i.text for i in items if not i.scored] == ["q"]
    groups = {i.text: i.group for i in items}
    assert groups == {"q": "p0:a", "other": "p0:b", "same": "p0:a"}


def test_identical_text_shares_a_group_and_labels_chain():
    from semcache_bench.packs._pairs import _key, group_texts

    pairs = [
        ("p0", "x", "y", True),  # x ~ y
        ("p1", "z", "y", True),  # z ~ y, so x ~ z through the shared text y
        ("p2", "w", "x", False),  # w differs from x
        ("p3", " x ", "w", False),  # the same text x again (outer spaces ignored)
        ("p4", "z", "x", False),  # contradicts the chain: a label conflict
    ]
    groups, conflicts = group_texts(pairs)
    assert groups[_key("x")] == groups[_key("y")] == groups[_key("z")] == "p0:a"
    assert groups[_key("w")] == "p2:a"
    assert conflicts == 1
    items = pairs_to_items(pairs, FakeEmbedder())
    scored = {i.id: i.group for i in items if i.scored}
    assert scored["p3:q"] == "p2:a"  # "w" reused from storage would be right, not wrong


@pytest.mark.parametrize(
    "module, fixture, limit_at_two, pairs, warmup",
    [
        (mqp, "mqp.csv", 0.005, 4, 2),
        (paws, "paws_test.tsv", 0.01, 3, 3),
        (qqp, "qqp.tsv", 0.02, 3, 2),
    ],
)
def test_pair_packs(module, fixture, limit_at_two, pairs, warmup):
    pack = module.load(embedder=FakeEmbedder(), path=FIXTURES / fixture)
    check(pack)
    assert pack.suggested_limit == limit_at_two
    assert pack.embedding_model == "fake"
    assert sum(i.scored for i in pack.items) == pairs
    assert sum(not i.scored for i in pack.items) == warmup
    short = module.load(embedder=FakeEmbedder(), path=FIXTURES / fixture, limit=1)
    assert [i.scored for i in short.items] == [False, True]
    assert short.items[1].group == short.items[0].group  # first fixture pair is "same"


def test_paws_keeps_quote_marks_and_reads_archive(tmp_path):
    archive = tmp_path / "paws.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(FIXTURES / "paws_test.tsv", arcname="final/test.tsv")
    pairs = paws.read_pairs(archive)
    assert pairs == paws.read_pairs(FIXTURES / "paws_test.tsv")
    assert '"red"' in pairs[0][1]
    with pytest.raises(ValueError, match="no dev.tsv"):
        paws.read_pairs(archive, split="dev")


def test_mqp_header_is_skipped_and_bad_label_fails(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("dr_id,question_1,question_2,label\n1,a,b,1\n")
    assert mqp.read_pairs(path) == [("mqp-1", "a", "b", True)]
    path.write_text("1,a,b,yes\n")
    with pytest.raises(ValueError, match="label"):
        mqp.read_pairs(path)


def test_byo(tmp_path):
    embedder = FakeEmbedder()
    pack = byo.load(path=FIXTURES / "byo.jsonl", embedder=embedder)
    check(pack)
    assert [i.id for i in pack.items] == ["q1", "q2", "q3"]
    assert [i.scored for i in pack.items] == [False, True, True]
    assert [i.group for i in pack.items] == ["g1", "g1", "g2"]
    assert embedder.calls == [["how do i repot a fern"]]
    assert pack.embedding_model.startswith("mixed")
    assert len(byo.load(path=FIXTURES / "byo.jsonl", limit=2).items) == 2
    with pytest.raises(ValueError, match="pass an embedder"):
        byo.load(path=FIXTURES / "byo.jsonl")


class FakeParquetFile:
    """Stands in for pyarrow: the "parquet" file is JSON holding columns."""

    def __init__(self, path):
        self.data = json.loads(Path(path).read_text())

    def iter_batches(self, batch_size, columns):
        data = {c: self.data[c] for c in columns}
        yield types.SimpleNamespace(to_pydict=lambda: data)


@pytest.fixture
def fake_pyarrow(monkeypatch):
    pq = types.ModuleType("pyarrow.parquet")
    pq.ParquetFile = FakeParquetFile
    pa = types.ModuleType("pyarrow")
    pa.parquet = pq
    monkeypatch.setitem(sys.modules, "pyarrow", pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)


@pytest.mark.parametrize(
    "module, fixture, ids, groups",
    [
        (vcache_search, "vcache_search_rows.json", ["11", "12", "13"], ["5", "9", "5"]),
        (vcache_lmarena, "vcache_lmarena_rows.json", ["1", "2"], ["70", "70"]),
    ],
)
def test_vcache_packs(fake_pyarrow, module, fixture, ids, groups):
    pack = module.load(path=FIXTURES / fixture)
    check(pack)
    assert [i.id for i in pack.items] == ids
    assert [i.group for i in pack.items] == groups
    assert all(i.scored for i in pack.items)
    assert [i.id for i in module.load(path=FIXTURES / fixture, limit=1).items] == ids[:1]


@pytest.mark.parametrize(
    "module, group_column", [(vcache_search, "id_set"), (vcache_lmarena, "ID_Set")]
)
def test_vcache_real_parquet(tmp_path, module, group_column):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "t.parquet"
    columns = {"id": [1], group_column: [2], "prompt": ["hi"], "emb_gte": ["[3.0, 4.0]"]}
    pq.write_table(pa.table(columns), path)
    assert module.load(path=path).items[0].group == "2"


def test_qqp_parquet(fake_pyarrow, tmp_path):
    path = tmp_path / "q.parquet"
    path.write_text(json.dumps({"question1": ["a", "c"], "question2": ["b", "d"], "label": [1, 0]}))
    assert qqp.read_pairs(path) == [("qqp-0", "a", "b", True), ("qqp-1", "c", "d", False)]
    assert len(qqp.read_pairs(path, limit=1)) == 1


@pytest.mark.parametrize("module", [mqp, paws, qqp, vcache_search, vcache_lmarena])
def test_without_path_the_loader_fetches(monkeypatch, module):
    seen = {}

    class Stop(Exception):
        pass

    def fake_fetch(url, filename, sha256=None, licence_note=""):
        seen.update(url=url, filename=filename, licence_note=licence_note)
        raise Stop

    monkeypatch.setattr(download, "fetch", fake_fetch)
    with pytest.raises(Stop):
        module.load()
    # paws builds its URL and file name from the split (default "test")
    url, filename = module.URL.format(split="test"), module.FILENAME.format(split="test")
    assert seen == {"url": url, "filename": filename, "licence_note": module.LICENCE}


def test_synthetic_similarities_are_as_stated():
    pack = synthetic.load(seed=1)
    check(pack)
    similarity = pack.meta["similarity"]
    items = {i.id: i for i in pack.items}
    for item in pack.items:
        base = items[item.id.split(":")[0] + ":base"]
        assert float(item.vector @ base.vector) == pytest.approx(similarity[item.id], abs=1e-5)
    assert float(items["topic-0:base"].vector @ items["topic-1:base"].vector) == 0.0
    scored = [i.scored for i in pack.items]
    assert scored == sorted(scored) and scored.count(False) == 10
    assert [i.id for i in synthetic.load(seed=1).items] == [i.id for i in pack.items]
    assert [i.id for i in synthetic.load(seed=2).items] != [i.id for i in pack.items]
    assert len(synthetic.load(limit=5).items) == 5
    check(synthetic.load(topics=45))


def test_registry():
    assert packs.load("synthetic", topics=2).name == "synthetic"
    with pytest.raises(ValueError, match="unknown pack"):
        packs.load("nope")


def test_qqp_csv(tmp_path):
    path = tmp_path / "q.csv"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([["question1", "question2", "label"], ["a,x", "b", "0"]])
    assert qqp.read_pairs(path) == [("qqp-0", "a,x", "b", False)]


def test_paws_reads_parquet_copy(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table(
        {
            "id": [1, 2],
            "sentence1": ["Ann flew from Oslo to Rome .", "The kettle is blue ."],
            "sentence2": ["Ann flew from Rome to Oslo .", "The blue kettle ."],
            "label": [0, 1],
        }
    )
    path = tmp_path / "paws.parquet"
    pq.write_table(table, path)
    assert paws.read_pairs(path) == [
        ("paws-1", "Ann flew from Oslo to Rome .", "Ann flew from Rome to Oslo .", False),
        ("paws-2", "The kettle is blue .", "The blue kettle .", True),
    ]
    assert len(paws.read_pairs(path, limit=1)) == 1


@pytest.mark.parametrize(
    "vector, message",
    [([], "non-empty"), ([0, 0, 0], "all zeros"), ([1, float("inf"), 0], "infinite")],
)
def test_byo_rejects_bad_vectors(tmp_path, vector, message):
    path = tmp_path / "bad.jsonl"
    rows = [
        {"id": "ok", "text": "fine", "group": "g", "vector": [1, 0, 0]},
        {"id": "bad", "text": "broken", "group": "g", "vector": vector},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match=message) as err:
        byo.load(path)
    assert "'bad'" in str(err.value)

"""download.fetch with the network replaced by an in-memory response."""

import hashlib
import io
import urllib.request

import pytest

from semcache_bench import download


class Response(io.BytesIO):
    def __init__(self, body, length=None):
        super().__init__(body)
        self.headers = {"Content-Length": str(length if length is not None else len(body))}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMCACHE_BENCH_DATA", str(tmp_path))
    return tmp_path


def serve(monkeypatch, body, length=None):
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        return Response(body, length)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def test_download_once_and_print_licence(cache, monkeypatch, capsys):
    calls = serve(monkeypatch, b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    path = download.fetch("https://example.invalid/f", "f.csv", digest, licence_note="terms")
    assert path == cache / "f.csv" and path.read_bytes() == b"abc"
    out = capsys.readouterr().out
    assert "https://example.invalid/f" in out and "terms" in out
    assert download.fetch("https://example.invalid/f", "f.csv") == path
    assert len(calls) == 1


@pytest.mark.parametrize("kwargs, length", [({"sha256": "0" * 64}, None), ({}, 10)])
def test_bad_download_leaves_nothing(cache, monkeypatch, kwargs, length):
    serve(monkeypatch, b"abc", length)
    with pytest.raises((ValueError, OSError)):
        download.fetch("https://example.invalid/f", "f.csv", **kwargs)
    assert list(cache.iterdir()) == []


def test_default_folder(monkeypatch):
    monkeypatch.delenv("SEMCACHE_BENCH_DATA", raising=False)
    assert download.data_dir().parts[-2:] == (".cache", "semcache-bench")

"""Download a dataset file once into a local cache folder, using only the standard library.

Datasets are never committed to the repository: each user fetches them from the source,
and sees the licence note before the download starts.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path


def data_dir() -> Path:
    """The cache folder: $SEMCACHE_BENCH_DATA, else ~/.cache/semcache-bench."""
    env = os.environ.get("SEMCACHE_BENCH_DATA")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "semcache-bench"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(path: Path, expected: str | None) -> None:
    if expected and _sha256(path) != expected.lower():
        raise ValueError(f"sha256 mismatch for {path}; delete it and try again")


def fetch(url: str, filename: str, sha256: str | None = None, licence_note: str = "") -> Path:
    """Return the cached file, downloading it first if it is missing.

    The download goes to a temporary name and is renamed only when complete (and, if a
    sha256 is given, verified), so an interrupted run never leaves a half file behind.
    """
    folder = data_dir()
    target = folder / filename
    if target.exists():
        _check(target, sha256)
        return target

    folder.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\nLicence: {licence_note or 'see the source page'}", flush=True)
    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix=f".{filename}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "semcache-bench"})
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=60) as response:
            shutil.copyfileobj(response, out, 1 << 20)
            length = response.headers.get("Content-Length")
        if length is not None and tmp.stat().st_size != int(length):
            raise OSError(f"incomplete download of {url}")
        _check(tmp, sha256)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    return target

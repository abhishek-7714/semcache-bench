import io

from semcache_bench.progress import Progress


def test_progress_draws_and_ends_with_newline():
    out = io.StringIO()
    bar = Progress("demo", out=out, every=0)
    for done in range(1, 5):
        bar(1, 2, 0.9, done, 4)
    for done in range(1, 5):
        bar(2, 2, 0.92, done, 4)
    text = out.getvalue()
    assert "demo" in text and "t=0.92 (2/2)" in text and "100.0%" in text
    assert text.endswith("\n") and text.count("\n") == 1


def test_progress_is_throttled():
    out = io.StringIO()
    bar = Progress("demo", out=out, every=3600)
    bar(1, 1, 0.9, 1, 3)
    bar(1, 1, 0.9, 2, 3)  # too soon: not drawn
    bar(1, 1, 0.9, 3, 3)  # the last item is always drawn
    assert out.getvalue().count("\r") == 2

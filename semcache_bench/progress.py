"""A one-line progress display for sweeps: step, percent, elapsed and estimated time left."""

from __future__ import annotations

import shutil
import sys
import time
from typing import TextIO


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


class Progress:
    """Callable for replay.sweep(progress=...). Redraws at most every `every` seconds.

    Estimated time left is a straight-line guess from the work so far. It runs low for caches
    that scan every stored item, since they slow down as the cache fills.
    """

    def __init__(self, label: str, out: TextIO = sys.stderr, every: float = 0.25) -> None:
        self.label = label
        self.out = out
        self.every = every
        self.start = time.perf_counter()
        self._last = 0.0

    def __call__(self, step: int, steps: int, threshold: float, done: int, total: int) -> None:
        now = time.perf_counter()
        last_item = step == steps and done == total
        if now - self._last < self.every and not last_item:
            return
        self._last = now
        fraction = ((step - 1) + done / max(total, 1)) / max(steps, 1)
        elapsed = now - self.start
        left = elapsed * (1 - fraction) / fraction if fraction > 0 else 0.0
        bar = "#" * int(fraction * 20)
        line = (
            f"{self.label} [{bar:<20}] {fraction:5.1%} t={threshold:.2f} ({step}/{steps}) "
            f"{done}/{total} {_clock(elapsed)} left~{_clock(left)}"
        )
        # Fit the terminal: a wrapped line cannot be redrawn in place and would pile up.
        width = shutil.get_terminal_size((120, 20)).columns - 1
        self.out.write("\r" + line[:width].ljust(width))
        if last_item:
            self.out.write("\n")
        self.out.flush()

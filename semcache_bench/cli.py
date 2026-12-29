"""Command line: list packs and caches, run a sweep, write reports."""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
from types import ModuleType
from typing import Any

from semcache_bench import replay, report
from semcache_bench.core import THRESHOLDS
from semcache_bench.progress import Progress

PACKS_PKG = "semcache_bench.packs"
ADAPTERS_PKG = "semcache_bench.adapters"


def discover(package: str, needs: str) -> tuple[dict[str, ModuleType], dict[str, str]]:
    """Import every module of a package that has the attribute `needs`.

    Returns (modules by name, import errors by module name). A module's name is its NAME
    attribute if it has one. One broken or missing optional tool must not hide the others.
    """
    found: dict[str, ModuleType] = {}
    errors: dict[str, str] = {}
    for info in pkgutil.iter_modules(importlib.import_module(package).__path__):
        if info.name.startswith("_"):
            continue
        try:
            module = importlib.import_module(f"{package}.{info.name}")
        except Exception as exc:  # noqa: BLE001 - reported, not fatal
            errors[info.name] = f"{type(exc).__name__}: {exc}"
            continue
        if hasattr(module, needs):
            found[getattr(module, "NAME", info.name)] = module
    return found, errors


def _pick(kind: str, name: str, found: dict[str, ModuleType], errors: dict[str, str]):
    wanted = name.replace("-", "_")
    for key, module in found.items():
        if wanted in (key.replace("-", "_"), module.__name__.rsplit(".", 1)[-1]):
            return module
    message = f"unknown {kind} {name!r}; available: {', '.join(sorted(found)) or 'none'}"
    if errors:
        message += "; failed to import: " + "; ".join(f"{k} ({v})" for k, v in errors.items())
    raise ValueError(message)


def _value(text: str) -> Any:
    """Turn a --pack-arg value into int, float, bool or None when it looks like one."""
    words = {"true": True, "false": False, "none": None}
    if text.lower() in words:
        return words[text.lower()]
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _pack_arg(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    return key.replace("-", "_"), _value(value)


def _thresholds(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part) for part in text.split(",") if part.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a list of numbers: {text!r}") from None
    if not values:
        raise argparse.ArgumentTypeError("no thresholds given")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semcache-bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show available packs and caches")

    run = commands.add_parser("run", help="replay a pack through a cache")
    run.add_argument("--pack", required=True)
    run.add_argument("--pack-arg", action="append", default=[], type=_pack_arg, metavar="K=V")
    run.add_argument("--cache", required=True)
    run.add_argument("--variant", help="one named setting (default: all of them)")
    run.add_argument("--thresholds", type=_thresholds, default=THRESHOLDS, metavar="0.90,0.92")
    run.add_argument("--out", required=True, metavar="DIR")

    rep = commands.add_parser("report", help="write tables from saved runs")
    rep.add_argument("--runs", required=True, metavar="DIR")
    rep.add_argument("--out", required=True, metavar="DIR")
    return parser


def _list() -> int:
    for title, package, needs in (("Packs", PACKS_PKG, "load"), ("Caches", ADAPTERS_PKG, "make")):
        found, errors = discover(package, needs)
        print(f"{title}:")
        for name, module in sorted(found.items()):
            variants = getattr(module, "VARIANTS", None)
            print(f"  {name}" + (f"  (settings: {', '.join(variants)})" if variants else ""))
        for name, error in sorted(errors.items()):
            print(f"  {name}  [import failed: {error}]")
        if not found and not errors:
            print("  none")
    return 0


def _run(args: argparse.Namespace) -> int:
    adapter = _pick("cache", args.cache, *discover(ADAPTERS_PKG, "make"))
    if args.variant and args.variant not in adapter.VARIANTS:
        raise ValueError(
            f"unknown setting {args.variant!r}; available: {', '.join(adapter.VARIANTS)}"
        )
    pack = _pick("pack", args.pack, *discover(PACKS_PKG, "load")).load(**dict(args.pack_arg))
    for reference in replay.reference_runs(pack):
        print(f"wrote {report.write_run(reference, args.out)}")
    for variant in [args.variant] if args.variant else adapter.VARIANTS:
        label = f"{getattr(adapter, 'NAME', args.cache)} / {variant} / {pack.name}"
        result = replay.sweep(
            pack, adapter, variant, thresholds=args.thresholds, progress=Progress(label)
        )
        print(f"wrote {report.write_run(result, args.out)}")
    return 0


def _report(args: argparse.Namespace) -> int:
    _, skipped = report.load_runs(args.runs)
    for name in skipped:
        print(f"skipped {name}: not a run file", file=sys.stderr)
    written = report.write_reports(args.runs, args.out)
    if not written:
        raise ValueError(f"no run files in {args.runs}")
    for path in written:
        print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "list":
            return _list()
        return _run(args) if args.command == "run" else _report(args)
    except (ValueError, OSError, ImportError, replay.UnitCheckError) as exc:
        # ImportError: a tool this cache needs is not installed.
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

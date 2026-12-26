"""Write results as JSON and Markdown, one pair per pack. Packs are never averaged."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from semcache_bench import metrics
from semcache_bench.core import LIMITS

RUN_FORMAT = "semcache-bench/run/1"
_FIRST_ROWS = ("none", "exact", "oracle")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name) or "unnamed"


_FINGERPRINT = re.compile(r"[0-9a-f]{6,64}")


def _valid_fingerprint(value: Any) -> bool:
    return isinstance(value, str) and _FINGERPRINT.fullmatch(value) is not None


def write_run(result: dict[str, Any], out_dir: str | Path) -> Path:
    """Save one sweep() result as <pack>__<fingerprint>__<cache>__<variant>.json.

    The fingerprint is in the name so the same pack built with other arguments (another seed
    or limit) never overwrites an earlier run in the same folder.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = result["pack"]["fingerprint"]
    if not _valid_fingerprint(fingerprint):
        raise ValueError(f"bad stream fingerprint {fingerprint!r}")
    parts = (result["pack"]["name"], fingerprint, result["cache"], result["variant"])
    path = out / ("__".join(_safe(p) for p in parts) + ".json")
    data = {"format": RUN_FORMAT, **result}
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path


def load_runs(runs_dir: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read every run file in a folder. Returns (runs, names of files that were not run files)."""
    runs, skipped = [], []
    for path in sorted(Path(runs_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            data = None
        pack = data.get("pack") if isinstance(data, dict) else None
        if (
            isinstance(data, dict)
            and data.get("format") == RUN_FORMAT
            and isinstance(pack, dict)
            and isinstance(pack.get("name"), str)
            and _valid_fingerprint(pack.get("fingerprint"))
        ):
            runs.append(data)
        else:
            skipped.append(path.name)
    return runs, skipped


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _err(value: float | None) -> str:
    # Error rates are small (the strictest limit is 0.5%), so they need two decimals.
    return "-" if value is None else f"{100 * value:.2f}%"


def _limit(value: float) -> str:
    return f"{100 * value:g}%"


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{1000 * value:.3f}"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


def _headline_cell(point: dict[str, Any] | None) -> str:
    if point is None:
        return "-"
    text = _pct(point["reuse_rate"])
    if point["threshold"] is not None:
        text += f" @ {point['threshold']:g}"
    if point["wilson_upper"] is not None:
        text += f" (≤{_err(point['wilson_upper'])})"
    return text


def _row_order(run: dict[str, Any]) -> tuple[int, str, str]:
    name = run["cache"]
    rank = _FIRST_ROWS.index(name) if name in _FIRST_ROWS else len(_FIRST_ROWS)
    return rank, name, run["variant"]


def build_report(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect the runs of ONE pack stream into the data behind its report."""
    runs = sorted(runs, key=_row_order)
    pack = runs[0]["pack"]
    suggested = pack["suggested_limit"]
    rows = []
    for run in runs:
        heads = metrics.headline(run["points"], sorted({*LIMITS, suggested}))
        rows.append(
            {
                "cache": run["cache"],
                "variant": run["variant"],
                "version": run["version"],
                "options": run["options"],
                "units_checked": run["units_checked"],
                "headline": {f"{limit:g}": heads[limit] for limit in LIMITS},
                "at_suggested_limit": heads[suggested],
                "best_f1": metrics.best_f1(run["points"]),
                "points": [
                    {**p, "f1": metrics.f1(p.get("precision"), p.get("recall"))}
                    for p in run["points"]
                ],
            }
        )
    # The oracle stores every new question, so its repeat rate describes the pack alone.
    reference = next((r for r in runs if r["cache"] == "oracle"), runs[0])
    machines = []
    for run in runs:
        if run["machine"] not in machines:
            machines.append(run["machine"])
    # Tools may live in separate environments; another Python is not another machine.
    hardware = {(m["system"], m["release"], m["machine"], m["processor"]) for m in machines}
    return {
        "pack": pack,
        "repeat_rate": reference["points"][0]["repeat_rate"],
        "n_scored": reference["points"][0]["n"],
        "tool_versions": {r["cache"]: r["version"] for r in runs if r["variant"] != "reference"},
        "machines": machines,
        "different_hardware": len(hardware) > 1,
        "rows": rows,
    }


def to_markdown(report: dict[str, Any]) -> str:
    """Render one pack's report: header, precision/recall table, best F1, then full curves."""
    pack = report["pack"]
    suggested = _limit(pack["suggested_limit"])
    lines = [
        f"# semcache-bench: {pack['name']}",
        "",
        f"- Use case: {pack['use_case']}",
        f"- Suggested limit: {suggested} wrong per reuse",
        f"- Repeat rate: {_pct(report['repeat_rate'])} of {report['n_scored']} scored questions",
        f"- Embedding model: {pack['embedding_model']}",
        f"- Labels: {pack['labels_note']}",
        f"- Licence: {pack['licence_note'] or 'not stated'}",
        f"- Stream fingerprint: {pack['fingerprint']}",
        *(
            [
                f'- Label conflicts: {pack["meta"]["label_conflicts"]} "different" pairs joined by other labels'
            ]
            if (pack.get("meta") or {}).get("label_conflicts")
            else []
        ),
    ]
    versions = ", ".join(f"{k} {v}" for k, v in report["tool_versions"].items())
    lines.append(f"- Tool versions: {versions or 'none run'}")
    for machine in report["machines"]:
        lines.append(
            f"- Machine: {machine['system']} {machine['release']}, {machine['machine']} "
            f"{machine['processor']}, Python {machine['python']}"
        )
    if report["different_hardware"]:
        lines.append("- Note: runs come from different machines, so times are not comparable.")

    # Precision and recall at every threshold. A reference row has one point (no threshold),
    # shown in every column.
    thresholds = sorted(
        {p["threshold"] for r in report["rows"] for p in r["points"] if p["threshold"] is not None}
    )
    header = ["cache", "setting"] + [f"{t:g}" for t in thresholds]
    rows = []
    for row in report["rows"]:
        by_t = {p["threshold"]: p for p in row["points"]}
        cells = [row["cache"], row["variant"]]
        for t in thresholds:
            p = by_t.get(t, by_t.get(None))
            cells.append("-" if p is None else f"{_pct(p['precision'])} / {_pct(p['recall'])}")
        rows.append(cells)
    lines += ["", "## Precision / recall", ""]
    lines += [
        (
            "Each cell is **precision / recall** at that cosine threshold. Precision: of the "
            "answers reused, the share that were right. Recall: of the questions that could have "
            "been answered from the cache, the share that were answered right. `-` means nothing "
            "to measure (precision is unknown when nothing was reused)."
        ),
        "",
    ]
    lines += _table(header, rows)

    header = ["cache", "setting", "threshold", "precision", "recall", "F1", "reused", "wrong"]
    header += ["lookup hit p50 ms", "lookup miss p50 ms"]
    rows = []
    for row in report["rows"]:
        p = row["best_f1"]
        if p is None:
            rows.append([row["cache"], row["variant"]] + ["-"] * 8)
            continue
        rows.append(
            [
                row["cache"],
                row["variant"],
                "-" if p["threshold"] is None else f"{p['threshold']:g}",
                _pct(p["precision"]),
                _pct(p["recall"]),
                f"{p['f1']:.3f}",
                str(p["reused"]),
                str(p["wrong"]),
                _ms(p["lookup_hit_p50_s"]),
                _ms(p["lookup_miss_p50_s"]),
            ]
        )
    lines += ["", "## Best F1", ""]
    lines += [
        (
            "The threshold where each cache balances precision and recall best. F1 weighs a "
            "wrong answer and a missed chance equally; read it with the precision column."
        ),
        "",
    ]
    lines += _table(header, rows)
    lines += ["", "## Full curves"]

    curve_header = [
        "threshold",
        "tool's own",
        "reuse rate",
        "reused",
        "wrong",
        "wrong per reuse",
        "wrong per request",
        "precision",
        "recall",
        "F1",
        "lookup hit p50/p95 ms",
        "lookup miss p50/p95 ms",
        "store p50 ms",
        "miss overhead p50 ms",
        "warm-up: reuse % by tenth",
    ]
    for row in report["rows"]:
        if row["variant"] == "reference":
            continue
        curve = []
        for p in row["points"]:
            tenths = " ".join("-" if v is None else f"{100 * v:.0f}" for v in p["warmup_curve"])
            curve.append(
                [
                    f"{p['threshold']:g}",
                    f"{p['native']:.4g}" if "native" in p else "-",
                    _pct(p["reuse_rate"]),
                    str(p["reused"]),
                    str(p["wrong"]),
                    _err(p["wrong_per_reuse"]),
                    _err(p["wrong_per_request"]),
                    _pct(p["precision"]),
                    _pct(p["recall"]),
                    "-" if p["f1"] is None else f"{p['f1']:.3f}",
                    f"{_ms(p['lookup_hit_p50_s'])} / {_ms(p['lookup_hit_p95_s'])}",
                    f"{_ms(p['lookup_miss_p50_s'])} / {_ms(p['lookup_miss_p95_s'])}",
                    _ms(p["store_p50_s"]),
                    _ms(p["miss_overhead_p50_s"]),
                    tenths,
                ]
            )
        options = json.dumps(row["options"]) if row["options"] else "none"
        lines += ["", f"### {row['cache']} ({row['variant']})", "", f"Options: {options}"]
        if not row["units_checked"]:
            lines.append("Cosine unit self-check: skipped by the adapter.")
        lines.append("")
        lines += _table(curve_header, curve)
    return "\n".join(lines) + "\n"


def write_reports(runs_dir: str | Path, out_dir: str | Path) -> list[Path]:
    """Write <pack>.json and <pack>.md for every pack found in runs_dir.

    If the same pack name was run on different streams (other pack arguments), each stream
    gets its own report, named with the stream fingerprint.
    """
    runs, _ = load_runs(runs_dir)
    streams: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        streams.setdefault((run["pack"]["name"], run["pack"]["fingerprint"]), []).append(run)
    names = [name for name, _ in streams]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    written = []
    for (name, mark), group in sorted(streams.items()):
        stem = _safe(name) if names.count(name) == 1 else f"{_safe(name)}-{_safe(mark)}"
        report = build_report(group)
        for path, text in (
            (out / f"{stem}.json", json.dumps(report, indent=2, default=str)),
            (out / f"{stem}.md", to_markdown(report)),
        ):
            if path.resolve().parent != root:  # belt and braces: never write outside out_dir
                raise ValueError(f"refusing to write outside {out}: {path}")
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written

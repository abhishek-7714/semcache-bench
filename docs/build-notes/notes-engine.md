# Engine notes

## What was built
- `semcache_bench/replay.py`: `run`, `check_units`, `oracle_records`, `none_records`, `sweep`,
  `reference_runs`, `fingerprint`.
- `semcache_bench/metrics.py`: `score`, `wilson_upper`, `headline`.
- `semcache_bench/report.py`: `write_run`, `load_runs`, `build_report`, `to_markdown`,
  `write_reports`.
- `semcache_bench/cli.py`: `list`, `run`, `report`.

## How to use
    uv run semcache-bench list
    uv run semcache-bench run --pack synthetic --cache plain_cosine --out out/runs
    uv run semcache-bench report --runs out/runs --out out/reports

`run` without `--variant` runs every setting of the cache, and also writes the none and oracle rows.
`--pack-arg key=value` values are turned into int, float, bool or None when they look like one.

## Choices worth knowing (please check against the spec)
- `could_hit` counts only what was really stored. A wrong hit is not stored, so a later question of
  that group does not count. So a cache's own `could_hit` (and recall denominator) can be smaller
  than the oracle's. The report header takes the pack's repeat rate from the oracle row.
- A threshold that reused nothing qualifies for any limit with reuse rate 0 (no wrong answers).
- The headline table's "wrong per reuse / request, recall, times" columns are read at the pack's
  suggested limit.
- Each threshold gets a fresh temporary `workdir`, so on-disk caches always start empty.
- Reports are grouped by pack name AND a fingerprint of the stream. The same pack run with other
  arguments gets a separate report file, never a shared table.
- Module contract used by the CLI: a pack module has `load`, an adapter module has `make`.
  `NAME` is optional for packs. A module offering several packs under other names is not supported.

## Not tested or not verified
- Tests use fake packs and caches only. No real pack was available when this was written
  (`semcache_bench/packs` held only `__init__.py`), so no end-to-end run with a real pack.
- A smoke test on a made-up pack: `exact` and `plain_cosine` ran. deja, gptcache,
  llm_semantic_cache, redisvl, semanticcache and sulci are not installed here, so their sweeps
  and unit checks were NOT run.
- Speed and memory on the 150,000-item stream were not measured. `keep_records` is off by default.
- The unit check uses 8-dimensional vectors and two paraphrased sentences. A tool that needs a
  fixed vector size, or whose guards reject that paraphrase, would fail it.

## Requests for core / pyproject / spec
- SPEC: say whether "could have hit" should follow what the cache stored (as built) or every
  question seen before (the same for all caches). The second would make recall directly comparable.
- README: add the three commands above.
- No new dependencies.

DONE

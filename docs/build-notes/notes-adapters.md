# Adapter notes (2026-12-25)

## What was built

`semcache_bench/adapters/`: `plain_cosine`, `exact`, `deja`, `gptcache`, `redisvl`,
`semanticcache`, `sulci`, `llm_semantic_cache`. `requirements/<tool>.txt` for the six real tools.
Tests: `tests/test_adapters.py` (built-ins, module shape) and `tests/test_adapters_tools.py`
(real tools; skip when not installed). vCache was not ported (not asked; it sweeps an error rate,
not a cosine).

| Adapter | Settings | Unit of `threshold` |
|---|---|---|
| plain_cosine | default | cosine |
| exact | default | ignored (`CHECK_UNITS = False`) |
| deja | guards on, guards off, word order guard | cosine |
| gptcache | default | (1 + cos) / 2 (`native`) |
| redisvl | default | 1 - cos (`native`) |
| semanticcache | guards on, guards lenient, guards off | cosine |
| sulci | default | cosine |
| llm_semantic_cache | default | cosine |

"word order guard" is listed only if the installed deja has `word_order_guard`.

## Use

One environment per tool (`requirements/<tool>.txt`, plus this package). semanticcache and
llm-semantic-cache share the import name `semantic_cache`, so they cannot share one.
redisvl needs a Redis with search on `redis://127.0.0.1:6399` (or `REDIS_URL`).

## What was exercised

- In the project environment (`uv run pytest`): plain_cosine, exact, and the module-shape test.
  The 32 real-tool tests skip there. ruff passes.
- All six real tools were also run, without installing anything, using the environments left in
  the maintainer's existing per-tool environments (Python 3.12) with pytest borrowed through `PYTHONPATH`.
  Every one passed `test_adapters_tools.py` and a small `replay.sweep` per setting, which includes
  the runner's unit self-test. Versions: deja 0.3.0 build (it already has `word_order_guard`) and
  the deja 0.4.0 source tree, gptcache 0.1.44, redisvl 0.34.0 (against a Redis already running on
  port 6399), semanticcache 0.3.0 (c7de759), sulci 1.9.0, llm-semantic-cache 78efb52.

## Not tested or not verified

- The requirements files were not installed from. In particular `deja-cache==0.4.0` on PyPI and
  the semanticcache git URL line are unverified.
- Hiding "word order guard" on a deja without that guard was not tried.
- No-eviction was checked with 1,100 entries only, not at pack sizes (up to 150,000).
- Speed and memory at pack sizes: not measured. deja, sulci, llm-semantic-cache scan linearly;
  sulci and llm-semantic-cache were 50-130 ms per lookup at 1,400 entries in the deja benchmark.
- The Redis server's version is not reported; `VERSION()` is the client library's.

## Things to state in reports

- gptcache, redisvl and llm_semantic_cache build their index on first use (they need the vector
  size), so the first lookup or store of each run includes that set-up time.
- gptcache's 1,000-entry and deja's 10,000-entry default caps are lifted, so no row evicts.
- semanticcache "guards on" has no verifier, so matches its guard is unsure about are misses.
  The unit self-test passes only because the guard accepts its test sentences ("how do I" /
  "how can I") as a safe paraphrase. Changing those sentences in `replay.check_units` could make
  this setting fail the check without any unit error.
- redisvl times include the round trip to the server.

## Requests for other areas

- None for core.py or pyproject.toml.
- redisvl 0.34.0 warns that `CustomTextVectorizer` is deprecated; switch to `CustomVectorizer`
  when the pin moves.

DONE

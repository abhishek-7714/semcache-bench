# semcache-bench

One fair scorecard for semantic caches.

A semantic cache reuses an earlier answer when a new question means the same thing. That saves
time and money, but it can serve a wrong answer. This benchmark measures both sides, the same way
for every cache:

- **Useful?** How many questions are answered from the cache, and how fast.
- **Safe?** How often a reused answer is wrong.

The headline number is **reuse rate at a fixed error limit** (0.5%, 1%, 2%, 5% wrong), with the
full curve beside it. Results are reported **per use case** and never averaged, because a cache
that is right for web search can be wrong for medical questions. The full rules are in
[docs/SPEC.md](docs/SPEC.md).

Status: 0.1, early. The engine, scorecard and adapters are tested; the public dataset loaders have
not yet been run on the real downloads.

## Quick start

    git clone https://github.com/abhishek-7714/semcache-bench && cd semcache-bench
    uv sync
    uv run semcache-bench list
    uv run semcache-bench run --pack synthetic --cache plain_cosine --out out/runs
    uv run semcache-bench report --runs out/runs --out out/reports

`run` sweeps cosine thresholds 0.80–0.98, runs every setting of the cache, and also writes the
two reference rows: **none** (never reuses) and **oracle** (reuses exactly when it safely could).

## How it works

Every test is a stream of questions replayed in a fixed order. For each question the cache is
asked first; on a miss the question is stored. The value stored is the question's **group id**
(same group = same meaning), so a reuse is right exactly when the group ids match. Pair datasets
become a stream: first sentences are stored (warm-up), second sentences are looked up and scored.

Every cache gets the same precomputed vectors, so this tests the cache, not the embedding model.
Each adapter converts the cosine threshold to its tool's own unit, and a self-check proves the
conversion before any run.

## Packs (use cases)

| Pack | Use case | Data |
|---|---|---|
| `synthetic` | tests, demos | made up, in the repo |
| `byo` | your own traffic | your JSONL file |
| `mqp` | medical questions | Medical Question Pairs (Curai), downloaded on use |
| `paws` | word-order tricks | PAWS (Google), downloaded on use |
| `qqp` | general questions | QQP (GLUE validation), downloaded on use |
| `vcache_search` | web search | vCache SemBenchmarkSearchQueries (~2.4 GB) |
| `vcache_lmarena` | chatbot prompts | vCache SemBenchmarkLmArena (~6.6 GB) |

**No dataset is stored in this repository.** Several have licence limits (for example, the
search set comes from a non-commercial source). Downloads go to `$SEMCACHE_BENCH_DATA` or
`~/.cache/semcache-bench`, and each loader prints its licence note first. Extras needed:

| Pack | Install |
|---|---|
| `mqp` | `uv sync --extra embed` |
| `paws`, `qqp` | `uv sync --extra embed --extra parquet` (downloads are Parquet files) |
| `vcache_search`, `vcache_lmarena` | `uv sync --extra parquet` (vectors included) |

Your own data, one JSON object per line:

    {"id": "q1", "text": "how do i reset my password", "group": "g7", "vector": [0.01, ...]}

## Caches

`exact`, `plain_cosine`, `deja`, `gptcache`, `redisvl`, `semanticcache`, `sulci`,
`llm_semantic_cache`. Install a real tool in its own environment from `requirements/<tool>.txt`
(some share import names). `redisvl` needs a Redis with search (`REDIS_URL`).

Add a cache by writing one module in `semcache_bench/adapters/` with `NAME`, `VARIANTS`,
`make(threshold, workdir=None, **options)` and `VERSION()`; see `semcache_bench/core.py`.

## Reading results fairly

- Both error counts are shown: **wrong per reuse** (strict) and **wrong per request**
  (the vCache paper's count).
- Each figure has a 95% upper bound, so small samples are not over-trusted.
- Dataset labels are imperfect; absolute error rates can look worse than reality.
  Comparisons at the same error limit are fairer.
- The repeat rate of each pack is shown: a repetitive stream makes every cache look good.

## Licence

MIT for the code. Datasets keep their own licences.

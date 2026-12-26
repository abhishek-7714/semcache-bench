# Notes: dataset packs

## Built

- `semcache_bench/download.py`: `fetch(url, filename, sha256=None, licence_note="")`. Cache folder is
  `$SEMCACHE_BENCH_DATA`, else `~/.cache/semcache-bench`. `licence_note` is an extra argument so the
  note can be printed before the download.
- `semcache_bench/embed.py`: `Embedder` protocol and `FastEmbedder` (lazy fastembed, extra `embed`).
- `semcache_bench/packs/`: `synthetic`, `byo`, `mqp`, `paws`, `qqp`, `vcache_search`,
  `vcache_lmarena`. Shared code: `_pairs.py` (`pairs_to_items`), `_parquet.py`, `_stream.py`.

## How to use

`from semcache_bench import packs; packs.load("vcache-search", limit=1000)`. Names are those in the
spec (`packs.PACKS`). Each module's `load()` arguments differ, so pass only the ones it takes:

| Pack | load() arguments |
|---|---|
| synthetic | `seed=0, topics=20, limit=None` |
| mqp, qqp | `embedder=None, path=None, limit=None, seed=0` |
| paws | the same, plus `split="test"` |
| vcache-search, vcache-lmarena | `path=None, limit=None` |
| byo | `path` (required), `embedder=None, limit=None, suggested_limit=0.02, name="byo"` |

`limit` means the first N pairs (pair packs) or rows (streams, byo, synthetic after ordering).
`synthetic` has `meta["similarity"]`: item id to cosine with its topic's base question.

## Choices worth checking

- **A first sentence repeated across pairs is stored once**, under the first pair's id, and its
  "same" partners get that id. The spec says one warm-up row per pair, but MQP uses every question
  in two pairs: identical stored vectors with different ids would grade correct reuses as wrong.
  SPEC.md should say this.
- Groups are not merged any further (no transitive closure over QQP pairs, and a repeated second
  sentence is not linked). Some good reuses are therefore graded wrong; the QQP note says so.
- `qqp` uses GLUE's **validation** split (40,430 pairs), not train. `paws` uses the **test** split.
- `vcache-*` with `limit` still downloads the whole file (about 2.4 GB and 6.6 GB).

## URLs and columns

Read from web pages only. No data file was downloaded, so **no loader has run on real data**.

Confirmed on a page:

- vCache SearchQueries: `train.parquet` (150,000 rows in the train split); columns `id`, `id_set`,
  `prompt`, `emb_gte` (a string such as a bracketed list, not a list column).
- vCache LMArena: `train.parquet` (51,147 rows); columns `id`, `ID_Set` (capitals), `prompt`,
  `emb_gte` (string).
- MQP: file `mqp.csv` on branch `master`; column order `dr_id, question_1, question_2, label`.
- PAWS: `https://storage.googleapis.com/paws/english/paws_wiki_labeled_final.tar.gz`; tsv with four
  columns (id, two sentences, label).
- QQP (GLUE on Hugging Face): `qqp/validation-00000-of-00001.parquet`; columns `question1`,
  `question2`, `label`, `idx`.

Not confirmed:

- MQP raw URL (built from the file's page path) and whether the file has a header (both work).
- PAWS file names inside the archive (the loader looks for any `test.tsv`) and the exact header
  text (a first row ending in "label" is skipped).
- That the `/resolve/main/...` download links work, and the exact text format inside `emb_gte`
  (assumed JSON, like `[0.1, 0.2]`).
- Which gte model made `emb_gte`; the pack reports "gte-large", taken from earlier research notes.
- The column names of Quora's original TSV (the loader expects `question1`, `question2`,
  `is_duplicate`).
- The vCache repos' `dataset.py` scripts disagree with the parquet files; we read the parquet
  directly and do not use them.

No sha256 values are pinned, and the URLs follow the source's latest version. Pin both after the
first real download.

## Not tested

- pyarrow and fastembed are not installed here. Parquet reading is tested with a stand-in module;
  the two real-parquet tests are skipped. Run `uv sync --extra parquet --extra embed` and rerun.
- No real download, real model or full-size run. Memory use for 150,000 rows is not measured.

## Requests for core / pyproject / SPEC changes

- SPEC.md: document the repeated-first-sentence rule above.
- No core.py or pyproject.toml changes needed.

DONE

# semcache-bench: specification

Version 0.1 (draft, 2026-12-25).

## Goal

One fair way to judge any semantic cache. A semantic cache reuses an earlier answer when a new
question means the same thing. It saves time and money, but it can serve a wrong answer.

The benchmark answers two questions:

1. **Is it useful?** How many questions does it answer from the cache, and how much time does it save?
2. **Is it safe?** How often is a reused answer wrong?

## Main idea: one scorecard, several packs, plus your own traffic

There is no single "best cache". What counts as wrong, how bad a wrong answer is, and how often
people repeat themselves all depend on the use case. So:

- The **method and scorecard are the same** for every cache and every dataset.
- Results are reported **per pack** (one pack = one use case). Packs are **never averaged** into one score.
- Anyone can run the same scorecard on **their own traffic** (the "bring your own" pack).

## How a test runs (the protocol)

Every test is a **stream** of questions, replayed in a fixed order.

For each question in the stream:

1. Look it up in the cache, using its text and its vector.
2. **Hit:** the cache returns a stored value. Grade it (see "What counts as right").
3. **Miss:** store the question in the cache, with its own group ID as the value.

Rules:

- Every cache gets the **same vectors**. No cache calls a model or the network. This tests the
  cache, not the embedding model. The model used is reported with the results.
- The order is fixed: the pack's natural order if it has one, otherwise a shuffle with a fixed seed.
- The same stream is replayed once per threshold setting, with a fresh, empty cache each time.
- A threshold is given as **cosine similarity**. Each adapter converts it to its tool's own unit,
  and a self-check proves the conversion (cos 0.93 must hit at 0.92 and miss at 0.94).

### Pair datasets as a stream

Pair datasets (two sentences, plus a label "same meaning" or not) become a stream in two phases:

- **Warm-up:** the first sentence of every pair is stored.
- **Test:** the second sentence of every pair is looked up. Only this phase is scored.

Group IDs follow two rules:

- **The same text is the same question.** Identical sentences (after trimming outer spaces)
  always share a group. Pair datasets reuse sentences across pairs (MQP, PAWS), so without this
  rule a cache serving an identical stored sentence would be graded wrong.
- **"Same meaning" labels join groups,** following chains through shared sentences. If A ~ B
  and B ~ C are labelled, then A, B and C are one group.

Each group is named after where its first sentence appeared ("<pair id>:a" or ":b"). A
"different meaning" pair whose sentences end up in one group through other labels is a **label
conflict**: identity and the chain win, and the count is saved in the pack's meta and shown in
the report. A first sentence seen in several pairs is stored once.

## What counts as right

The value stored with each question is its **group ID**. Questions with the same ID mean the
same thing, according to the pack's labels.

- **Right reuse:** the served group ID equals the new question's group ID.
- **Wrong reuse:** any other served value.
- **Could have hit:** the question's group appeared earlier in the stream (stored or not). This
  is the same for every cache, so recall is comparable across caches. A perfect cache would reuse
  exactly these. If a cache's wrong reuse kept a group out of the cache, later misses on that
  group count against its recall.

Labels are not perfect. Some packs label pairs "different" that a person would happily reuse.
Absolute error rates can look worse than reality; comparisons between caches at the same error
rate are fairer. Each pack's notes say how its labels were made.

## The scorecard

Counted over the scored questions (N = number of scored questions):

| Metric | Formula | Meaning |
|---|---|---|
| Reuse rate | reused / N | Share answered from the cache |
| Wrong per reuse | wrong / reused | Of reused answers, how many were wrong (deja style, main safety number) |
| Wrong per request | wrong / N | Same errors divided by all questions (vCache style) |
| Precision | right / reused | 1 − wrong per reuse |
| Recall | right / could have hit | Share of safe chances the cache took |
| Repeat rate | could have hit / N | How repetitive the stream is. Describes the pack, not the cache |
| Lookup time | p50, p95, separately for hits and misses | Speed of the cache itself |
| Store time | p50 | Time to store on a miss |
| Miss overhead | lookup on a miss + store | Extra time the cache adds when it does not help |
| Warm-up curve | reuse rate in each tenth of the stream | How fast the cache becomes useful |

Both "wrong per reuse" and "wrong per request" are always shown, clearly labelled.

### Headline numbers

For each pack and each cache:

- **Reuse rate at a fixed error limit:** the highest reuse rate over the threshold sweep where
  wrong per reuse ≤ the limit. Shown at limits **0.5%, 1%, 2% and 5%**, plus the threshold that
  achieves it.
- Next to it, the 95% upper bound of the wrong rate (Wilson), so small samples are not over-trusted.
- The full curve (reuse rate vs wrong per reuse, one point per threshold).

Each pack also names a **suggested limit** for its use case. Example: 0.5% for medical questions,
2% for web search. The scorecard still shows all four limits.

## Comparisons in every run

| Name | What it is | Why |
|---|---|---|
| none | Never reuses | Floor: zero reuse, zero errors |
| exact | Reuses only after light normalising (case, spaces, punctuation) | Shows what meaning-matching adds |
| oracle | Reuses exactly when "could have hit" is true | Ceiling: best possible reuse with zero errors |
| plain cosine | Nearest stored vector above the threshold, no extras | The simplest semantic cache |
| real tools | deja, GPTCache, RedisVL, semanticcache, and others | The actual comparison |

A tool with options (for example deja's guards) runs once per named setting, such as
"guards on" and "guards off".

## Packs

| Pack | Use case | Shape | Labels | Suggested limit | Licence note |
|---|---|---|---|---|---|
| synthetic | tests only | small made-up stream | exact by construction | — | ours, committed |
| mqp | medical questions | pairs, 3,048 | doctors | 0.5% | no licence: download only, never commit |
| paws | word-order tricks | pairs | people | 1% | free to use |
| qqp | general questions | pairs | people (Quora) | 2% | Quora terms: download only |
| vcache-search | web search | stream, 150,000 | LLM-made groups | 2% | non-commercial source: download only |
| vcache-lmarena | chatbot prompts | stream, ~51,000 | LLM-made rewordings | 2% | source licence unverified: download only |
| byo | your own traffic | your JSONL file | yours | yours | yours |

Datasets are downloaded on first use into a local cache folder. **No dataset is ever committed**
to this repository. Packs without ready-made vectors need an embedding step; the model is named in
the results.

### Bring-your-own format

One JSON object per line:

    {"id": "q1", "text": "how do i reset my password", "group": "g7", "vector": [0.01, ...]}

`vector` is optional if an embedder is given. `group` is the truth: same group = same meaning.
An optional `"phase": "warmup"` marks rows that are stored but not scored.

## Reporting rules

- One table per pack. Never an average across packs.
- Always show: the pack's repeat rate, the embedding model, every tool's version and setting, and
  the machine used.
- Always show both error counts (per reuse and per request).
- Always show the full curve, not only the headline.
- State known label noise for the pack.
- Results files (JSON + Markdown) are written by the tool; numbers in a README must come from them.

## Out of scope (for now)

- Multi-turn chat caching (the meaning depends on earlier turns).
- Answer quality judged by an LLM. Group IDs are used instead.
- Staleness (cached answers going out of date when the data changes).
- End-to-end latency including the model call. Only the cache's own time is measured; the time
  saved can be estimated as reuse rate × the backend's cost.

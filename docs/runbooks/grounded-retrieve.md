# Grounded retrieve stage (task G.2, ADR-018)

`cxv data build --config configs/data/grounded-pilot.yaml` runs a `retrieve` stage after `format` when `data.grounded` is set. Plain builds are unchanged.

## What it does

1. Loads the `grounded` source (MultiDoc2Dial) with `cx_voice.data.loaders.multidoc2dial`. The zip (`multidoc2dial.zip`, sha256 pinned) is downloaded once to `$HF_HOME/cx-voice/multidoc2dial/<sha prefix>/`; only the doc file and the train/validation dialogue files are extracted. Text is used as published with whitespace normalised; the voice clean rules (sign-offs, URLs, merging) are not applied.
2. Assigns each conversation a split with `split_of` (`meta.assigned_split`; the original split stays in `meta.split`).
3. For every agent turn with a customer message before it, queries the retriever once (`retriever.top_k` chunks). Query = last customer message, plus ` (product: <name>)` when the domain is known (`ssa`, `va`, `dmv`, `studentaid` map to readable names). Result: `meta.retrieval["<turn index>"] = {query, chunk_ids, gold_sections, record}`; `record` is a `RetrievalRecord`.
4. Output goes to `<build dir>/.stages/retrieve.jsonl` (+ `.meta.json`) and every distinct chunk once to `.stages/retrieve.chunks.jsonl`. Re-runs with the same input, retriever config, split config and code reuse both; nothing is queried again. Training and `format` read the stored chunks only.

## Backends (config only)

- `multidoc2dial`: BM25 (k1 1.5, b 0.75) over section chunks, no network, no key. `index_version` = the data zip sha256 prefix.
- `oscar_rag`: POST to `retriever.url` (`/search/mop` only) with header `X-API-Key`. The key is read from the env var `retriever.api_key_env` (default `OSCAR_RAG_API_KEY`; process env or repo `.env`) at call time; it is never stored, logged or put in lineage or an error. Chunks failing the access-safety filter (`deny_tags`, `deny_tag_prefixes` minus `allow_tags`, `deny_source_systems`, `require_tags`) are dropped and counted by reason (`retrieve.drop.<reason>`). Redirects (any 3xx) are refused so the key never leaves the configured host; a malformed item is dropped and counted (`malformed_item`), an unparseable `updatedAt`/`ingestedAt` becomes empty and is counted (`bad_date`), and `source_system` and tag matching are case-insensitive. Within each `doc_id` only chunks with that doc's newest `ingested_at` are kept (older versions are counted as `stale_version`; a chunk without `ingested_at` is kept), then repeated `id`s are dropped. A product-to-`knowledgeDomain` map exists (`retrieve.OSCAR_KNOWLEDGE_DOMAINS`) and is empty, so no filter is sent (Phase 0 open item: fill it once the product list is known).

`oscar_rag` records `index_version: unknown`. The cached retrieval is reused across OSCAR index updates until the input or the retriever/split config changes; use `--no-stage-cache` to query again.

## Reading the numbers

`manifest.json` `build.grounded` and the MLflow metrics `retrieve.*` give turns retrieved, `hit_at_k` (share of turns with gold whose top-k holds at least one gold section) and `recall_at_k` (gold sections found in the top-k over all gold sections), overall, by domain and by split. Gold section ids with no chunk in the index are dropped and counted (`gold_missing`). Gold sections come from the dialogue's span references (`meta.grounding[i].gold_sections`). BM25 on the last customer message alone is a weak baseline on multi-turn dialogues; a low recall means many `grounded` rows would be built from chunks that do not hold the answer (G.3 decides how to use gold sections).

## Run only the stage

```python
from pathlib import Path
from cx_voice.common.config import load_data_config
from cx_voice.data.grounded import run_retrieve

cfg = load_data_config(Path("configs/data/grounded-pilot.yaml"))
res = run_retrieve(cfg, Path("/tmp/build"), limit=100)   # limit: dialogues
print(res.report.as_dict())
```

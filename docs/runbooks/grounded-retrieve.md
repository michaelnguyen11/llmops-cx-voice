# Grounded retrieve stage (task G.2, ADR-018)

`cxv data build --config configs/data/grounded-pilot.yaml` runs a `retrieve` stage after `format` when `data.grounded` is set. Plain builds are unchanged.

## What it does

1. Loads the `grounded` source (MultiDoc2Dial) with `cx_voice.data.loaders.multidoc2dial`. The zip (`multidoc2dial.zip`, sha256 pinned) is downloaded once to `$HF_HOME/cx-voice/multidoc2dial/<sha prefix>/`; only the doc file and the train/validation dialogue files are extracted. Text is used as published with whitespace normalised; the voice clean rules (sign-offs, URLs, merging) are not applied.
2. Assigns each conversation a split with `split_of` (`meta.assigned_split`; the original split stays in `meta.split`).
3. For every agent turn with a customer message before it, queries the retriever once (`retriever.top_k` chunks). Query = last customer message, plus ` (product: <name>)` when the domain is known (`ssa`, `va`, `dmv`, `studentaid` map to readable names). Result: `meta.retrieval["<turn index>"] = {query, chunk_ids, gold_sections, record}`; `record` is a `RetrievalRecord`.
4. Output goes to `<build dir>/.stages/retrieve.jsonl` (+ `.meta.json`) and every distinct chunk once to `.stages/retrieve.chunks.jsonl`. Re-runs with the same input, retriever config, split config and code reuse both; nothing is queried again. The code part of the key hashes `retrieve`, `resplit`, the MultiDoc2Dial loader, `splits` (the split assignment), the schemas, `stage_cache` and `grounded`, not `format.py`, so an unrelated format change does not re-run retrieval. Training and `format` read the stored chunks only.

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
res = run_retrieve(cfg, Path("/tmp/build"), limit=100)  # limit: dialogues
print(res.report.as_dict())
```

## Label stage (task G.3, ADR-018)

After `retrieve`, `cxv data build` on a grounded config asks the judge (same backend and model as `score.judge`, `claude_cli` on the subscription, thinking off) to label each candidate chunk of each train-split agent turn against the REAL agent reply. Claude only labels; it never writes a target.

- Flags (grounded config only; exactly one is required, otherwise the build is refused with exit 3): `--label-limit N` (pilot: first N turns of a seeded stratified sample, needs `--no-publish`), `--label-all` (full run: owner approval first), `--no-label` (retrieve only). Labelling works with `--no-score` (the label stage has its own judge) but needs a real judge model: `CXV_JUDGE_MODEL` must be set, not `none`. The flags are refused (exit 3) on a config without a `grounded` block.
- Candidates per turn: gold sections first, then retrieved ids, deduped, at most 6 (gold is never cut). The judge sees them in a seeded shuffled order (`random.Random("<seed>|<conversation_id>|<turn>")`) so position gives no hint; the `n -> chunk id` map is kept. Gold sections outside the top-k are read from the MultiDoc2Dial docs (the retrieve chunk store holds only retrieved chunks). Chunk text may contain its own `[1]` link markers; the judge ignores them (the label prompt numbers chunks for the judge only; the training layout has no numbers).
- Sample: train split only, stratified by domain x dialogue act (`respond_solution*`, `query_condition`, other) with `split.seed`; every prefix is proportional, so `--label-limit` N is a stratified sample.
- Output: `meta["grounding_labels"]["<turn idx>"] = {chunks: {id: supports|partial|irrelevant}, has_factual_claims, all_claims_supported, unsupported_claims}`. A verdict that misses, repeats or invents a chunk number, is malformed or contradicts itself is counted under `label.failure.<reason>` and the turn gets no entry (fail closed).
- Judge store: `$CXV_RUNS_DIR/label/judge-<digest>`; the digest covers model, `resources/grounding_rubric.md`, schema, effort and max tokens, so a rubric edit starts a new store. Re-runs and resumes reuse finished verdicts; a usage limit stops the run and it resumes later.
- Plan line before the run: number of calls and the wall-time estimate (10 s/call assumed, `--judge-concurrency` way). Metrics `label.*` (labelled, failures by reason, chunk label counts, tokens, wall seconds) go to the manifest (`build.grounded.label`) and MLflow.
- Pilot numbers: `reports/data/grounded-label-sample.md`.

## Links, no citation markers (task G.8, ADR-018 amendment 3)

Owner decision (2026-12-10): no `[n]` citation markers. The G.5 citation stage (`cx_voice.data.cite`, `resources/citation_rubric.md`, `--cite-limit` / `--cite-all` / `--no-cite`) is removed. Targets are the real replies, unchanged.

- The prompt never shows a url (`provisional-last-user-v2`, spec §2.7): a linkable chunk (a url, or a MultiDoc2Dial page) is marked `<document id="n" link="yes">`, and the model links it with `{{link:n}}` (spec §2.2 Links, ADR-018 amendment 5). A target holds no raw URL. Interim (G.10 contract): a grounded candidate whose reply holds any URL is dropped as `grounded.url_not_in_context`; rules 1 and 3 (URL to `{{link:n}}`, an appended link line) come with target building.
- MultiDoc2Dial chunks have no url, so every reply with a URL is dropped and the pilot shows no link. Link copying needs Phase 0 OSCAR / `/search/mop` data.
- Manifest: `urls` (`chunks_shown`, `chunks_with_url`, `targets_with_url`) and `supports_per_grounded_row`.

## Variants stage and flags (task G.4, ADR-018 amendment 1)

```bash
# pilot: 300 labelled turns (needs --no-publish)
uv run cxv data build --config configs/data/grounded-pilot.yaml --no-publish --label-limit 300
uv run python -m cx_voice.data.grounded_report <build dir> reports/data/grounded-pilot-sample.md
```

- Flags, exactly one is required on a grounded build (exit 3 otherwise): `--label-limit N` / `--label-all` / `--no-label`. `--label-limit` needs `--no-publish` (exit 3). `--label-all` is a Claude run (owner approval first) and makes a full, publishable build (no cite stage any more).
- `--label-splits train,test,eval` (default `train`): splits the label stage labels. Test/eval calls are an owner decision. Train order and cached train verdicts are unchanged when test/eval are added. The old value `dev` is refused (exit 3): the split was renamed `test` in task 1.6. The `--label-limit` sample draws the same turns as before the rename (the order keeps the legacy name internally).
- Output under the build dir: `grounded/sft/{train,test}.jsonl`, `grounded/opsd/voice.jsonl`, `grounded/eval/eval-grounded-v1.jsonl` (frozen per version: v1, v2, ...; a full build skips it while empty) and `grounded/manifest.json`.
- Read in the manifest: `mix` (available / target / planned / realised per split and variant; `converted`: grounded-eligible turns turned into not_covered, option (a); a `shortfall` means a scarce variant), `converted` (by split and domain), `grounded_share` (`share` on supply after conversion over the labelled train/test splits, `projected_share` for a full label run), `small_talk_supply` (caps 3 / 10 / 25, with and without macro targets), `drops` (incl. `grounded.url_not_in_context`), `chunk_filters`, `urls` (incl. `chunks_linkable`, `chunks_not_linkable`, `chunks_by_link_source`), `supports_per_grounded_row`, `skipped_files`.
- Length guards: documents block at most 8,000 characters (`too_long`); OPSD rows with `teacher_prompt` + other message contents over 12,000 characters are not written (`<variant>.opsd_too_long`; the SFT row stays), under the G.6 OPSD `max_length` 4096.

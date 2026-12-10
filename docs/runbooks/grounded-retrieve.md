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
res = run_retrieve(cfg, Path("/tmp/build"), limit=100)  # limit: dialogues
print(res.report.as_dict())
```

## Label stage (task G.3, ADR-018)

After `retrieve`, `cxv data build` on a grounded config asks the judge (same backend and model as `score.judge`, `claude_cli` on the subscription, thinking off) to label each candidate chunk of each train-split agent turn against the REAL agent reply. Claude only labels; it never writes a target.

- Flags (grounded config only; exactly one is required, otherwise the build is refused with exit 3): `--label-limit N` (pilot: first N turns of a seeded stratified sample, needs `--no-publish`), `--label-all` (full run: owner approval first), `--no-label` (retrieve only). Labelling works with `--no-score` (the label stage has its own judge) but needs a real judge model: `CXV_JUDGE_MODEL` must be set, not `none`. The flags are refused (exit 3) on a config without a `grounded` block.
- Candidates per turn: gold sections first, then retrieved ids, deduped, at most 6 (gold is never cut). The judge sees them in a seeded shuffled order (`random.Random("<seed>|<conversation_id>|<turn>")`) so position gives no hint; the `n -> chunk id` map is kept. Gold sections outside the top-k are read from the MultiDoc2Dial docs (the retrieve chunk store holds only retrieved chunks). Chunk text may contain its own `[1]` link markers; the judge ignores them (G.4: do not confuse them with the prompt numbering).
- Sample: train split only, stratified by domain x dialogue act (`respond_solution*`, `query_condition`, other) with `split.seed`; every prefix is proportional, so `--label-limit` N is a stratified sample.
- Output: `meta["grounding_labels"]["<turn idx>"] = {chunks: {id: supports|partial|irrelevant}, has_factual_claims, all_claims_supported, unsupported_claims}`. A verdict that misses, repeats or invents a chunk number, is malformed or contradicts itself is counted under `label.failure.<reason>` and the turn gets no entry (fail closed).
- Judge store: `$CXV_RUNS_DIR/label/judge-<digest>`; the digest covers model, `resources/grounding_rubric.md`, schema, effort and max tokens, so a rubric edit starts a new store. Re-runs and resumes reuse finished verdicts; a usage limit stops the run and it resumes later.
- Plan line before the run: number of calls and the wall-time estimate (10 s/call assumed, `--judge-concurrency` way). Metrics `label.*` (labelled, failures by reason, chunk label counts, tokens, wall seconds) go to the manifest (`build.grounded.label`) and MLflow.
- Changing the distractor seed or the chunk order changes the prompts and throws the cite cache away (full re-run).
- Also dropped: `has_url` (reply matches `URL_RE`, no call), `bad_verdict` (a sentence listed twice); chunk lists must be non-empty and the verdict is strictly typed (`"1"` or `true` is `schema_invalid`).
- Pilot numbers: `reports/data/grounded-label-sample.md`.

## Citation markers (task G.5, ADR-018)

`cx_voice.data.cite` puts `[n]` markers on grounded SFT targets (real human replies). `cxv data build` runs it from the G.4 variants stage (below).

- Claude never returns reply text. Code splits the reply into sentences (`split_sentences`, exact offsets; no split inside `2.0`, after `U.S.`, `e.g.`, `Dr.`, single initials or a leading list number; `!`, `?` and line breaks always split), Claude returns `{"citations": [{"sentence": i, "chunks": [n, ...]}]}`, code inserts the markers (`insert_markers`).
- Marker form: one space then `[n]` per chunk before the sentence's closing punctuation: `"... online [1][2]."`. `strip_citations` removes exactly that, so the reply comes back byte for byte (checked on every row).
- Only `supports` chunks may be cited (labels from G.3, passed with the chunks in `rag_context` order). Eval references keep the plain human reply; only training targets get markers.
- Drops, counted by reason: `preexisting_bracket` (the reply already matches `[n]`; no call made), `no_supports`, `no_sentences`, `schema_invalid`, `bad_sentence`, `chunk_out_of_range`, `cites_unsupported`, `no_citation`, `marker_check_failed`, plus the judge's own failure reason (timeout, ...).
- Call from G.4: build `CiteItem(key, reply, rag_context, labels_by_chunk_id, context)` per grounded target, built AFTER the final shuffle of supports and distractors (`key` unique, batch-safe, e.g. `score.custom_id_for`), `judge = make_cite_judge(cfg.score, runs_dir / "cite" / cite_run_name(cfg.score), ...)`, `results, report = run_cite_stage(items, cfg.score, judge, on_plan=log)`; keep rows whose `result.cited` is not `None` and call `assert_matches(result, row.rag_context)` on each (it raises if the chunk order differs from the one Claude saw, which would make `[n]` point at the wrong chunk); log `report.as_metrics()` (`cite.*`).
- Judge store `$CXV_RUNS_DIR/cite/judge-<digest>` (digest covers model, `resources/citation_rubric.md`, schema); re-runs reuse finished verdicts. Same backend as the scorer (`claude_cli`, thinking off).
- Pilot numbers: `reports/data/grounded-cite-sample.md`.

## Variants stage and flags (task G.4, ADR-018 amendment 1)

```bash
# pilot: 300 labelled turns, cite every resulting grounded train row (sample-sized Claude run)
uv run cxv data build --config configs/data/grounded-pilot.yaml --no-publish \
  --label-limit 300 --cite-limit 300
# uncited pilot (no cite calls): also needs --no-publish
uv run cxv data build --config configs/data/grounded-pilot.yaml --no-publish --label-limit 300 --no-cite
uv run python -m cx_voice.data.grounded_report <build dir> reports/data/grounded-pilot-sample.md
```

- Flags, exactly one of each pair is required on a labelling grounded build (exit 3 otherwise): label `--label-limit N` / `--label-all` / `--no-label`; cite `--cite-limit N` / `--cite-all` / `--no-cite`. `--label-limit`, `--cite-limit` and `--no-cite` need `--no-publish` (exit 3). The cite flags are refused with `--no-label` or without a `grounded` block. `--label-all` and `--cite-all` are Claude runs: owner approval first.
- `--label-splits train,dev,eval` (default `train`): splits the label stage labels. Dev/eval calls are an owner decision. Train order and cached train verdicts are unchanged when dev/eval are added.
- Output under the build dir: `grounded/sft/{train,dev}.jsonl`, `grounded/opsd/voice.jsonl`, `grounded/eval/eval-grounded-vE.jsonl` (frozen per E; a full build skips it while empty) and `grounded/manifest.json`.
- Read in the manifest: `mix` (available / target / planned / realised per split and variant; `converted`: grounded-eligible turns turned into not_covered, option (a); a `shortfall` means a scarce variant), `converted` (by split and domain), `grounded_share` (`share` on supply after conversion over the labelled train/dev splits, `projected_share` for a full label run), `small_talk_supply` (caps 3 / 10 / 25, with and without macro targets), `drops`, `chunk_filters`, `cite.mode` (`none` / `limit` / `all`), `skipped_files`.
- Length guards: documents block at most 8,000 characters (`too_long`); OPSD rows with `teacher_prompt` + other message contents over 12,000 characters are not written (`<variant>.opsd_too_long`; the SFT row stays), under the G.6 OPSD `max_length` 4096.
- A usage-limit pause in the cite stage exits like scoring (`paused_usage_limit`); finished verdicts are in `$CXV_RUNS_DIR/cite/judge-<digest>`, so re-running the same command resumes.

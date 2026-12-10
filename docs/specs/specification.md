# CX Voice — Technical Specification

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review (rewritten for ms-swift, ADR-012/013) |
| Last updated | 2026-12-09 |
| Related | [PRD](../product/prd.md) · [Architecture](../architecture/architecture.md) · [Implementation plan](../plans/implementation-plan.md) |

Requirement IDs (FR-*, NFR-*) refer to the [PRD](../product/prd.md). ms-swift references are to the pinned commit `93e0f54` (`docker/swift.Dockerfile`).

## 1. CLI

One entry point, `cxv` (Typer), running on the host. GPU work is ms-swift inside the `swift` image, always through `cxv queue`. Every command writes a JSON result to stdout and an MLflow run. Exit codes: `0` success, `1` error, `2` gate failed, `3` refused (precondition not met).

| Command | Does | Output | FR |
|---|---|---|---|
| `cxv data build --config <data.yaml>` | Load, clean, redact, de-macro, sample (with `score.max_turns`), score, format, split, publish | Hub dataset tag `vN` + dataset card; MLflow dataset input | FR-D1–D9 |
| `cxv prompts sync` | Register changed prompts in the MLflow Prompt Registry; prints `name -> version` | MLflow prompts, alias `in-use` | FR-D9 |
| `cxv data approve <vN>` | Mark a dataset version approved after sample review | MLflow tag `approved` on the build run + Hub tag `vN-approved` | FR-T3 |
| `cxv train run <swift.yaml> --data <vN> [--adapter <ref>] [--dry-run]` | Check `vN` approved; inject run keys (§3.3); write `resolved.yaml`; open an MLflow parent run (resolved YAML, `config_hash`, lineage); submit `swift sft\|rlhf <resolved.yaml>` to the queue; on success push the adapter/checkpoint to the model repo under `runs/<run_id>` | Adapter or checkpoint on the Hub; MLflow runs | FR-T1, FR-T2, FR-T5 |
| `cxv eval l1 --candidate <ref>` | Generate replies on `eval-vE` with `swift infer` (queued) and run L1 checks | L1 report | FR-E1, FR-T4 |
| `cxv eval l2 --candidate <ref> --baseline <ref>` | Pairwise judge, both orders | L2 report + traces | FR-E2 |
| `cxv eval calibrate --labels <file>` | Judge vs human agreement, position bias | Calibration report | FR-E3 |
| `cxv gate run --candidate <ref>` | L1 → L2 → decision against `gates/thresholds.yaml` | Pass: registered version (Hub repo + commit SHA, idempotent per SHA) with alias `candidate`. Fail: exit 2 | FR-E4, FR-E5 |
| `cxv publish` | For the `candidate` version: `swift export --merge_lora true --use_hf true` (queued) only merges the LoRA locally. cxv then pushes `adapter/`, `merged/` and the model card to the private model repo with `huggingface_hub` and creates Hub tag `vK`; MLflow version tag `hub_tag=vK`. Not `swift export --push_to_hub`: it uploads one directory to the repo root with no tag, and `hub_private_repo` defaults to false (ms-swift `swift/pipelines/export/export.py:42-50`, `swift/arguments/export_args.py:83`) | Hub tag `vK` with `adapter/`, `merged/`, `README.md` (private repo) | FR-P1, FR-P2 |
| `cxv serve set-stage <uat\|champion> <vK>` | Move the alias; for `uat`, restart `cx-voice-serve` on `merged/` at `vK` and smoke-test it | MLflow alias; endpoint serving `cx-voice-uat` | FR-P3, FR-P4 |
| `cxv feedback export --since <date>` | Export reviewed UAT feedback as a source dataset | Feedback dataset on the Hub | FR-U4 |
| `cxv queue submit --image swift -- <cmd...>` / `status` / `list` / `cancel` / `worker` | One-GPU FIFO queue. The worker stops `cx-voice-serve`, runs the job under the watchdog as a labelled, memory-capped `docker run` (ADR-011), and restarts serve only if alias `uat` exists. Each job is also recorded in MLflow (its own run, or `queue-<job_id>`): `queue.wait_s`, `queue.run_s`, `queue.exit_code`, host-wide `host.mem_*` metrics with a `host.mem_used_gb` series (and `gpu.util_pct` where the GPU reports it), tag `cxv.watchdog=killed`; best effort and time-bounded, never failing the job | Job ID, state, logs under `CXV_CACHE_DIR/queue` | FR-O1, FR-O2, NFR-4 |

`cxv data build` also takes `--eval-version E` (default 1), `--version vN`, `--no-score` (build without quality scores: `scored=false` in the manifest, card and MLflow, and `cxv data approve` then needs `--allow-unscored`), `--no-publish` (local files only), `--limit N` (with `--no-publish`), `--freeze-unscored-eval`, `--judge-backend {claude_cli,anthropic}` (overrides `score.judge.backend`), `--score-limit N` (pilot: score only the first N eligible turns; needs `--no-publish`, and `publish` refuses such a build) and `--judge-concurrency N` (parallel `claude -p` calls; default `CXV_JUDGE_CONCURRENCY` or 4). `--redact-workers N` (redaction processes; default `CXV_REDACT_WORKERS` or `min(8, cpus - 2)`, capped so free memory stays above `CXV_MEM_FLOOR_GB` at about 2 GB per worker; `1` is the serial path; the output is byte-identical for any N) and `--no-stage-cache` (recompute every stage). `redact` and `demacro` save their output in `<build dir>/.stages/` (never uploaded) keyed on input, resolved stage config and code version (stage source, contracts, Python and the analysis libraries), and a re-run with the same key logs `stage: <name> (cached)`; `clean` output is unredacted, so only `clean.meta.json` (key, counts, output sha256, report) is saved, `redact` is keyed on that sha256 and clean is skipped on a full hit and recomputed in memory on a redact miss; the manifest `build` section and the MLflow run record each stage's key and cached flag (with a budget also `sample`, never cached) and `redact_workers` (manifest `null`, MLflow param `"cached"`, when redaction came from the cache); the long stages log `<stage>: N/M conversations` about every 5% or 60 s (counts only). The data scorer defaults to `claude_cli`: it runs `claude -p` on the logged-in Claude subscription (no `ANTHROPIC_API_KEY`; preflight checks that `claude` is on PATH and logged in, exit 3 otherwise). `anthropic` uses the Message Batches API and needs the key. The manifest `build` section, the dataset card and the MLflow run record the backend (`score_backend`, `score_cli_version`). An unscored build refuses to create a new `eval-vE` tag unless `--freeze-unscored-eval` is given (a later scored build changes eval membership). Redaction also covers the xLAM gold call arguments (`meta.answers`), so the eval reference matches the redacted query. It refuses to publish `eval-vE` when the Hub tag exists with a different `sha256` (§2.4). **Tracking (FR-D9, task 1.7).** Every build that passes the option and judge checks opens an MLflow run `data-build-<UTC>` before the pipeline starts, published or not (tags `cxv.kind=data_build`, `cxv.config_hash`, `cxv.git_sha`, `cxv.publish`, `cxv.status`), logs the resolved config, the flags (`build.*`) and the judge model and rubric sha as params, stage metrics live (`stage.<name>.in|out|seconds`, `redact.progress` with step = conversations done, the report counters), system metrics, `judge.*` aggregates (calls, latency p50/p95, thinking tokens, usage pauses), and artifacts (`manifest.json`, `stage_summary.json`, `score_distribution.json`, `review_sample.json`: 50 redacted scored turns). It ends FINISHED, FAILED or KILLED (Ctrl-C; a usage-limit pause is KILLED with `cxv.status=paused_usage_limit`). `publish` reuses this run (renamed `data-build-vN`; `dataset_version` is still set only there, so `approve` finds it as before). Unreachable MLflow: exit 3 when publishing, one warning and no run otherwise. Judge calls are MLflow traces (`judge.score_turn`, inputs redacted text only) sampled by `CXV_TRACE_SAMPLE` (default 1.0 with `--score-limit`, else 0.02); tracing never fails a call. The prompts the code uses (student system, data-scoring rubric, teacher persona; the L2 rubric joins with task 4.2) are mirrored into the MLflow Prompt Registry by `cxv prompts sync` and at build start: a new version only when the sha256 changes, version tags `sha256`, `git_sha`, `git_dirty`, run tags `cxv.prompt.<name>=<version>`; a dirty-tree `--no-publish` build registers nothing; the alias `in-use` moves only on a published build from a clean tree; the code stays the source of truth and never loads prompt text from MLflow. SIGTERM/SIGHUP end a build like Ctrl-C (run KILLED). Run tags carry the status and exception class only (`cxv.error_type`), never error text, which can hold row content. `claude -p` runs with an allowlisted environment (no `HF_TOKEN`, `MLFLOW_*`, API keys). **Attempts and call metrics (task 1.5 tracking).** A run that spans usage-limit windows is one run per attempt, linked by `cxv.attempt_group` (`sha256` of the config hash, the judge-store name and the pilot flags; `-cN` after a completed cycle), `cxv.attempt`, `cxv.prev_attempt_run`, `cxv.stop_reason` (`completed`, `usage_limit`, `error`, `interrupted`), `cxv.limit_reset` and `cxv.stop_stage`. A limit-stopped attempt logs partial `score.*` / `label.*` call metrics and the store progress (`<stage>.items_done`, `items_total`, `progress`) before it ends KILLED. The real-call counters are persisted per attempt next to the verdict store (`attempts.json`) and every run logs the sum over the attempts (`judge.*`, `score.*`, `label.*`) plus `attempt.<n>.<stage>.*`. `judge.*` and `score.*` count real `claude` calls (a batch once; failed and fallback calls included), not items: `calls`, `latency_p50_s`, `latency_p95_s`, `fallback_items`, `fallback_rate`, `retries`, `failed_items` (score), per-call token percentiles; the label stage has `judge.label.*` and `label.*`. `result.metrics` is logged when the build ends. Traces carry `batch_size` and `batch_id`; a failed or partly invalid batch call has its own `judge.score_batch` trace; full scoring runs set `CXV_TRACE_SAMPLE=1.0`. `manifest.build` and the dataset card hold `mlflow_run_id` and `attempt_group`; `judge.batch_size` is a run param; queue job runs carry `cxv.git_sha` / `cxv.git_dirty`; the judge experiment helper logs a KILLED run on a limit. Runbooks: `docs/runbooks/data-build.md`, `docs/runbooks/mlflow.md` (Observing CX Voice in MLflow).

**Grounded label flags (task G.3, ADR-018).** A build whose config has a `grounded` block labels train-split agent turns after `retrieve` and needs exactly one of `--label-limit N` (pilot: the first N turns of a seeded, stratified sample; `N >= 1`; needs `--no-publish`; `publish` refuses such a build), `--label-all` (the full run, an explicit owner decision) or `--no-label` (retrieve only). A grounded build with none of them, two of them, `--label-limit` without `--no-publish`, or a judge model `none` while labelling, is refused with exit 3. On a config without a `grounded` block any of the three is refused with exit 3. They combine freely with the scoring flags: `--no-score` is allowed (the label stage has its own judge, but needs a real `CXV_JUDGE_MODEL`, not `none`), `--score-limit` and `--limit` are independent, and `--judge-backend` and `--judge-concurrency` apply to both judges. Same backend and model as `score.judge`, thinking off. `--label-splits train[,dev][,eval]` (default `train`; distinct values of `train`, `dev`, `eval`, else exit 3; refused with `--no-label` or without a `grounded` block) chooses the splits the label stage labels; labelling dev or eval turns is an owner decision. Until dev is labelled, `min_grounded_share` counts train only (§3.4). `--label-cache-only` (G.9) reads the labels from the label store only: no judge or `claude` process is started, and the first stage run that finds a turn without a stored verdict (or one stored for a different prompt) fails (`LabelCacheMiss`, exit 1, counts and first `custom_id` in the message) before any row is built; it needs `--label-all` or `--label-limit` and `--no-score` (exit 3 otherwise: the score stage would start `claude`), and a non-empty store (checked before the pipeline starts, never created).

**No citation stage (task G.8, ADR-018 amendment 3).** Grounded targets are the real agent replies, unchanged: there are no citation markers and no cite flags (`--cite-limit`, `--cite-all` and `--no-cite` were removed with the G.5 stage). A labelling build is a pilot only through `--limit`, `--score-limit` or `--label-limit` (each needs `--no-publish`); a `--label-all` build is a full build (`min_grounded_share` refuses, an empty grounded eval file is skipped). The default local directory gets a suffix per flag (`-label<N>`, `-ls<splits>` when `--label-splits` is not `train`). Amendment 5 (G.10) replaces G.5 with **link target building** (rules 1-4 in §2.2): targets stay the real agent text, except that a URL that matches a shown chunk becomes `{{link:n}}` and one closing link line may be appended; the build stage lands in a follow-up to the G.10 contract PR.

**Grounded output layout (task G.4).** A labelling grounded build writes, next to the plain files: `grounded/sft/train.jsonl`, `grounded/sft/dev.jsonl`, `grounded/opsd/voice.jsonl` (train prompts only; OPSD rows whose `teacher_prompt` plus other message contents exceed 12,000 characters are not written, counted `<variant>.opsd_too_long`), `grounded/eval/eval-grounded-vE.jsonl` (frozen like `eval-vE`; a full build never writes or freezes it while it would be empty: skipped, warned and listed in `skipped_files`) and `grounded/manifest.json` (counts, drops, available / target / planned / realised per variant and split, small-talk supply, `grounded_share` with the projected value, `urls` (`chunks_shown`, `chunks_with_url`, `targets_with_url` by variant, `chunks_linkable`, `chunks_not_linkable`, `chunks_by_link_source`: `url` / `source_page` / `none`, ADR-018 amendment 5), `chunks_with_bracket_numbers`, `supports_per_grounded_row` (by split: rows by number of supporting chunks shown), `hold_sources`, file sha256). The plain `manifest.json` repeats a summary under `build.grounded.variants`. Report: `python -m cx_voice.data.grounded_report <build dir> <out.md>`. **Conversion and eval lineage.** Option (a) conversion (ADR-018 amendment 2) also runs on dev and eval once those splits are labelled, so the planner is part of the lineage of the frozen `eval-grounded-vE` file: a change to the conversion rules, their order or seed changes that file and needs a new `E`. Conversion prefers turns that keep a same-domain irrelevant chunk and skips turns whose earlier agent turns already cover at least 50% of the real reply's content words; the manifest `converted` section records `answer_in_context_excluded` by split and `filler_only` (converted vs grounded rows with cross-domain fillers only).

Runbook: `docs/runbooks/data-build.md`.

**Grounded eval (task G.7, ADR-018).** `cxv eval grounded --eval <file> --replies name=path [--replies name=path ...] [--judge/--no-judge] [--judge-limit N] [--judge-model name ...] [--name <name>]` compares replies files (JSONL `{id, reply}`, exactly one row per grounded item of the eval file; written by generation, not by this command) on the same grounded eval set and writes `reports/eval/grounded-compare-<name>.md` and `.json` (input files by name only, no local paths). Per model: the grounded hard limits (module constants in `cx_voice.eval.grounded_l1`, not in `GateThresholds`, until M4 wires it into `cxv gate`): two hard limits, each max 0 items, both on the raw reply: **`raw_url`** (ADR-018 amendment 5): a reply writes **no raw URL** (`urls_in`, §2.2: one per whitespace-separated token, bare domains included, a shown chunk's url too), the model links only through `{{link:n}}` (§2.2 Links); **`bad_link`**: `link_problems(reply, rag_context, links_allowed=True)` returns `malformed_link`, `unresolved_link` or `link_not_linkable` (a placeholder that does not resolve to a linkable chunk of the item; a MultiDoc2Dial chunk resolves although it has no url), checked on the raw reply; a link on an `abstain` / `small_talk` item (`links_not_allowed`) and more than 2 links (`too_many_links`) are NOT hard limits; soft rates **`link_present_rate`** = `answer` items whose **main supporting chunk** (§2.2, `main_supporting_position`: the same rule as target rule 3) is linkable and whose reply has a `{{link:n}}`, over those items, and **`link_absent_rate`** = every other item (main chunk not linkable or none, `abstain`, `small_talk`) whose reply has none, over those items, each reported with its applicable-item count and `n/a` when that count is 0 (a link on an `abstain` / `small_talk` item is a `link_absent_rate` miss and is also counted in the informational `links_not_allowed_rate`); soft **`too_many_links_rate`** (items with more than 2 links, no limit); a well-formed placeholder is content for the behaviour classifier, like a URL; plus, as information only, the share of items per `render_links` flag (§2.2; `link_no_url` is expected on every link with MultiDoc2Dial, so render does not count against the model). Replies carry no citation markers, and a stray `[n]` is not a hard-limit violation. From a documented rule-based behaviour classifier (`answer`, `hedged_answer` = a hold phrase plus content, `abstain`, `small_talk`, `empty`; in a hold reply a URL or a digit is content, asks and requests for the customer's details, whole filler / empathy / small-talk pieces with fixed tails and forms of address, echoes and the agent's own process are excused, any other statement is content (fail closed), and a non-ask question is content only through an assertion, instruction or offer; hand-audited on ABCD hold turns, precision `hedged_answer` 80/100 and `abstain` 99/100): abstention accuracy (a `hedged_answer` counts as wrong) and false-abstain rate overall and by domain with Wilson 95% intervals (MultiDoc2Dial domain from the retrieval query's product hint, or the source, e.g. `abcd`; a MultiDoc2Dial `answer`/`abstain` item without a domain refuses with exit 3), `hedged_answer_rate`, caveat retention, `raw_url_rate`, `bad_link_rate` (the hard limits as rates), `bracket_marker_rate` (soft: items whose reply holds a bracketed number such as `[1]`) and the behaviour confusion per `expected_behavior`. Optional per-reply judge scores (rubric `resources/grounded_judge_rubric.md`; `claude_cli` by default, thinking off; not a gate judge): `faithful` = every claim backed by **any shown document**, and a claim made with a `{{link:n}}` backed by document `n` (amendment 5). The judge sees `Document n` with `n` the placeholder position and `(linkable)` on a linkable chunk, never a url; the rubric reads a placeholder as a pasted link, not a claim and not a human-likeness defect, and a URL written out in a reply as an unbacked claim (G.10 review; rubric sha256 `901339a8...` replaces `21479a4b...`, so L2 scores from before G.10 are not comparable), `human_likeness` 1-5 and `correctness` 1-5. There is no per-citation judge field (`unbacked_by_cited_chunk` was removed in G.8). The judge fails closed: rates and means are over the sampled items with a failed verdict counted as not faithful and 1/5, next to the valid-only values and the failures per model, and a paired L2 delta counts a failure against the model whose verdict failed. Deltas against the first `--replies` use paired bootstrap 95% intervals (2,000 resamples, seeded). The prompt template recorded is the eval build manifest's (`template`) when one sits next to the eval file or one level up, else the code's. Exit 2 when any model fails a hard limit (the report is still written), 3 on preconditions (unreadable or incomplete inputs, `--judge-limit`/`--judge-model` without `--judge`, no judge model or login). Typer usage errors (unknown option, missing `--eval`) also exit 2. No MLflow run yet (M4). Runbook: `docs/runbooks/eval-grounded.md`.

Preconditions (exit 3): training on an unapproved dataset; `--adapter` not on the Hub; publishing without a `candidate` alias; `set-stage uat` on a version without a model card; MLflow unreachable or rejecting the login; a dirty git tree for a release run.

## 2. Data contracts

JSONL rows pushed to the dataset repo. Training files use **ms-swift's dataset format** so ms-swift reads them with no plugin. Fields marked * are required. Pydantic models in `cx_voice.common.schemas` validate every row before publish.

### 2.1 Conversation (loader output, internal)

| Field | Type | Notes |
|---|---|---|
| `conversation_id`* | string | `<source>:<original id>` (`^[a-z0-9_]+:.+$`); the prefix must equal `source` |
| `source`* | enum | `abcd`, `twitter`, `ubuntu`, `xlam`, `bitext`, `multidoc2dial` (grounded docs + dialogues, ADR-018), `feedback`, later `cx` |
| `license`* | string | SPDX-style id or `unknown` |
| `turns`* | list | At least one; `{role: customer\|agent\|tool, text, ts?, action?}` |
| `intent` | string | Optional |
| `meta` | object | Optional. Loader keys such as `dialogue_key`. De-macro (1.4) adds `macro_turns`: sorted 0-based indices into `turns` of agent turns flagged as macros. 1.6 must not use them as SFT targets; they may stay as context, but an OPSD prompt is not built for a macro turn. The scorer (1.5) adds `turn_scores`: `{"<turn index>": float}` (string keys, as the data goes through JSON) for agent turns, scores 0-1. It also adds `hard_flag_turns`: sorted 0-based indices of agent turns the judge flagged `claims_human` or `unsafe`; they are not in `turn_scores`. 1.6 skips targets below `score.min_score` (counted `low_score_target`, the turn stays as context), never uses a `hard_flag_turns` turn as a target at any `min_score` (including 0.0), and sets `SFTRow.score` from the turn's own score. In a conversation that has `turn_scores`, an agent turn absent from it is unscored (judge refusal, `max_tokens`, API failure) and is not a target (fail closed) |
| `language`* | string | ISO 639-1, lowercase two letters (`^[a-z]{2}$`) |

**`meta.grounding_labels`** (label stage, G.3; `multidoc2dial` conversations, train split only): `{"<turn index>": {"chunks": {"<chunk id>": "supports"|"partial"|"irrelevant"}, "has_factual_claims": bool, "all_claims_supported": bool, "unsupported_claims": [str, at most 150 characters each]}}`, labels of the chunks of that turn's candidate set (gold sections first, then retrieved, deduped, at most 6; shown to the judge in a seeded shuffled order). `supports`: the chunk alone backs a factual claim of the real reply; `partial`: related but backs none on its own; `irrelevant`: otherwise. A verdict that does not label every candidate exactly once, is malformed, or is inconsistent (`all_claims_supported` with unsupported claims or without a `supports` chunk; not all supported with no unsupported claim; no factual claim with a `supports` chunk or unsupported claims) is a counted failure and leaves **no entry** for that turn (fail closed: the turn is not usable). The labels live in memory for the same build (G.4) and in the judge store; they are not written to a stage file.

### 2.2 SFT row → `sft/{train,dev}.jsonl`

| Field | Type | Notes |
|---|---|---|
| `messages`* | list | At least 2 `{role: system\|user\|assistant\|tool, content}`; ends with the target agent turn (`assistant`), which must not be empty |
| `id`*, `source`*, `license`* | string | Lineage columns. With the default `remove_unused_columns: true`, ms-swift's loader drops them on load (keeps only its `standard_keys`: `swift/dataset/loader.py:68`, `swift/dataset/preprocessor/core.py:295-301`), so they cost nothing in training |
| `score` | float | Scorer result, 0–1 |
| `rag_context` | list | Grounded rows only (ADR-018): the retrieved chunks shown in the prompt, raw, as `RagChunk` (below), in the order they are shown. The name is `rag_context`, not `context`, because `EvalItem.context` (§2.4) already means the conversation; it is the same name on every row type |
| `variant` | enum | Grounded rows only: `grounded` (answer from the docs; a link only as a `{{link:n}}` placeholder, below), `not_covered` (the docs do not cover it: abstain / "let me check"), `small_talk` (no docs) |
| `retrieval` | object | Grounded rows with docs: `RetrievalRecord` (below), the lineage of the retrieval call |

**`RagChunk`** (field names follow the OSCAR data-service contract v3; only `id`, `title` and `content` are required, because `/search/mop` today returns only `{title, url, content}`):

| Field | Type | Notes |
|---|---|---|
| `id`* | string | Non-empty. The index chunk key (OSCAR `documentId`, e.g. `confluence-5559780208_chunk-12_3f9a1c2e`). When the backend returns none: `chunk_id_fallback(url, title, content)` = first 16 hex chars of `sha256(url + "\n" + title + "\n" + content)` (a missing url counts as `""`). Chunks are deduplicated on `id` |
| `title`* | string | May be empty |
| `content`* | string | Non-empty, not blank. Shown to the model verbatim (§2.7) |
| `url` | string | `http(s)://…` when present; an empty string is stored as `null` (production has null and empty urls). **Never shown to the model**. With a url the chunk is linkable (`link="yes"` in the prompt, §2.7) and the serving layer puts the url in place of a `{{link:n}}` naming it (`render_links`, below). Never filled with an invented value: a MultiDoc2Dial chunk is linkable as a source page with `url: null` (below) |
| `doc_id` | string | The article (OSCAR `docId`) |
| `chunk_index` | int | Reading order in the article (OSCAR `chunkId`), >= 0; `null` means 0 |
| `source_system`, `knowledge_domain` | string | e.g. `confluence`; for DevHub the domain is the product (`MetaDefender-Core`) |
| `tags` | list | Index tags; the access-safety deny list applies to them (§3.4) |
| `last_updated` | string | **Last exported**, not last edited: OSCAR `updatedAt` is the Blob export time. `YYYY-MM-DD` or a full ISO 8601 datetime (`YYYY-MM-DDTHH:MM…`) |
| `ingested_at` | string | When the chunk was indexed; same formats |

**`RetrievalRecord`**: `backend`* (non-empty: `multidoc2dial`, `oscar_rag`), `index_version`* (non-empty: index build date or data commit), `query`* (the query sent), `top_k`* (>= 1, the k actually used), `called_at`* (ISO 8601 datetime of the call, with a timezone, e.g. `Z` or `+00:00`), and optional `index_name`, `filters` (object sent with the query, e.g. a `knowledgeDomain` product filter), `access_mode` (what guarantees no restricted chunk came back, e.g. `mop_public_only`, §3.4) `filled_fields` (the `RagChunk` field names the backend actually filled; unknown or repeated names are rejected), `retrieved_ids` (ids the backend returned after access-safety drops, in rank order), `distractor_ids` (irrelevant chunks added, §2.7), `removed_ids` (supporting chunks removed to make a `not_covered` row) and `dropped` (access-safety drops by reason, counts >= 0, §3.4).

**Grounded row rules** (`SFTRow`, shared helper with §2.3 and §2.4): `variant` and `rag_context` are both present or both absent (plain voice rows are unchanged); `retrieval` needs `rag_context`. `small_talk` ⇒ `rag_context: []` and no `retrieval`; `grounded` / `not_covered` ⇒ non-empty `rag_context` and `retrieval`. Chunk ids are unique within a row. Every chunk content appears verbatim in **one** prompt message (any message except the target), **in `rag_context` order**: a layout-agnostic check that the prompt really shows the docs and that position `n` is the n-th document the model saw (ADR-018 amendment 5 brings the order rule back for `{{link:n}}`). **Link rules** on the target (last assistant message) of every variant (`link_problems`, below): no raw URL; no malformed placeholder; a `{{link:n}}` only on a `grounded` target, with `1 <= n <= len(rag_context)` naming a linkable chunk, at most 2 per target. The target is real human agent text; the only changes the builder may make are the link rules 1 and 3 below. Bracketed numbers in a target are not a contract matter, but the builder drops a grounded candidate whose reply holds one (`grounded.bracket_marker`, `cx_voice.data.variants.BRACKET_MARKER_RE` = `\[\d+\]`): MultiDoc2Dial replies carry span-id artifacts such as `.s [25]`, and training on them would teach the model to write citation-like markers.

Pattern (compiled with `re.IGNORECASE | re.ASCII`): `URL_RE` matches `http://` or `https://`; `www.` at a word start (`\bwww\.`, so `Awww.` is not a URL); a bare domain followed by `/` (one or more dot-separated `[a-z0-9-]` labels, a dot and a TLD in the static list `URL_PATH_TLDS`: `URL_TLDS` plus the English-word country codes `be`, `to`, `me`, `in`, `at`, `la`, `im` and common link TLDs such as `online`, `site`, `store`, `page`, `help`; not any alphabetic word, so `St.Louis/MO`, `Dept.of/Health`, `Sr.Manager/Lead`, `vs.it/them` and `form.pdf/scan` do not match); or a bare domain without a path whose TLD is in `URL_TLDS` (the old 12 `com|org|net|gov|edu|io|co|us|uk|info|biz|mil` plus common generic TLDs such as `ai`, `app`, `dev`, `ly`, `gl`, `tv`, `xyz` and common country codes such as `ca`, `de`, `fr`, `au`; country codes that are English two-letter words such as `in`, `is`, `it`, `to`, `me`, `so`, `be`, `am`, `pm` and file extensions such as `pl`, `cc` are left out, so they count only with a path). A domain right after `/` or `\` is part of a file path and does not count. `visit ssa.gov`, `bit.ly`, `t.co/x`, `youtu.be/x`, `example.com/refund`, and the domain of `help@ssa.gov` match; `e.g.`, `a.m.`, `U.S.`, `3.50`, `form.pdf`, `install.pl`, `node.js`, `ok.so` and `/etc/cron.daily/` do not. **Known false negatives** (accepted: the model links through `{{link:n}}`, and an invented domain of these shapes is rare in CX replies): a bare domain without a path on a TLD outside `URL_TLDS` (`example.it`, `x.be`) and with a path on a TLD outside `URL_PATH_TLDS` (`example.it/x`); a scheme or `www.` is always caught. Measured on the local G.9 build's cleaned agent turns (with the static path list), the change from the 12-TLD pattern changes no ABCD (77,098), MultiDoc2Dial (26,476) or Bitext (26,872) turn; it adds hits only in Twitter (239 → 397 turns, e.g. `Amazon.de`) and Ubuntu (15,162 → 15,683, e.g. `pastebin.ca`), almost all real domains.

**JSONL wire format of the grounded columns.** ms-swift reads the JSONL with the Hugging Face `json` builder (`hf_load_dataset('json')`, `swift/dataset/loader.py:59`), which infers one Arrow schema from the first chunk of the file (10 MB by default) and casts the rest to it before any column is removed. Nested objects whose keys differ from row to row (chunks with and without `url`/`tags`, `small_talk` rows with `[]`, a column that is null in the whole first chunk) raise `CastError`/`TypeError`. So in published JSONL, `rag_context` and `retrieval` are **compact JSON strings** (`json.dumps(..., sort_keys=True, separators=(",", ":"))`, `None` fields of the records left out). In Python they stay typed (`list[RagChunk]`, `RetrievalRecord`), and the models accept either a list/dict or such a string on input. Rows are written with `cx_voice.common.schemas.jsonl_dict(row)`: plain rows as `model_dump(mode="json", exclude_none=True)` (unchanged); grounded rows also always write `rag_context`, `variant` and `retrieval` (eval: `rag_context`, `retrieval`, `expected_behavior`), so every row of a grounded file has the same key set. A `small_talk` row writes `"rag_context": "[]"` and `"retrieval": "null"` (a JSON string, never a JSON null). `score` must be set on all rows of a file or on none. A CPU test loads a heterogeneous grounded file with `datasets` and a tiny chunk size (`tests/common/test_grounded_jsonl.py`).

URL helpers in `cx_voice.common.schemas` (used by the row rules, the grounded builder, `render_links` and the L1 check): `url_spans(text)` / `urls_in(text)` work per whitespace-separated token that holds a `URL_RE` match. `url_spans` covers the **whole token** without leading `OPENING_PUNCT` (`([<"'`) and trailing `URL_TRAILING` punctuation (`.,;:!?)]>"'`, never a brace), so removing a span leaves no partial URL (`ftp://files.x.org`, `//cdn.example.com/x`, `link:https://x`) and a placeholder glued into a URL (`https://x.com/{{link:1}}`) goes with it, leaving no `}}`. `urls_in` returns, per token, the text from the first `URL_RE` match to the span end, the key rule 1 matches: `"see https://x.gov/a."` → `["https://x.gov/a"]`, `"ssa.gov or www.va.gov"` → two. (`unprovenanced_urls` and the verbatim-copy rule of amendment 3 are retired.)

**Links: `{{link:n}}`** (ADR-018 amendment 5, owner decisions 2026-12-10). The customer sees a real URL pasted inline, as in a human chat, but the model never types one: it picks the document `n`, and the serving layer pastes the url.

- **Grammar.** Exactly `{{link:n}}` (`LINK_RE`): lower case, no spaces, no leading zero, and **standing alone**: preceded by the start of the text, whitespace or opening punctuation `([<"'`, and followed by closing punctuation `.,;:!?)]>"'` and then whitespace or the end. A placeholder glued to other text (`{{link:1}}/extra`, `x{{link:1}}`, `{{link:1}}.com`, `{{link:1}}{{link:2}}`) is malformed, so it can never render as part of a longer URL. `n` is the **1-based position** of the chunk in the row's `rag_context`, which the prompt shows as `<document id="n" ...>` (§2.7). Not the chunk `id`: ids are 16-hex fallbacks or long OSCAR keys (`confluence-5559780208_chunk-12_3f9a1c2e`) that the model would have to copy character for character, while positions are small integers (k is capped at 5 plus distractors) and only need the order rule above. Anything that looks like a placeholder but is not a valid one at the same place (`LINK_LIKE_RE`: `{{ link:1 }}`, `{link:1}`, `{{Link:1}}`, `{{links:1}}`, `{{link:0}}`, `{{link:n}}`, an unclosed `{{link:1`, `{{link:1}}}`) is malformed; other braces (`{{name}}`) are not link-like.
- **Linkable chunks.** `RagChunk.linkable` (a derived property, never stored, so the JSONL wire format and every stored chunk are unchanged) is true when the chunk has a non-empty `url` (`link_source = "url"`) or when its `source_system` is in `LINKABLE_SOURCE_SYSTEMS` = `{"multidoc2dial"}` (`link_source = "source_page"`: MultiDoc2Dial documents are real DMV / SSA / studentaid / VA pages, owner decision). No url string is ever invented for a source page: `url` keeps its `^https?://` pattern and stays empty, so nothing fake can reach a prompt, a target or a rendered reply. Linkable stays per chunk: a chunk with no url from any other source (an OSCAR chunk with a null url, for example) is not linkable. The prompt marker, the row rules and target rule 3 key on `linkable`; rule 1 and rendering key on `url`. The grounded manifest counts shown chunks by link source (`urls.chunks_linkable`, `urls.chunks_not_linkable`, `urls.chunks_by_link_source`).
- **Where.** Only in `grounded` targets (and `answer` eval references), and **only naming a linkable chunk**; `not_covered` and `small_talk` targets have none. At most `MAX_LINKS` = 2 per target. No raw URL in the target of any grounded-file row (all three variants). Earlier assistant turns in the prompt are history, not targets: a real agent turn there may hold a URL, as at serving, where the customer saw the rendered url.
- **Resolve (validation)** — `cx_voice.common.schemas.link_problems(text, chunks, *, links_allowed)` → the broken rules in a fixed order, from `raw_url`, `malformed_link`, `links_not_allowed`, `unresolved_link` (`n` > number of chunks), `link_not_linkable` (`n` names a chunk that is not linkable), `too_many_links`. A placeholder **resolves** when it names a linkable chunk of the row; no url is needed, so a placeholder on a MultiDoc2Dial chunk resolves. The row validators and the eval L1 checks use it. Helpers: `links_in(text)` (the `n` of every valid placeholder, in order), `malformed_links(text)` / `malformed_link_spans(text)`, `link_placeholder(n)`.
- **Main supporting chunk** (one rule for target rule 3 and the eval L1 link rates; `cx_voice.common.schemas.main_supporting_position(rag_context, retrieval)`, with `supporting_positions` for all of them). The supporting chunks of a `grounded` row or an `answer` eval item are the chunks of `rag_context` not in `retrieval.distractor_ids` (the builder lists every shown non-supporting chunk there). The main one is the best-ranked of them by the retriever (lowest index in `retrieval.retrieved_ids`; a chunk that was not retrieved, such as an injected gold section, ranks after every retrieved one), ties broken by prompt position. It is computed from the row alone, so the builder and the eval agree without the G.3 labels; `None` when no chunk supports. So that it is never silently wrong, a `grounded` row (SFT and OPSD) and an `answer` eval item **must** carry `retrieval.distractor_ids` (`[]` when every shown chunk supports), naming only chunks of `rag_context` (row rule, G.10 re-review).
- **Render (substitution)** — `cx_voice.common.links.render_links(reply, chunks)` → `RenderedReply(text, flags, linked)`; serving and the UAT app call it before a reply reaches the customer. Every placeholder naming a chunk with a url becomes that url (`linked`). Everything else link-like is **removed and flagged**, one flag per case: `raw_url` (a URL typed by the model, even one equal to a chunk url, so an invented link is never sent; the whole URL token goes, with any placeholder glued into it), `malformed_link` (the whole whitespace-separated token goes, so no brace or glued text survives), `unresolved_link` (names no chunk), `link_not_linkable` (names a chunk that is not linkable: a model error) and `link_no_url` (names a linkable chunk that has no url: nothing to substitute, e.g. a MultiDoc2Dial chunk offline; it resolves, so it is not a model error). More than 2 placeholders are flagged `too_many_links` and all rendered (each is a shown chunk's url). A removal tidies its line so no dangling lead-in is sent: when the link ends its sentence and the clause before it (from the last sentence end on the line) is a lead-in (it holds no other placeholder, and it is empty, ends with `:` or a dash, or has at most 3 words, no comma, and ends with a `LEAD_IN_WORDS` word: "See", "Here you go", "Check it out"; `I'll check that, {{link:3}}` is content), the whole clause goes, and a line left empty goes with its line break; when the clause is content but its last comma- or semicolon-separated part is such a lead-in, that part goes with its comma (`You can renew your license online, see {{link:2}}` → `You can renew your license online`); otherwise only the link goes, with the space and a `:` before it, an empty `()` around it, a `,` / `;` left before punctuation (`More info here, {{link:2}}. Thanks!` → `More info here. Thanks!`), and an `and` / `or` only when it joined the removed link to another link (`See {{link:2}} and {{link:1}}` and `See {{link:1}} and {{link:2}}` → `See <url 1>`; `Here you go {{link:2}} or call 555-1234.` keeps its `or`). Content is never removed: `You can apply for benefits on the SSA website {{link:2}}` → `You can apply for benefits on the SSA website`. A reply empty after removal is flagged `empty_reply`. A reply with nothing to render is returned unchanged, byte for byte.
- **Example** (grounded row; chunks `[c_fees (not linkable), c_renew (linkable)]`, shown as `<document id="1">` and `<document id="2" link="yes">`; `c_renew` is the main supporting chunk):

  | | |
  |---|---|
  | Real agent reply | `You can renew online up to 30 days early.` |
  | SFT target (rule 3) | `You can renew online up to 30 days early.\nHere's the article: {{link:2}}` |
  | Rendered, `c_renew.url = https://dmv.example.gov/renew` | `You can renew online up to 30 days early.\nHere's the article: https://dmv.example.gov/renew` |
  | Rendered offline, `c_renew` a MultiDoc2Dial page (no url) | `You can renew online up to 30 days early.` (flag `link_no_url`) |
  | Same row, `c_renew` not linkable | target = the real reply, byte for byte (nothing appended) |

- **Target building** (replaces G.5; implemented in G.5, `cx_voice.data.link_targets`). Targets stay real agent text; these are the only edits:
  1. **Matching URL → placeholder.** A URL in the real reply (`url_spans`) that matches the `url` of a chunk shown in that row under `normalise_url` becomes `{{link:n}}` for that chunk (`cx_voice.common.links.chunk_for_url(url, rag_context, prefer=supporting_positions(...))`: when several shown chunks share the url, the main supporting chunk, then the other supporting ones, then the first in prompt order); only the URL span is replaced, surrounding text and punctuation are kept. A chunk without a url matches nothing.
  2. **Other URL → drop.** A grounded candidate whose reply holds a URL that matches no shown chunk is dropped and counted, `grounded.url_not_in_context` (it would teach link invention). Hold and small-talk targets keep their no-URL filters.
  3. **No link → one appended line, only when the main supporting chunk is linkable.** (Main supporting chunk: the definition above, the same one the eval uses.) A grounded target with no placeholder after rule 1, whose main supporting chunk is linkable, gets exactly one closing line: `target = reply + "\n" + line`, `line` a real agent link phrase mined from the chats (e.g. `Here's the article: {{link:n}}`) holding exactly one `{{link:n}}`, `n` that chunk. When that chunk is not linkable nothing is appended and the target is the real reply, byte for byte. The agent's text is never reworded. Hard check: `target` minus `"\n" + line` is byte-identical to the real reply, else the candidate is dropped, `grounded.link_line_not_identical`.
  4. **At most 2.** A target with more than 2 placeholders after rule 1 is dropped, `grounded.too_many_links`. Placement is the agent's (rule 1) or its own closing line (rule 3). There is no fraction setting: a link is added whenever the chunk is linkable, at most 2.

  `grounded.bracket_marker` stays. **Built in G.5** (`cx_voice.data.link_targets.build_link_target`, `cx_voice.data.link_mining`). Decisions beyond the four rules: (a) **a URL that matches only a non-supporting chunk is dropped**, `grounded.url_not_supporting`, not mapped: the L2 rule is that a claim next to `{{link:n}}` must be backed by document `n`, and a distractor never backs it, so mapping would train an unfaithful link (a URL shared with a supporting chunk still maps to the supporting one, `prefer`); (b) a URL that cannot become a standalone placeholder (glued to text, `link:https://x`) or a reply that already holds a link-like string drops the row, `grounded.link_malformed`; (c) the cap check and the 1000-character target cap (`MAX_TARGET_CHARS`) run on the finished target, so the appended line counts; (d) **the closing lines** are the templates of `resources/link_phrases.json`, mined by `python -m cx_voice.data.link_mining` from the agent turns that hold a URL in the ABCD, Twitter and Ubuntu loader output (URLs are stripped by `clean`, so the miner reads the loaders): the clause before the URL (and at most 4 words after it) is normalised to a template with one `{{link:n}}`, kept only when every word is in an allow-list of function words and generic link words (so no brand, name, handle, number or address passes), it has 2 to 9 words, is a whole line (a colon before the link or a link noun such as "link", "article", "steps") and was seen at least 5 times; the file records the source counts and the candidates filtered out per reason. A row's template is chosen by a seeded hash of its row id (`pick_template`), so it never depends on build order. The manifest records `links.phrases` and `links.phrases_sha256`. Counts in the grounded manifest (`links`): `mapped` (rule 1), `appended` and `appended_by_phrase` (rule 3), `main_not_linkable` (kept rows where nothing could be appended), `chunks_linkable` / `chunks_not_linkable`, `drops` by reason (`url_not_in_context`, `url_not_supporting`, `too_many_links`, `link_malformed`, `link_line_not_identical`) and `by_split`; MLflow metrics `variants.links.*`. The N6 publish guard (`link_targets_refusal`, `cxv data build` exit 3) is removed.
- **URL normalisation for rule 1** (`cx_voice.common.links.normalise_url`): scheme dropped (`http`, `https` and none are equal); host lower-cased, leading `www.`, trailing dot, user info and default ports 80 / 443 dropped; empty path segments dropped (a trailing slash and `//` do not matter); percent escapes made canonical (RFC 3986 6.2.2: unreserved characters decoded, other escapes upper-cased); a **version segment** (a whole path segment, other than the last one, matching `v\d+(\.(\d+|x))*`, `\d+(\.(\d+|x))+`, `latest`, `current` or `stable`, case-insensitive: `v5`, `v5.2.1`, `5.2`, `5.x`; a bare number such as `12345` or `2024` is an id or a year and is kept; the last segment names the page, so `/releases/5.2` and `/channels/stable` are kept) replaced by `{version}`; path case kept; query keys `utm_*`, `fbclid`, `gclid`, `mc_cid`, `mc_eid` dropped and the rest sorted; fragment dropped, except a hash route (starting with `/` or `!`, `#/account/renew`), which names a page of a single-page app and is kept. `https://www.Docs.example.com/core/v5.2/install/?utm_source=x#top` and `docs.example.com/core/5.3/install` both give `docs.example.com/core/{version}/install`.

Message rules (all training and eval rows): a `system` message may only be the first message; at least one `user` message; the last message is non-empty. Unknown columns are rejected (all §2 models use `extra="forbid"`).

Loss is on the last assistant turn only: `loss_scale: last_round` in the SFT config.

### 2.3 OPSD prompt row → `opsd/voice.jsonl`, `opsd/base.jsonl`

| Field | Type | Notes |
|---|---|---|
| `messages`* | list | Chat messages ending with a customer (`user`) turn |
| `teacher_prompt` | string | Required on voice rows, absent on base rows. Replaces the content of the last user message **for the teacher only** (ms-swift `swift/rl_core/data.py:88-104`). Built by `cx_voice.train.privileged.build_teacher_prompt(prompt, resources/persona.md [+ exemplars])`; must contain the customer turn. A standard ms-swift column (`swift/dataset/preprocessor/core.py:35`), so it survives column removal |
| `teacher_id`* | enum | `voice` (file `voice.jsonl`) or `base` (tools, policy; file `base.jsonl`). Not a standard ms-swift column: it reaches the trainer only with `remove_unused_columns: false` (§3.4) |
| `tools` | list | Tool schemas, `base` rows only (xLAM), in ms-swift's `tools` format |
| `id`*, `source`*, `license`* | string | |
| `rag_context`, `variant`, `retrieval` | | Grounded rows, as in §2.2 (JSON strings in JSONL, same key set on every grounded row). The chunks are in the student prompt (the last user message, §2.7), so the teacher sees them too; only the persona is hidden |

Row rules (`OPSDRow`): the message rules of §2.2 apply, but `messages` end with a non-empty `user` turn; `teacher_prompt` is required iff `teacher_id: voice` and must contain the last user turn's content; `tools` only on `base` rows. Grounded rows follow the §2.2 grounded rules except the target rules (there is no target), must have `teacher_id: voice`, and since the docs are in the last user message and `teacher_prompt` must contain that message, the teacher prompt contains the docs automatically.

Base rows in **dynamic self-teacher** mode (no `teacher_model`, no `teacher_model_server`): they have no `teacher_prompt`, so the teacher is the student itself on the same view and they add no distillation signal; they count only through `sft_alpha` (`swift/rlhf_trainers/rollout_mixin.py:211-218`). `sft_alpha` adds the SFT loss only on dataset-sourced batches (`data_source != STUDENT`, `gkd_trainer.py:191-192`), which occur with probability `1 - lmbda` (`gkd_trainer.py:301-304`) and need a reference reply in the row; with `lmbda: 1` and prompt-only rows it never applies. How base rows are trained (fixed self-teacher pass, `--teacher_model_server` routing with `teacher_tag_key`, or `sft_alpha`) is an **open question for M3**, decided from measured tool and policy drift.

### 2.4 Eval item → `eval/eval-vE.jsonl` (frozen per version)

| Field | Type | Notes |
|---|---|---|
| `id`*, `context`*, `reference`* | | Conversation up to an agent turn (must not end with `assistant`), starting with the §2.6 student system message for every kind; the real agent reply (non-empty). `id` is `<conversation_id>#<turn index>` (xLAM: the `conversation_id`), so it starts with `<source>:` |
| `source`*, `license`* | string | Lineage of the conversation the item came from, as in §2.2: `source` is a §2.1 source name (the `sources` keys of the data config), `license` that conversation's licence string. Lets a frozen set be traced and filtered by source or licence |
| `kind`* | enum | `voice`, `tool`, `policy`, `slop_negative` |
| `expected_tool_call` | object | Required for `tool` items and absent for all other kinds. Exactly `{"calls": [{"name": str, "arguments": object}, ...]}` (non-empty; no other keys at either level), every call naming a tool in `tools`. `reference` is the same calls as JSON |
| `tools` | list | OpenAI function specs available in that context (`{"type": "function", "function": {"name", ...}}`, the ms-swift `tools` column, as on §2.3 base rows). Required (non-empty) for `tool` items and absent for all other kinds |
| `rag_context`, `retrieval` | | Grounded `voice` items only, as in §2.2 (JSON strings in JSONL) |
| `expected_behavior` | enum | Grounded `voice` items only: `answer` (non-empty `rag_context` that covers it), `abstain` (non-empty `rag_context` of irrelevant chunks), `small_talk` (`rag_context: []`, no `retrieval`). Present iff `rag_context` is present |

Item rules (`EvalItem`, which shares the lineage columns with §2.2/§2.3 rows): the context must not end with `assistant`; `id` must start with `<source>:`; `expected_tool_call` and `tools` are present iff `kind: tool`; each tool has `type: function` and a non-empty `function.name`; `expected_tool_call` has the shape above. Grounded items: only `kind: voice` may carry `rag_context`, `retrieval` or `expected_behavior`; the §2.2 pairing, retrieval, unique-id and docs-in-prompt rules apply with `expected_behavior` in place of `variant` (`small_talk` has no docs) and `context` as the prompt, and `reference` follows the §2.2 target rules of the matching variant (`answer` → `grounded`, `abstain` → `not_covered`, `small_talk` → `small_talk`). Unknown columns are rejected. The formatter skips an xLAM row whose gold answers fail these rules (counted `bad_answers`) instead of failing the build.

**Reading the file with ms-swift.** ms-swift does not read the `context` column. `AutoPreprocessor` renames columns per `--columns` first (`swift/dataset/preprocessor/core.py:762`). It then picks the messages preprocessor only when a `messages`, `conversation` or `conversations` column exists, and otherwise falls back to the query/response preprocessor (`core.py:745-751`). So eval (4.x) runs `swift infer` on this file with `--columns '{"context": "messages"}'`. `tools` is a standard ms-swift column and is read as is.

**How items are chosen.** Voice and `slop_negative` items use the SFT target rules of §2.1 without the `score.min_score` threshold: macro turns, empty turns, `hard_flag_turns` and, in a conversation that has score meta, turns absent from `turn_scores` (judge refusal, `max_tokens`, API failure) are not items. Tool items come from eval-split xLAM rows that have tools and gold answers. With a scoring budget (§3.4), eval items come only from the sampled conversations (the eval split of the sample, never a pool of unsampled ones). So eval membership depends on the scorer's outcome and on the sample: a re-score or a change of `score.max_turns`, `sources.<name>.sample`/`weight` or `split.seed` can add or drop items.

**Frozen once published.** `eval-vE` is frozen once it is pushed under the Hub tag `eval-vE` (§4). Rebuilding the eval set for any reason (re-score, loader, cleaning, redaction or prompt change) that changes the file needs a new `E`; the published file is never overwritten. Checks: `write_dataset` refuses to overwrite a local `eval/eval-vE.jsonl` with different bytes (`FrozenEvalError`); `cxv data build` (1.7) must also refuse to publish `eval-vE` when the tag already exists on the Hub with a different `sha256` (the manifest records it per file).

### 2.5 Feedback record

| Field | Type | Notes |
|---|---|---|
| `trace_id`*, `model_version`* (`vK`) | string | |
| `mode`* | enum | `blind_review`, `draft_edit` |
| `decision`* | enum | Must fit `mode`: `blind_review` → `prefer_model`, `prefer_human`, `tie`; `draft_edit` → `send`, `edit`, `reject` |
| `draft`, `final_text`, `reason`, `flags` | | Flags such as `wrong_fact`, `policy`, `slop`, `claims_human` |
| `reviewer`* | string | Pseudonymous ID; any value containing `@` is rejected (no email addresses) |

### 2.6 Student system prompt → `resources/student_system.md`

The system message of the student view: the first message of every SFT row, OPSD `voice` row and eval context of every kind (`voice`, `tool`, `slop_negative`), and the system message of every eval generation and serving request. A short neutral prompt, never `resources/persona.md` (the teacher-only hidden prompt, ADR-012). Text: `You are a customer support agent chatting with a customer.`

Tool eval items carry it too, because generation and serving always send it, and an item scored without it would not match what is served. `opsd/base` rows stay **without** a system message. In ms-swift the system message is optional, and in dynamic self-teacher mode those rows give no distillation signal anyway (§2.3). Revisit this if M3 trains base rows with a real teacher or `sft_alpha`.

| | |
|---|---|
| Loader | `cx_voice.common.prompts.student_system()`: the file with a leading UTF-8 BOM and all `<!-- ... -->` comments removed (single- or multi-line; a comment filling whole lines goes with its line break), then stripped. An unbalanced `<!--`/`-->` is an error. Standard library only (no `swift`, `vllm`, `trl`, `anthropic`), so data, eval, serve and UAT code can all use it |
| Hash | `student_system_sha256()`: hex SHA-256 of the UTF-8 prompt text (comments and BOM excluded, so editing the comment does not change it). Current value `e8e8ea4132f25e02d64446874f79ecdf7f395b5682d2c4dc33276f421f17b1d9` |
| Recorded | `manifest.json` key `student_system_sha256` (format, 1.6). Eval (4.x) and serve (5.x) log the hash they use with their MLflow run |
| Mismatch | `check_student_system(expected_sha256)` raises `PromptMismatchError`. Eval and serve call it with the hash from the model's training dataset manifest before generating; a mismatch is a refusal (exit 3), not a warning |

Changing the text is a `contract:` change: it changes every row, so it needs a new dataset `vN`, a retrain and a new eval version `E`.

### 2.7 RAG prompt template (PROVISIONAL) → `cx_voice.common.rag_prompt`

> **Provisional.** The production OSCAR prompt layout is not known yet (owner decision: decide later). This layout, `provisional-last-user-v2` (v0 numbered chunks `[n]` and hid the url; v1 showed a `URL:` line to copy, ADR-018 amendment 3; v2 follows amendment 5), is a placeholder for the Phase −1 grounded pilot and is **not** the production layout. Changing it is one module plus a new dataset `vN` and a retrain (and a new `eval-vE` for grounded items); because rows keep the raw `rag_context` (§2.2), the rows are rendered again, never relabelled. ADR-018.

| | |
|---|---|
| Module | `cx_voice.common.rag_prompt` (standard library plus `cx_voice.common.schemas`; no `swift`, `vllm`, `trl`, `anthropic`). The only place chunks are rendered: data, eval, serving and UAT all call it |
| Identity | `TEMPLATE_ID = "provisional-last-user-v2"`, `PROVISIONAL = True`; `template_sha256()` = SHA-256 of a canonical JSON description (id, every format string, placement, order, line rules, empty rule); `template_info()` = `{"id", "sha256", "provisional"}`, recorded in **every manifest that holds grounded rows** (training and the eval manifest) and in the MLflow run (G.4+) |
| Placement | Documents go in the **last user message**, before the customer text. The student system message (§2.6) is unchanged |
| Chunk | `<document id="<n>" link="yes">\nTitle: <title>\n<content>\n</document>` for a linkable chunk (`RagChunk.linkable`, §2.2 Links), `<document id="<n>">` (no attribute) otherwise, in `rag_context` order; `n` is the 1-based position, the `n` of `{{link:n}}` (no `[n]` list label). Only a `link="yes"` document may be linked; the marker depends only on the chunk, so train and serve render it the same way, and no url text is shown. The `Title:` line is left out when the title is empty. Chunks separated by one blank line |
| Wrapper | `<documents>\n<chunks>\n</documents>\n<LINK_INSTRUCTION>\n\n<customer message>`; `LINK_INSTRUCTION` = `Share the relevant link like an agent would, using {{link:n}} where n is the id of a document marked link="yes"; never write URLs.` (the owner's instruction, plus what `n` is and which documents). The same text in training and serving: a serving-only instruction would be overridden by fine-tuning on link-free targets. It sits in the rendered last user message, not in the §2.6 system prompt (ADR-018 amendment 5 says why) |
| Not shown | the **url** (never: nothing to copy), `last_updated` and every other metadata field |
| Empty | `rag_context: []` leaves the customer message unchanged (small talk): no documents, no link instruction |
| Persona | Unchanged and teacher-only (`resources/persona.md`). The link instruction sits in the rendered last user message, so the OPSD teacher sees it too (`teacher_prompt` contains that message, §2.3) |
| API | `render_documents(chunks)`, `render_last_user(customer_text, chunks)`, `render_messages(messages, chunks)` (a copy with the last message rendered; raises if `messages` do not end with a `user` message), `strip_documents(last_user, chunks)` (the customer text back; the L2 judge uses it) |

**Which chunks a row shows.** `grounded`: the retrieved chunks that support the reply plus `distractors.min..max` irrelevant chunks (positions shuffled by seed). `not_covered`: only irrelevant chunks, where irrelevant means retrieved chunks labelled irrelevant to this turn, or chunks retrieved for another turn or conversation of the same corpus; the supporting chunks removed are recorded in `retrieval.removed_ids`, the added ones in `retrieval.distractor_ids`. `small_talk`: no chunks. A row never shows two chunks with the same text (casefolded, whitespace collapsed; MultiDoc2Dial repeats a section under several `doc_id`s): at row assembly, after labelling, the copy labelled strongest (then gold, then better rank) is kept and takes the strongest label of its copies; fillers and ABCD-native retrieval follow the same rule. The labelling input is unchanged. The manifest counts the dropped chunks (`chunk_filters.dup_text.chunks`, `.turns`, `.label_disagreements`).

**Links** (ADR-018 amendment 5, owner decisions 2026-12-10; replaces amendment 3's verbatim-copy rule). The model writes `{{link:n}}` for a `link="yes"` document and never a URL; the serving layer renders the chunk's url (§2.2 Links). MultiDoc2Dial documents are linkable source pages without a stored url, so the pilot learns links from them, but offline (eval, UAT on MultiDoc2Dial items) such a link resolves and cannot be rendered with a real URL (`link_no_url`); at serving the url comes from OSCAR `/search/mop`.

**Train/serve gap (open item).** Production rag returns the top 20 chunks of up to 1,024 tokens each (about 20k tokens), and its agentic mode merges per-source sub-agents, so what the answering model actually sees is not known. The pilot trains with a capped k (`data.grounded.retriever.top_k`, default 3, max 5) plus distractors, and records the k used per row (`retrieval.top_k`). Measuring production k is an open item (ADR-018).

## 3. Configuration

### 3.1 Two kinds of config

| Kind | Files | Validated by |
|---|---|---|
| **Training (ms-swift)** | `configs/swift/*.yaml`: ms-swift argument files, passed to `swift sft\|rlhf\|export` unchanged apart from injected keys | ms-swift's own argument parsing; `cxv train run --dry-run` runs `swift <cmd> --help`-level checks in the image |
| **Ours (typed)** | `configs/data/*.yaml`, `configs/gates/thresholds.yaml`, `configs/serve/serve.yaml` | Pydantic models in `cx_voice.common.config` (ADR-010): `extra="forbid"`, `Literal` fixed values, `${VAR}` expansion, secrets refused |

### 3.2 Required keys in every `configs/swift/*.yaml`

`model`, `model_revision` (pinned commit SHA or tag of the base model, never a branch such as `main`; `swift/arguments/base_args/model_args.py:71`), `use_hf: true`, `torch_dtype: bfloat16`, `attn_impl: sdpa`, `tuner_type: lora`, `seed`, `report_to: [mlflow]`, and `enable_thinking: false` (the thinking-off template key: `swift/arguments/base_args/template_args.py:148`; it governs inference, including OPSD vLLM rollouts, and its default `None` follows the template, i.e. thinking on for hybrid models such as Qwen3.5). For training targets ms-swift's `add_non_thinking_prefix` (default `true`, `template_args.py:150`) adds the empty-think prefix; configs must not set it to false. `cxv train run` refuses a file missing any of these, with a wrong fixed value (`use_hf` not true, `report_to` without `mlflow`, `enable_thinking` not false), or one that sets a key it injects (§3.3). It also refuses `hub_token` (a secret; it comes from env), `cached_dataset`, `cached_val_dataset` (pre-tokenised inputs outside the approved `vN`), `push_to_hub` (Hub pushes go through `cxv`) and `resume_from_checkpoint` (an unrecorded starting point), and any scientific-notation string such as `1e-4` (PyYAML reads it as text; write `1.0e-4`). `report_to` must be a YAML list. A file that sets `teacher_tag_key` must also set `remove_unused_columns: false`. Repository convention (enforced by `tests/test_swift_configs.py`, not by `check_swift_config`): every `configs/swift/**/*.yaml` lists `plugins/gb10_conv3d_no_cudnn.py` in `external_plugins` (`base_args.py:128`), and every `external_plugins` entry is a file under `plugins/`: NGC 26.09's cuDNN has no Conv3d engine on sm_121, and ms-swift runs a dummy image through the Qwen3.5/Qwen4 vision tower on text batches (`swift/template/base.py:2591-2596`). Host-side check: `cx_voice.common.swift_config.check_swift_config` (`REQUIRED_SWIFT_KEYS`, `INJECTED_SWIFT_KEYS`, `REFUSED_SWIFT_KEYS`); host code never imports `swift`.

### 3.3 Keys injected by `cxv train run`

ms-swift cannot pin Hub revisions for inputs: its dataset syntax is `[hf::]<id>[:subset/...][#sample]` with no revision (`swift/dataset/dataset_syntax.py:55-77`), and adapters are fetched with `safe_snapshot_download(adapter, use_hf, hub_token)`, also without a revision (`swift/arguments/base_args/base_args.py:220-224`). So `cxv train run` downloads the approved dataset tag `vN` and the `--adapter` revision with `huggingface_hub` (`snapshot_download(..., revision=...)`) to `$CXV_RUNS_DIR/<run_id>/inputs/` and injects **local paths**. The resolved commit SHAs of both are logged as lineage.

| Key | Value |
|---|---|
| `dataset` | local paths of the `vN` split files, e.g. `$CXV_RUNS_DIR/<run_id>/inputs/data/sft/train.jsonl` (OPSD: `opsd/voice.jsonl`, `opsd/base.jsonl`) |
| `val_dataset` | the matching `dev` file |
| `adapters` | local path of the `--adapter` snapshot (OPSD starts from the voice LoRA) |
| `output_dir` | `$CXV_RUNS_DIR/<run_id>` |
| `run_name`, `logging_dir` | MLflow child-run name; `$CXV_RUNS_DIR/<run_id>/logs` |
| `add_version` | `false`: ms-swift defaults to true and would write to `<output_dir>/vX-<timestamp>/` (`swift/arguments/sft_args.py:162`, `:392-395`; `RLHFArguments` inherits it) |

The resolved file goes to `$CXV_RUNS_DIR/<run_id>/resolved.yaml` and is logged as an artifact. The run's `config_hash` is `run_config_hash(swift, data, gates)` (`cx_voice.common.config`):

- `swift`: the ms-swift YAML as returned by `load_yaml` (`${VAR}` expanded) **after** key injection, as a dict;
- `data`, `gates`: the validated `DataConfig` and `GateThresholds` models, dumped with `model_dump(mode="json")` (defaults included);
- hash: first 12 hex chars of SHA-256 over `json.dumps([swift, data, gates], sort_keys=True, allow_nan=False)`, with integral floats normalised to ints. Pinned by a golden test on fixtures.

`resolve_config`/`write_resolved` record each part by name plus the hash.

### 3.4 Repository configs

**Cleaning rules per source role** (`data.clean`, `cx_voice.data.clean`, FR-D2). Rule scope follows `sources.<name>.role`:

| Rule | `voice` | `base` (xLAM) | `negative` (Bitext) |
|---|---|---|---|
| Strip URLs and @handles (customer/agent turns; tool turns never rewritten) | yes | no (they must match tool-call arguments) | yes |
| Strip agent sign-offs, drop promo turns | yes | no | no |
| Normalise whitespace, drop empty turns, merge same-role turns | yes | yes | yes |
| Drop if no customer turn | yes | yes | yes |
| Agent turn of fewer than 2 words: kept as context, never a target (conversation dropped as `no_usable_agent_turn` if no agent turn can be a target) | yes | no | no |
| Drop if not English (`non_english`) | yes | no | no |
| `min_agent_turns` | yes | no agent turn needed: needs a customer turn, non-empty `meta.tools` and non-empty `meta.answers` of `{name, ...}` | no, needs at least 1 agent turn |

URL/handle stripping is also skipped for any conversation that has an `action` turn. Turns with an `action` are never merged.

**Short agent turns (voice only).** An agent turn with fewer than `MIN_AGENT_WORDS = 2` words (without an `action`) stays in the conversation as history but is never a training target. A word is a whitespace-separated token that contains a letter or digit, so "ok", "Thanks!" and "yes." are one word and a lone emoji or "..." is none. One predicate, `cx_voice.data.clean.is_short_target(turn)`, is imported by every stage that chooses targets, so they agree: `score.eligible_turns` (the turn is never sent to the scorer, costs no budget, is not counted in `eligible_turns`; counted `score.skipped.short_target`), `format.sft_rows` (no SFT row ends on it), `format.voice_eval_items` (not an eval target) and `format.opsd_voice_rows` (the customer prompt that precedes it is not emitted). In `format` it is counted `format.skipped.short_target` (total) and `format.skipped.short_target.<source>`, once per conversation in the split that builds rows from it (train/dev: SFT; eval: eval items). The rule applies to `voice` sources only: Bitext `slop_negative` eval items keep their short templated replies (they are the slop examples as they are), and xLAM has no agent turn. The order of target checks is macro, empty (`empty_target`), `short_target`, hard flag, score. The conversation-level rule: a conversation in which no agent turn can be a target (every agent turn is short or carries an `action`) is dropped by clean (`no_usable_agent_turn`). A turn that is empty after stripping (only a URL, handle or sign-off) or is a promo broadcast carries no content and is still removed, with its neighbours merged (the existing empty-turn rule, `changed.empty_turn_dropped` / `promo_turn_dropped`). Adjacent agent turns are merged first, so "Sure." followed by a sentence is one long turn. The constant is a module constant in `cx_voice.data.clean`, not a config field. Changing it changes eval membership (§2.4: needs a new `E`).

**Language (`non_english`, voice only).** The text of the cleaned customer and agent turns (tool turns excluded) is scored by `lingua-language-detector` (pinned, extra `data`, pure CPU, offline, deterministic), restricted to 16 candidate languages (`LANG_CANDIDATES`: English, Spanish, French, German, Portuguese, Italian, Dutch, Turkish, Russian, Arabic, Japanese, Indonesian, Polish, Chinese, Korean, Swedish). The conversation is kept when the English confidence is at least `MIN_ENGLISH_CONFIDENCE = 0.5`; a mixed conversation with mostly foreign text therefore drops, one with a foreign name or one English line keeps. Text over `LANG_MAX_CHARS = 600` is cut to its first and last 300 characters. Fewer than `MIN_LANG_WORDS = 6` words are not classified and the conversation is kept (`changed.lang_unclassified`; with `min_agent_turns: 2` and the 2-word rule a voice conversation always has at least 6 words, so this only applies if `min_agent_turns` is lowered). A cheap pre-check accepts text where at least 4 words and 30 percent of the words are English function words without calling the detector (`changed.lang_fast_path`); on 10 000 real conversations it disagreed with the detector once, and it saves about 85 percent of the detector calls. `Conversation.language` stays `en` (the loaders set it; every kept voice conversation is English). The library version is pinned in `LANG_ID_VERSION` inside `clean.py`, so a bump changes the module and therefore the stage-cache key (a unit test checks the pin matches the installed version).

Counters: `CleanReport.dropped[<reason>]`, per role `by_role["<role>.dropped.<reason>"]` and per source `by_source["<source>.dropped.<reason>"]` (also `<source>.seen` / `<source>.kept`), logged as `clean.dropped.*`, `clean.role.*` and `clean.source.*`. New reasons: `no_usable_agent_turn`, `non_english`. Order of the drop checks: no customer turn, `min_agent_turns`, no agent turn, `no_usable_agent_turn`, `non_english`; each conversation is counted under the first reason that fires.

The `clean` stage cache is keyed on the hash of `clean.py`, so any change to a clean rule or constant invalidates it (test `test_clean_code_change_misses_clean`).

**Redaction rules** (`data.redact`, `cx_voice.data.redact`, FR-D3; ADR-014). PII in every turn's text and in string values of `action` arguments is replaced by realistic, obviously fake surrogates (no `[REDACTED]` tokens), in two passes per conversation: detect all originals, then replace each (case-insensitive, word-bounded, longest first) in every string, then a regex sweep for leftovers (counted as `redact.sweep.<TYPE>`). The same value gets the same surrogate within a conversation; surrogates are a function of `(seed, conversation_id, type, value)` and never equal an original. `seed` is `data.split.seed`. **In agent turns, a person name in a self-introduction ("this is X", "my name is X", "I'm X", "X here") maps to the persona name (`AGENT_PERSONA_NAME`, `Ozzy`), not to a new human name; counted as `redact.agent_self_name`.** Only agent turns trigger it, only in the agent's first two turns, never for a possessive and never for a name a customer used earlier (ADR-014). `action` values are typed by slot (ABCD name slots of `pull-up-account` and `verify-identity`, others by shape) and replaced in the text too. Report metrics: `redact.seen`, `redact.touched`, `redact.entities.<TYPE>`, `redact.by_source.<source>.<TYPE>`, `redact.sweep.<TYPE>`, `redact.sweep.total`.

De-macro (`cx_voice.data.demacro`, FR-D4, runs after redaction): `voice` gets template/seed-phrase macro marking (`meta.macro_turns`), `dialogue_key` collapse and duplicate removal over the whole conversation: identical normalised text of all customer and agent turns is dropped as `exact_duplicate`, then MinHash near-duplicates at `demacro.minhash_threshold` as `near_duplicate` (surrogates depend on the conversation id, so duplicates that contain PII differ after redaction and are caught by the near-duplicate pass, not the exact one); `base` gets exact-duplicate removal only (the key is the hash of the cleaned turns, `meta.tools` and `meta.answers`, computed in clean before redaction and carried in a transient `meta._dedupe_key` that demacro removes, so duplicates that contain PII are caught although their surrogates differ); `negative` is untouched (the rows are the slop examples used in eval).

**Scoring budget** (`score.max_turns`, `sources.<name>.sample`, `cx_voice.data.sample`, FR-D5; ADR-017). Runs between de-macro and score, only when `score.max_turns` is set (absent: no budget, nothing changes). The budget counts the agent turns the scorer would be sent (`score.eligible_turns`: voice agent turns with text, not a macro, after a customer turn), before `--score-limit`, across all `voice` sources. Rules:

1. `voice` sources with `sample: false` (the default) are kept whole and count first. If they alone exceed `max_turns`, the build fails (`BudgetError`, exit 1).
2. The rest of the budget is split across `sample: true` sources in proportion to `weight`, water-filling (a source with fewer turns than its share is taken whole and the leftover is shared again), floored to whole turns.
3. Within a source, units (a conversation, or all conversations sharing `meta.dialogue_key`) are ranked by `sha256("<split.seed>:score-sample:<split key>")`, ties by key, and taken while the running total fits the share. The first unit that does not fit ends the sample, so each source ends under its share by less than one conversation. The result is deterministic and independent of input and source order. It is independent of the split hash, so the split fractions hold inside the sample, and a larger budget gives a superset.

Unsampled conversations are dropped there and reach no output file (SFT, OPSD or eval). `base` and `negative` sources pass through. The manifest `build.sample` records `max_turns`, `seed`, `rule`, `whole_turns`, `turns_to_score` and, per voice source, `mode` (`whole`/`sampled`), `weight`, `conversations_available`, `conversations_sampled`, `turns_eligible`, `turns_quota` (sampled only) and `turns_to_score`. The same values are `sample.*` build metrics, a `sample` entry in `build.stages` and `stage_info.sample.key` (input, budget, seed, per-source role/sample/weight). The judge store is `$CXV_RUNS_DIR/score/judge-<JudgeSpec digest>`: it is named only from what changes a verdict (judge model, rubric text, output schema, effort, max tokens; not the backend, so a run can switch backend). Verdicts are content-checked per turn, so data-config changes (sources, weights, the budget, the seed, clean, redact or de-macro settings, `min_score`) keep the store and reuse every verdict whose turn is unchanged. `cxv data build` copies the pre-ADR-017 store (named from the whole data-config hash, e.g. the pilot's `f21d819be0bf`) to the new name once, atomically (copy to `<new>.tmp-<pid>`, then rename; if `<new>` appeared meanwhile the copy is dropped and the existing store is used), when the new store does not exist and the old one pins the same spec digest, and logs `judge store: copied legacy <old> to <new> (verdicts reused)`. The old directory is left in place. A sampled source left with 0 conversations is logged as `WARNING: sample: sampled source '<name>' ends with 0 conversations`.

The budget is on turns *sent* to the scorer, not on the final set: the SFT set is whatever passes `min_score`, and sampled sources are never topped up to reach a target size. After scoring, `build.score_pass` in the manifest records `min_score`, `budget_turns` (= `score.max_turns` or `null`), totals and, per voice source, `turns_scored` (valid verdicts, hard-flagged included; failures and `--score-limit` excluded), `turns_passed` (score >= `min_score` and not hard-flagged, i.e. usable targets) and `pass_rate` = `turns_passed / turns_scored` (`null` when nothing was scored). The dataset card has a "Scoring" table with the budget mode, turns to score, scored, passed and pass rate per source. The build metrics are `score.budget_turns`, `score.pass_rate`, `score.pass_rate.<source>`, `score.turns_scored.<source>` and `score.turns_passed.<source>`. They are logged to the build run with the other build metrics (`cx_voice.data.sample.score_pass_rates`, `PassReport.as_metrics`).

Format (`cx_voice.data.format`, FR-D6, FR-D7, FR-D9): split by conversation (groups sharing `meta.dialogue_key` stay together), then SFT, OPSD and eval files. `sources.<name>.weight` is used only to split the scoring budget among `sample: true` sources (above); the voice/base mix follows `mix.opd_prompts` only: each id gets `round(w * N)` rows for the largest N that fits. If an id with weight > 0 has no rows while another id has some, a full build fails (`MixError`, exit 1) instead of silently emitting an empty file. A pilot build (`--limit` or `--score-limit`, never published: `publish` refuses it) logs a warning and records the ids in `manifest.mix.empty_sources` instead. Right after de-macro, before any judge call, the build checks that every `base`-role source still has rows when `mix.opd_prompts.base > 0` (base sources with `weight: 0` are skipped): a full build fails with exit 1 naming the source, a pilot build warns. If every id is empty the files are empty and the build goes on. Clean counts base drops as `no_tools` / `no_expected_tool_call` (shape only); format counts `bad_tools` / `bad_answers` (stricter: a call to a tool that is not offered, or non-object arguments). The student system message comes from `resources/student_system.md` (§2.6) and `manifest.json` records its `student_system_sha256`. Eval item selection and the frozen-eval rule: §2.4.


```yaml
# configs/swift/sft-qwen35-4b.yaml   (swift sft)
model: Qwen/Qwen3.5-4B
model_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a   # pinned; HfApi().model_info(...).sha on 2026-12-08
use_hf: true
enable_thinking: false
torch_dtype: bfloat16
attn_impl: sdpa
tuner_type: lora
lora_rank: 64
lora_alpha: 128
target_modules: all-linear
loss_scale: last_round
max_length: 4096
num_train_epochs: 2
learning_rate: 1.0e-4
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
gradient_checkpointing: true
save_steps: 200
seed: 42
report_to: [mlflow]
external_plugins: [plugins/gb10_conv3d_no_cudnn.py]   # GB10: Conv3d without cuDNN (gb10-notes.md)

# configs/swift/opsd-qwen35-4b.yaml   (swift rlhf --rlhf_type gkd; ms-swift examples/train/rlhf/opsd/opsd.sh)
rlhf_type: gkd
model: Qwen/Qwen3.5-4B
model_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a   # pinned; HfApi().model_info(...).sha on 2026-12-08
use_hf: true
enable_thinking: false
remove_unused_columns: false   # keep teacher_id / lineage columns (swift/arguments/base_args/data_args.py:106)
# teacher_tag_key: teacher_id  # only with --teacher_model_server routing (M3 open question, spec 2.3)
torch_dtype: bfloat16
attn_impl: sdpa
tuner_type: lora
lora_rank: 64
lora_alpha: 128
target_modules: all-linear
# no teacher_model -> dynamic self-teacher (student's current weights) reading teacher_prompt
lmbda: 1.0            # fully on-policy
beta: 1.0             # reverse KL
temperature: 1.0
sft_alpha: 0
max_length: 4096
max_completion_length: 256
use_vllm: true
vllm_mode: colocate
vllm_gpu_memory_utilization: 0.5
sleep_level: 1
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 2.0e-5
max_steps: 500
save_steps: 50
gradient_checkpointing: true
deepspeed: zero0
seed: 42
report_to: [mlflow]
external_plugins: [plugins/gb10_conv3d_no_cudnn.py]   # GB10: Conv3d without cuDNN (gb10-notes.md)

# configs/swift/{sft,opsd}-qwen35-4b-grounded.yaml (task G.6, ADR-018): copies of the two files above for the grounded
# files of vN (grounded/sft/{train,dev}.jsonl, grounded/opsd/voice.jsonl). Only these differ, from token measurements and
# the GB10 memory plan (docs/runbooks/grounded-training.md): SFT max_length 3072; OPSD keeps max_length 4096 (the binding
# length is the teacher view: measured max + max_completion_length <= max_length) and sets max_completion_length 128,
# vllm_gpu_memory_utilization 0.25, vllm_max_model_len 4096, vllm_limit_mm_per_prompt {"image": 0, "video": 0}.
# tests/test_swift_configs.py pins the difference.

# configs/swift/placeholders/*-qwen4-35b.yaml (not matched by configs/swift/*.yaml, so not runnable): same keys; model Qwen/Qwen4-35B-A3B, FP8 or 4-bit base,
# lora_rank 8-16, experts_impl grouped_mm, router_aux_loss_coef 1e-3 (ms-swift examples/models/qwen4_moe/).
# Values are set from the M7 memory check, not guessed.

# configs/serve/serve.yaml   (typed: ServeConfig)
serve:
  host: 127.0.0.1                # default; never 0.0.0.0
  port: 8000
  max_model_len: 8192
  gpu_memory_utilization: 0.6
  served_model_name: "cx-voice-{stage}"   # must contain {stage} exactly once
  image: cx-voice-swift:latest           # default; docker/swift.Dockerfile

# configs/gates/thresholds.yaml   (typed: GateThresholds; reviewed PR only)
l1:
  pii_leaks_max: 0                   # hard limit; must be 0
  claims_human_max: 0                # hard limit; must be 0
  slop_rate_max_vs_champion: 1.0
  tool_call_validity_min_vs_base: 1.0
  ifeval_drop_max: 0.02              # IFEval via swift eval
l2:
  judge: {backend: anthropic, model: "${CXV_JUDGE_MODEL}"}   # or backend: openai_compatible + base_url (L2 stays on the API; claude_cli is rejected for gates)
  human_likeness_ci: 0.95
  correctness_drop_max: 0.0
  policy_drop_max: 0.0
  min_pairs: 300

# configs/data/phase-minus-1.yaml   (typed: DataConfig) — the scorer takes a JudgeConfig like
# l2.judge (score.judge_model is replaced); twitter and ubuntu are sampled to the budget (ADR-017):
#   sources:
#     <name>: {role, url | hf_id, weight: 1.0, license, sample: false}   # sample: voice only
#   score:
#     judge: {backend: claude_cli, model: "${CXV_JUDGE_MODEL}", batch_size: 1}   # default backend; or anthropic (batch_size 1)
#     min_score: 0.6
#     max_turns: 75000      # optional; agent turns SENT to the scorer, all voice sources: abcd whole
#                           # (sample: false), twitter + ubuntu sample: true; the final SFT size is
#                           # whatever passes min_score (no top-up, min_score not lowered)
```

Numbers in YAML: write floats with a dot (`1.0e-4`, not `1e-4`); PyYAML follows YAML 1.1 and reads `1e-4` as a string. `check_swift_config` rejects such strings.

**Batched judging (`judge.batch_size`, task 1.5).** `judge.batch_size` (int, 1-50, default 1; `claude_cli` only, `> 1` is rejected for other backends) sets how many items go into one `claude -p` call. The data configs keep 1 until the measured experiment passes the bar in `docs/adr/019-batched-judging.md`; the label and cite stages always use 1. With `batch_size > 1` the judge orders pending items by a seeded hash of `custom_id` (seed: the spec digest), cuts them into batches, and sends one call per batch: the rubric plus a short batch preamble as system prompt (rate each item independently, one verdict per id, never let one item affect another), a user message of `<item id="x1a2b3c4d">...</item>` blocks (random per-call local ids, mapped back to `custom_id`; an item whose text contains `<item` or `</item` is never batched and goes as a single call), and the output schema `{"verdicts": [{"id", <per-item fields>}]}`. Each verdict is validated with the per-item model; an id that is missing, duplicated, unknown or invalid, and every item of a call that does not parse, is retried as a single-item call (which retries once more, then stores an unscored verdict with its reason). Usage-limit, auth and interrupt handling are unchanged; verdicts are stored per item as they arrive, so a resume skips them. A batch call's token usage is split evenly over its items (integer split, remainder to the first) and each stored verdict records `batch_size` (the field is absent from `verdicts.jsonl` rows of single-item calls). `JudgeSpec.digest` includes `batch_size` only when above 1, so a batch-size-1 run keeps its existing store and batched verdicts live in their own store; the judge model is always part of the digest. `score.cli.calls` and the `score.tokens.cli.*` metrics count every real call of the run once (batch, fallback and retry calls, failed ones included) with its own usage (`ClaudeCliJudge.call_stats()`); when a run made no call (everything stored) they are summed from the stored verdicts. A call's timeout is `CXV_CLAUDE_TIMEOUT_S + 15 s` per extra item. `--judge-backend` forces `batch_size` 1 when it changes the backend (and keeps it for `claude_cli`), so finishing a batched run on another backend does not reuse the batched verdicts (different digest). The scorer `reasons` limit is 80 characters, one sentence (rubric and `ScoreVerdict`); this changes the rubric text and so starts a new scorer store. `python -m cx_voice.data.score_experiment` scores an explicit list of `custom_id`s with a given batch size and model for experiment grids (not part of `cxv data build`; logs an MLflow run `judge-exp-<model>-b<size>-n<N>`, tag `cxv.experiment=judge-batch-model`); see `docs/runbooks/data-build.md`.

**Scorer backends (`score.judge.backend`, task 1.5).** `claude_cli` (default for the data scorer) runs `claude -p --output-format json --json-schema <score schema> --model <model> --system-prompt-file <rubric file in the temp dir> --effort low --tools "" --strict-mcp-config --setting-sources "" --disable-slash-commands --no-session-persistence`, prompt on stdin, list argv, in a neutral temp directory, with a bounded thread pool. Never `--bare` (OAuth is not read under it). The child env drops `ANTHROPIC_*` and every `CLAUDE*` variable except `CLAUDE_CONFIG_DIR`, so the subscription login is used and no API key is billed; thinking is turned off with `CLAUDE_CODE_DISABLE_THINKING=1`, `MAX_THINKING_TOKENS=0` and `--effort low`, and the thinking tokens the envelope reports are recorded. Usage or rate limits stop the run cleanly (exit 1, `status: paused_usage_limit`, reset time when known); the same command resumes. Preflight runs `claude auth status` with the same env and cwd and requires `authMethod == claude.ai` (and `apiProvider == firstParty` when reported); `api_key`, `api_key_helper`, `oauth_token`, `third_party` and `none` are refused, because they would bill an API account. Not logged in, a wrong login or `claude` missing: exit 3, run `claude` then `/login` with your Claude subscription. Ctrl-C starts no new call and kills the running ones. Rationale: `docs/adr/016-claude-cli-judge.md`. Malformed output is retried once, then left unscored. Both backends share the schema, the hard-flag rules, the content-hash resume store (`$CXV_RUNS_DIR/score/judge-<JudgeSpec digest>`, §3.4 scoring budget; each verdict records its backend; a truncated last line of `verdicts.jsonl`, e.g. after a kill during an append, is skipped, cut and logged as a warning, and that turn is scored again, while a bad line elsewhere is an error) and the `turn_scores` / `hard_flag_turns` contract of §2.1. `claude_cli` reports no API cost (`score.cli.*` metrics: calls, tokens, thinking tokens). The L2 gate keeps `backend: anthropic`; `L2Thresholds` rejects `claude_cli`.

**Grounded build** (`data.grounded`, ADR-018, tasks G.1–G.7). Optional; absent means no grounded rows and an unchanged build (the key is left out of the config dump, so `data_config_hash`, `run_config_hash` and the local build directory of a config without it are unchanged). Repository config: `configs/data/grounded-pilot.yaml` (`phase-minus-1.yaml` plus the `multidoc2dial` source and this block):

```yaml
#   sources:
#     multidoc2dial: {role: grounded, url: "https://doc2dial.github.io/multidoc2dial/", weight: 1.0, license: "Apache-2.0"}  # card-only licence
#   grounded:
#     docs_source: multidoc2dial      # a source with role grounded (the only one)
#     retriever:
#       backend: multidoc2dial        # or oscar_rag
#       top_k: 3                      # 1..5 for training
#       url: null                     # required iff oscar_rag: https, path ending in /api/v1/rag/search/mop, no query/fragment, no user:pass@
#       api_key_env: OSCAR_RAG_API_KEY  # the NAME of the env var; the key itself never appears in a config
#       timeout_s: 30
#       deny_tags: [hr-private, finance-private, manager-private, leadership-only, intern, new-hire, "status:Draft", "status:Archived"]
#       deny_tag_prefixes: ["sensitivity:", "ownerscope:", "location:", "region:"]
#       allow_tags: ["sensitivity:public", "location:global", "region:global"]   # exempt from the prefixes only
#       # deny_* may only ADD to these defaults; allow_tags may only DROP from them (config error otherwise)
#       deny_source_systems: [crm_catalog]
#       require_tags: false           # true: a chunk without tags is dropped (fail closed)
#     variants: {grounded: 0.6, not_covered: 0.2, small_talk: 0.2}   # each >= 0, sum 1
#     distractors: {min: 1, max: 2}   # irrelevant chunks added to grounded rows; 1 <= min <= max <= 5
#     min_grounded_share: 0.2         # see below
#     filler_source: abcd             # required; a voice source: real agent turns for small_talk / not_covered targets
#     resplit: null                   # option C (ADR-018 amendment 4): {from: train, dev: 0.05, eval: 0.05, seed: 42} moves that share of whole train conversations (per domain) to dev / eval; the corpus's own dev / eval conversations are then unused. 0 < dev, eval; dev + eval < 0.5
```

Source role `grounded`: a docs + dialogues corpus read only by the grounded build. `cxv data build` does not load it for the plain files (`load_all` skips it; format and de-macro pass it through without rows if it ever reaches them). A `grounded` source requires `data.grounded`, and it must be `docs_source` (at most one); `sample: true` is refused (voice only). The plain dataset card does not list `grounded` sources (the grounded dataset card does).

**`min_grounded_share`** is measured on supply (ADR-018 amendments 1 and 2) = (grounded candidates − converted turns) / eligible agent turns of `docs_source`. A grounded candidate is a labelled turn with at least one `supports` chunk, all factual claims supported, and passing the other target rules (no bracketed number, URL provenance, length caps, enough distractors). An eligible turn is an agent turn with a customer message directly before it that is not small talk. Both counts cover the labelled splits among train and dev (`--label-splits`; train only until dev is labelled; eval never). The grounded manifest also records the projected share, grounded candidates / labelled eligible turns: the value a full label run would measure. A full build whose share is below the threshold refuses (exit 1, like `MixError`); a pilot build warns.

**`resplit`** (ADR-018 amendment 4). Absent: `data.split` decides every split. Set: a seeded `dev` / `eval` share of the `from` (train) conversations of `docs_source`, per domain and by whole conversation (`dialogue_key` groups move together), becomes validation / test; the corpus's own dev / eval conversations are dropped before retrieval. Ids, turn numbers and so label `custom_id`s do not change, so labels come from the label store; `cxv data build` refuses (exit 3) a labelling run with `resplit` unless `--label-splits` includes `dev` and `eval`. A `dialogue_key` group is one unit: all its conversations move together (also those without an agent turn) and count under one domain. Known risk: documents of dev / eval conversations also appear in train (`doc_id overlap`). The retrieve stage cache key includes `resplit` only when set; the config hash changes for configs with a `grounded` block, the golden fixture has none.

**Variant mix** (ADR-018 amendment 1). `grounded.variants` are targets relative to grounded rows: `target(v) = round(w_v / w_grounded × n_grounded)`, small talk gets `min(target, available)`, and `not_covered` is at least 70% MultiDoc2Dial (ABCD hold rows fill at most 30%). When the MultiDoc2Dial turns that cannot be grounded are too few, the fewest grounded-eligible turns that meet the target are converted to `not_covered` (amendment 2, option (a): supports and partial chunks removed, ABCD hold target, seeded, spread over domains in proportion to grounded supply); grounded is trimmed only by converted turns, never because small talk is scarce. Planned and realised counts and shares are reported side by side, so a shortfall is visible. `small_talk` targets may be de-macro-flagged agent turns (greetings, thanks; never for other variants), with at most 3 identical exchanges per split.

**Label stage** (`cx_voice.data.label`, G.3). Judge settings: `score.judge` (backend, model), thinking off, rubric `resources/grounding_rubric.md`, strict output schema. Verdicts are stored per turn under `$CXV_RUNS_DIR/label/judge-<digest>`, where the digest covers model, rubric text, schema, effort and max tokens (a rubric edit starts a new store; finished verdicts are reused on re-runs and resumes). The sample covers the splits of `--label-splits` (default `train`; with `data.grounded.resplit` the build refuses, exit 3, unless `--label-splits` has `dev` and `eval`; the corpus's own unlabelled dev / eval turns are not in the pool then), stratified by split, domain and dialogue act (`respond_solution*`, `query_condition`, other) with `split.seed`; every prefix of the order is proportional. Metrics (`build.grounded.label` in the manifest, `label.*` in MLflow): `label.pool`, `label.sent`, `label.labelled`, `label.failed`, `label.failure.<reason>` (`duplicate_n`, `missing_or_unknown_n`, `inconsistent`, `schema_invalid`, judge reasons), `label.chunk.<label>`, `label.gold.<label>`, `label.retrieved_only.<label>`, `label.has_factual_claims`, `label.all_claims_supported`, `label.cli.calls`, `label.cli.thinking_tokens`, `label.tokens.{input,cache_read,cache_creation,output}`, `label.wall_seconds`.

**Access safety (hard rule).** Training data never contains a restricted chunk. The `oscar_rag` backend (implemented in G.2) calls only `/search/mop` (fixed public-only, global identity; the config requires `https` and a path ending in exactly `/api/v1/rag/search/mop`, with no query string or fragment) and never sends `metadata_filters` that widen access. On `/search/mop` the guarantee is the endpoint's identity, recorded per row as `retrieval.access_mode: mop_public_only`; today the endpoint returns no tags, ids, domain or dates. On top, whenever a chunk has tags, it is dropped if any tag is in `deny_tags`, or starts with a `deny_tag_prefixes` entry and is not in `allow_tags` (so `sensitivity:*` other than `public`, any `ownerscope:*`, and non-global `location:`/`region:` are dropped); matching is case-insensitive (`str.casefold()` on both sides), otherwise exact. The lists can only get stricter: `deny_tags`, `deny_tag_prefixes` and `deny_source_systems` must contain their defaults (more entries allowed), and `allow_tags` must be a subset of the default allow list; anything else is a config error. A chunk whose `source_system` is in `deny_source_systems` is dropped. With `require_tags: true` (for a future endpoint that is supposed to return tags) a chunk without tags is dropped. Chunks are deduplicated by `doc_id` when present (newest `ingested_at` wins), then by `id`. **Open item for Phase 0:** a richer `/search/mop` response (tags, `docId`, `updatedAt`) or a different endpoint; an owner and rag-team decision.

Validation rules carried over from ADR-010: unknown keys fail; `thinking: true` or `enable_thinking: true` is rejected wherever it appears in a loaded file; `judge.base_url` is required iff `backend: openai_compatible` (forbidden for `anthropic` and `claude_cli`); API keys never appear in configs; mixes sum to 1; `l1.pii_leaks_max` and `l1.claims_human_max` must be 0; `${VAR}` names containing `TOKEN`, `KEY`, `SECRET`, `PASS` (incl. `PASSWORD`) or `CREDENTIAL` are refused; `judge.base_url` must not embed credentials (`user:pass@host`); `sources.<name>.sample: true` is allowed only on `voice` sources, only with `weight > 0` and only with `score.max_turns` set (>= 1). Grounded: `grounded.variants` each >= 0 and sum to 1; `distractors` `1 <= min <= max <= 5`; `retriever.url` required iff `backend: oscar_rag`, and then `https` with the `/api/v1/rag/search/mop` path; deny lists are supersets of their defaults and `allow_tags` a subset of its default; `docs_source` must have role `grounded`; `filler_source` is required and must have role `voice`.

## 4. Naming and versioning

| Thing | Pattern | Example |
|---|---|---|
| Dataset repo / version | `<hf-org>/cx-voice-data` / tag `vN`; approved = `vN-approved` + MLflow tag | `v3` |
| Eval set | tag `eval-vE` in the dataset repo; frozen once published, a changed eval file needs a new `E` (§2.4) | `eval-v1` |
| Model repo | `<hf-org>/cx-voice-<base>` | `cx-voice-qwen35-4b` |
| Model version | tag `vK` with `adapter/`, `merged/`, `README.md` | `v2` |
| Run outputs | `runs/<run_id>/` in the model repo (adapters, checkpoints before gating) | |
| MLflow | experiment `cx-voice`; registered model `cx-voice-<base>`; aliases `candidate`, `uat`, `champion` | `cx-voice-qwen35-4b@uat` |
| Serve | Compose project `cx-voice-serve`; served model name `cx-voice-<stage>` | `cx-voice-uat` |

## 5. Evaluation gates

### L1 automated (every candidate, minutes)

Replies come from `swift infer` on `eval-vE` (queued, thinking off).

| Check | How |
|---|---|
| Slop-phrase rate | `resources/slop_phrases.txt` matches per 100 replies |
| Reply length | Median and p90 tokens vs real agent replies |
| Markdown rate | Share of replies with bullets, headers or bold |
| PII leakage | Canary strings + Presidio scan; must be 0 |
| Tool-call validity | JSON-schema + argument match on xLAM held-out |
| Instruction following | IFEval via `swift eval`; drop vs stock base |
| Claims to be human | Regex + judge rule; must be 0 |

### L2 LLM judge

- Default judge: Claude through the Anthropic API (`l2.judge`). It is a different family from the Qwen student, which avoids self-preference. Any OpenAI-compatible endpoint is allowed via `backend: openai_compatible`.
- Human-likeness: given the context, the real reply and the model reply in random order, the judge picks which one a human agent wrote. Each pair runs in both orders; disagreements count as ties.
- Correctness and policy: rubric scores (1–5) against the reference and policy notes (`resources/judge_rubric.md`).
- Every call is an MLflow trace. Report: win rate vs champion (or stock baseline) with a 95% bootstrap interval; correctness and policy deltas.
- Judge outputs are used only as scores and filters, never as training targets.

### Calibration and L3

- Calibration: human-human agreement first, then judge-human Cohen's kappa (iterate while < 0.61) and the position-bias flip rate. Run before first use and whenever the judge, prompt or rubric changes.
- L3: blind review in the UAT app, at least 3 reviewers per item. Pass when reviewers prefer or tie with the champion and no critical flags remain open.

## 6. Non-functional requirements

| ID | How it is met |
|---|---|
| NFR-1 Reproducible | Resolved swift YAML, `config_hash`, dataset revision, ms-swift commit, image digest and seed are logged |
| NFR-2 Lineage | Lineage record in the model card and MLflow run |
| NFR-3 Safety | L1 PII and claims-human checks are hard limits |
| NFR-4 No OOM hangs | Queue + watchdog + `--memory` cgroup cap on every GPU container; serve stopped during jobs |
| NFR-5 4B cycle < 1 day | vLLM colocate rollouts, LoRA, `loss_scale: last_round`, packing where ms-swift allows |
| NFR-6 Secrets | `.env` (mode 600); env allowlist into containers; never logged |
| NFR-7 Licensing | Row-level licence; model card lists licences and marks internal-only |

If MLflow becomes unreachable mid-run, lineage writes fail the job. Step metrics may be buffered by MLflow async logging; the run result must say so.

## 7. Acceptance criteria for Phase −1 (release R0)

- [ ] `scripts/gb10/install-ms-swift.sh` passes on the GB10 (sm_121, Qwen4 template, vLLM generation), and the versions are recorded in `gb10-notes.md`.
- [ ] `cxv data build` publishes `cx-voice-data:v1` (sft, opsd/voice, opsd/base, eval-v1) from all five sources, with a dataset card and MLflow input; `cxv data approve v1` works.
- [ ] `cxv train run configs/swift/sft-qwen35-4b.yaml --data v1` and `... opsd-qwen35-4b.yaml --adapter <voice>` complete on the GB10 with no OOM, logged to MLflow with lineage.
- [ ] `cxv gate run` produces L1 and L2 reports against the stock Qwen3.5-4B baseline, with traces; on pass it sets `candidate`.
- [ ] `cxv publish` pushes `adapter/`, `merged/` and the model card to `cx-voice-qwen35-4b` at `v1`.
- [ ] `cxv serve set-stage uat v1` sets alias `uat`, and `cx-voice-uat` answers the UAT smoke test.
- [ ] A reviewer completes 20 blind reviews and 20 draft edits; `cxv feedback export` produces a feedback dataset.
- [ ] A rollback to the previous `vK` completes in under 5 minutes.
- [ ] Qwen4-35B-A3B loads in the swift image with LoRA, and 5 OPSD steps run under the watchdog floor, with the peak memory recorded (no full training in R0).

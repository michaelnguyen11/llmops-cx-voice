# CX Voice — Technical Specification

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review |
| Last updated | 2026-12-08 |
| Related | [PRD](../product/prd.md) · [Architecture](../architecture/architecture.md) · [Implementation plan](../plans/implementation-plan.md) |

Requirement IDs (FR-*, NFR-*) refer to the [PRD](../product/prd.md).

## 1. CLI

One entry point, `cxv`, built with Typer. Every command takes `--config` and writes a JSON result to stdout plus an MLflow run. Exit codes: `0` success, `1` error, `2` gate failed, `3` refused (precondition not met).

| Command | Does | Main inputs | Output | FR |
|---|---|---|---|---|
| `cxv data build` | Load, clean, redact, de-macro, score, format, split, publish | `configs/data/*.yaml` | Dataset tag `vN` on the Hub + MLflow run (dataset input) | FR-D1–D9 |
| `cxv data approve <vN>` | Tag a dataset version approved after the sample review | version | MLflow tag `approved` on the build run, plus Hub tag | FR-T3 |
| `cxv train sft` | Train the voice LoRA (Unsloth) | model config, `train/sft.yaml`, dataset version | Voice LoRA on the Hub, MLflow run | FR-T1 |
| `cxv train opd` | Train the student LoRA (TRL) | model config, `train/opd.yaml`, voice LoRA ref | Candidate checkpoint, MLflow run | FR-T2, FR-T4 |
| `cxv eval l1` | Run L1 checks | checkpoint ref, eval set | L1 report | FR-E1 |
| `cxv eval l2` | Run the pairwise judge via Ollama | candidate + champion refs | L2 report, MLflow traces | FR-E2 |
| `cxv eval calibrate` | Judge vs human agreement and bias tests | human label set | Calibration report | FR-E3 |
| `cxv gate run` | L1 → L2 → decision against `gates/thresholds.yaml` | candidate ref | Pass: MLflow model version registered against the checkpoint's Hub repo + commit SHA (idempotent per SHA), alias `candidate`; fail: exit 2. Sets only `candidate` | FR-E4, FR-E5 |
| `cxv publish` | Merge, GGUF export, Modelfile, push, tag `vK`, then tag the `candidate` registered version `hub_tag=vK` | candidate ref | Model tag `vK` on the Hub; MLflow version tag `hub_tag=vK` | FR-P1, FR-P2 |
| `cxv serve set-stage <stage> <vK>` | Resolve `vK` to its registered version (must have a model card), move the alias and (re)create the Ollama model. Sets only `uat` / `champion` | stage (`uat`, `champion`), version | MLflow alias `<stage>`; `cx-voice:<stage>` in Ollama | FR-P3, FR-P4 |
| `cxv feedback export` | Export reviewed UAT feedback as a source dataset | date range | Feedback dataset on the Hub | FR-U4 |
| `cxv queue submit <cmd>` | Queue any GPU command | command line | Job ID | FR-O1 |
| `cxv queue status <id>` / `list` | Show one job / all jobs (queued, running, done, failed, cancelled; exit code, note) | job ID | Job state; exit 1 if unknown | FR-O1 |
| `cxv queue cancel <id>` | Cancel a queued job, or SIGTERM a running job's process group (only if the recorded pid still owns it) | job ID | Job state | FR-O1 |
| `cxv queue worker [--once]` | Run jobs FIFO under an exclusive lock: stop Ollama (user-level Docker Compose service, verified stopped), run the job in its own process group under the memory watchdog (`CXV_MEM_FLOOR_GB`), restart Ollama only if `cx-voice:uat` exists. On start, stale `running` jobs become `failed` ("worker died"). With `--once`, exit 3 if a job was refused (Ollama could not be stopped). The worker exports `CXV_JOB_ID` to the job; on cancel, watchdog kill or shutdown it also `docker kill`s containers labelled `cxv.job=<job_id>` (GPU containers must carry that label). Each GPU job calls `cap_gpu_memory()` (`CXV_GPU_MEM_FRACTION`, default 0.85) to set the per-process CUDA cap | none | Job exit codes and logs under `CXV_CACHE_DIR/queue` | FR-O1, FR-O2, NFR-4 |

Preconditions enforced (exit 3): training on an unapproved dataset; publishing a run with no `candidate` alias; setting `uat` on a version without a model card; the MLflow tracking server is unreachable or rejects the login (checked before the job starts).

## 2. Data contracts

All records are JSONL rows in Hugging Face `datasets` format. Fields marked * are required.

### 2.1 Conversation (output of loaders)

| Field | Type | Notes |
|---|---|---|
| `conversation_id`* | string | `<source>:<original id>` |
| `source`* | enum | `abcd`, `twitter`, `ubuntu`, `xlam`, `bitext`, `feedback`, later `cx` |
| `license`* | string | SPDX-style id or `unknown` |
| `turns`* | list | `{role: customer|agent|tool, text, ts?, action?}` |
| `intent` | string | From source labels where present |
| `language`* | string | ISO 639-1 |
| `meta` | object | Source-specific extras |

### 2.2 SFT record

| Field | Type | Notes |
|---|---|---|
| `id`* | string | `<conversation_id>#<turn index>` |
| `messages`* | list | Chat messages up to and including the target agent turn |
| `target_turn`* | int | Index of the agent turn trained on (completion-only loss) |
| `score` | float | Scorer result, 0–1 |
| `source`*, `license`* | | Copied from the conversation |

### 2.3 OPD prompt

| Field | Type | Notes |
|---|---|---|
| `id`* | string | |
| `prompt`* | list | Chat messages ending with a customer turn |
| `teacher_id`* | enum | `voice` (chat turns) or `base` (tools, policy, instructions) |
| `tools` | list | Tool schemas for `base` prompts (xLAM) |
| `source`*, `license`* | | |

### 2.4 Eval item

| Field | Type | Notes |
|---|---|---|
| `id`* | string | |
| `context`* | list | Conversation up to an agent turn |
| `reference`* | string | The real agent reply |
| `kind`* | enum | `voice`, `tool`, `policy`, `slop_negative` |
| `expected_tool_call` | object | For `tool` items |

The eval set is frozen per version (`eval-vE`). New items create a new eval version.

### 2.5 Feedback record

| Field | Type | Notes |
|---|---|---|
| `trace_id`* | string | MLflow trace ID |
| `model_version`* | string | `vK` |
| `mode`* | enum | `blind_review`, `draft_edit` |
| `decision`* | enum | `prefer_model`, `prefer_human`, `tie`, `send`, `edit`, `reject` |
| `draft`, `final_text` | string | For draft mode |
| `reason`, `flags` | string, list | e.g. `wrong_fact`, `policy`, `slop`, `claims_human` |
| `reviewer`* | string | Pseudonymous ID |

## 3. Configuration

Configs are YAML, validated by Pydantic. The resolved config is logged with every run.

```yaml
# configs/models/gemma4-e4b.yaml
model:
  id: google/gemma-4-E4B-it
  revision: <pinned commit>
  chat_template: gemma-4          # non-thinking
  thinking: false
  max_seq_len: 4096

# configs/train/sft.yaml
sft:
  lora: {r: 64, alpha: 128, dropout: 0.0, target_modules: all-linear}
  epochs: 2
  lr: 1.0e-4
  packing: true
  loss_on: completion_only
  seed: 42

# configs/train/opd.yaml
opd:
  trainer: DistillationTrainer    # synchronous, one GPU
  beta: 1.0                       # reverse KL
  on_policy: 1.0
  kl_clip_per_token: 5.0
  student_lora: {r: 64, alpha: 128}
  teachers:
    voice: {adapter: <hub ref to voice LoRA>, hidden_system_prompt: resources/persona.md}
    base:  {adapter: null}
  prompt_mix: {voice: 0.7, base: 0.3}
  max_new_tokens: 256
  temperature: 1.0
  seed: 42

# configs/gates/thresholds.yaml   (reviewed PR only)
l1:
  pii_leaks_max: 0
  slop_rate_max_vs_champion: 1.0     # ratio; must not exceed champion
  tool_call_validity_min_vs_base: 1.0
  ifeval_drop_max: 0.02
l2:
  human_likeness_ci: 0.95            # interval must exclude zero gain
  correctness_drop_max: 0.0
  policy_drop_max: 0.0
```

Values above are starting points; Phase −1 sets the real thresholds from the stock-model baseline.

## 4. Naming and versioning

| Thing | Pattern | Example |
|---|---|---|
| Dataset repo | `<hf-org>/cx-voice-data` (`<hf-org>` is an organization or a personal username, `HF_ORG`) | |
| Dataset version | git tag `vN` | `v3` |
| Eval set version | git tag `eval-vE` in the dataset repo | `eval-v1` |
| Model repo | `<hf-org>/cx-voice-<base>` | `cx-voice-gemma4-e4b` |
| Model version | git tag `vK`, containing `adapter/`, `merged/`, `gguf/`, `Modelfile`, `README.md` | `v2` |
| MLflow experiment | `cx-voice` | |
| MLflow dataset input | HF dataset repo + tag `vN`, via `mlflow.log_input` | `cx-voice-data` `v3` |
| MLflow registered model | `cx-voice-<base>`, one version per `vK` (lineage manifest + model card; weights stay on the Hub) | `cx-voice-gemma4-e4b` version 2 |
| MLflow registry aliases | `candidate`, `uat`, `champion` (model; set only by `cxv gate` and `cxv serve`) | `cx-voice-gemma4-e4b@uat` |
| Dataset approval | `approved`: MLflow tag on the dataset-build run plus the Hub tag (not an alias) | |
| Ollama model | `cx-voice:<stage>` | `cx-voice:uat` |

## 5. Evaluation gates

### L1 automated (every checkpoint, minutes)

| Check | How |
|---|---|
| Slop-phrase rate | Count matches of `resources/slop_phrases.txt` (regex, case-insensitive) per 100 replies |
| Reply length | Median and p90 tokens vs real agent replies on the same items |
| Markdown rate | Share of replies with bullets, headers or bold |
| PII leakage | Canary strings and Presidio scan on outputs; must be 0 |
| Tool-call validity | JSON-schema validation and argument match on xLAM held-out items |
| Instruction following | IFEval subset; drop vs stock base |
| Claims to be human | Regex + judge rule; must be 0 |

### L2 LLM judge (each surviving candidate)

- Judge: a stronger model from a different family than the student, served by Ollama (for example Qwen4-35B-A3B GGUF for a Gemma student).
- Human-likeness: given context, the real reply and the model reply in random order, the judge picks which one a human agent wrote. Each pair runs in both orders; disagreements count as ties.
- Correctness and policy: rubric scores (1–5) against the reference and policy notes.
- Every call is an MLflow trace with inputs, verdict and rationale.
- The judge may use `mlflow.genai.evaluate` with custom scorers, as long as both-order pairing and bootstrap intervals stay.
- Report: win rate vs champion with a 95% bootstrap interval; correctness and policy deltas.

### Calibration (before first use, and when judge, prompt or rubric changes)

- Human-human agreement on a labelled set first; then judge-human Cohen's kappa. Iterate on the rubric while kappa < 0.61.
- Position-bias test: verdict flip rate across orders.

### L3 human review (final candidate)

- Blind review in the UAT app, at least 3 reviewers per item; pass when reviewers prefer or tie with the champion and no critical flags remain open.

## 6. Non-functional requirements

| ID | Requirement | How it is met |
|---|---|---|
| NFR-1 | Reproducible runs | Config hash, dataset revision, container digest and seed logged; `cxv` rejects dirty git trees for release runs |
| NFR-2 | Lineage | Lineage record in model card and MLflow run |
| NFR-3 | Safety | L1 PII and claims-to-be-human checks are hard limits |
| NFR-4 | No OOM hangs | Watchdog + per-process memory cap on every GPU job |
| NFR-5 | 4B cycle < 1 day | Packing, Unsloth kernels, flash-linear-attention for Qwen |
| NFR-6 | Secrets | HF token and MLflow credentials in the gitignored repo `.env`; never logged |
| NFR-7 | Licensing | Row-level license; model card lists licenses and marks internal-only |

NFR-1 and NFR-2 on MLflow outages: if MLflow becomes unreachable mid-run, lineage writes (inputs, registry, aliases, traces) fail the job; per-step metrics may be buffered with MLflow async logging, and the run result must say so.

## 7. Acceptance criteria for Phase −1 (release R0)

- [ ] `cxv data build` produces the Hub dataset `cx-voice-data` at tag `v1` from all five sources, with a dataset card, logged to MLflow as a dataset input.
- [ ] `cxv train sft` and `cxv train opd` complete for Gemma 4 E4B on the GB10 with no OOM, logged to MLflow.
- [ ] `cxv gate run` produces L1 and L2 reports against the stock-model baseline, with MLflow traces.
- [ ] `cxv publish` pushes merged weights, GGUF and Modelfile to `cx-voice-gemma4-e4b:v1`.
- [ ] `cxv serve set-stage uat v1` sets the MLflow alias uat and makes `cx-voice:uat` answer the UAT app's smoke test.
- [ ] A reviewer completes 20 blind reviews and 20 draft edits; `cxv feedback export` produces a feedback dataset.
- [ ] A rollback (`cxv serve set-stage uat <previous>`) moves the MLflow alias uat back and completes in under 5 minutes.

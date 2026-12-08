# CX Voice — Technical Specification

| | |
|---|---|
| Owner | AI Platform team, OPSWAT |
| Status | Draft for review (rewritten for ms-swift, ADR-012/013) |
| Last updated | 2026-12-08 |
| Related | [PRD](../product/prd.md) · [Architecture](../architecture/architecture.md) · [Implementation plan](../plans/implementation-plan.md) |

Requirement IDs (FR-*, NFR-*) refer to the [PRD](../product/prd.md). ms-swift references are to the pinned commit `93e0f54` (`docker/swift.Dockerfile`).

## 1. CLI

One entry point, `cxv` (Typer), running on the host. GPU work is ms-swift inside the `swift` image, always through `cxv queue`. Every command writes a JSON result to stdout and an MLflow run. Exit codes: `0` success, `1` error, `2` gate failed, `3` refused (precondition not met).

| Command | Does | Output | FR |
|---|---|---|---|
| `cxv data build --config <data.yaml>` | Load, clean, redact, de-macro, score, format, split, publish | Hub dataset tag `vN` + dataset card; MLflow dataset input | FR-D1–D9 |
| `cxv data approve <vN>` | Mark a dataset version approved after sample review | MLflow tag `approved` on the build run + Hub tag `vN-approved` | FR-T3 |
| `cxv train run <swift.yaml> --data <vN> [--adapter <ref>] [--dry-run]` | Check `vN` approved; inject run keys (§3.3); write `resolved.yaml`; open an MLflow parent run (resolved YAML, `config_hash`, lineage); submit `swift sft\|rlhf <resolved.yaml>` to the queue; on success push the adapter/checkpoint to the model repo under `runs/<run_id>` | Adapter or checkpoint on the Hub; MLflow runs | FR-T1, FR-T2, FR-T5 |
| `cxv eval l1 --candidate <ref>` | Generate replies on `eval-vE` with `swift infer` (queued) and run L1 checks | L1 report | FR-E1, FR-T4 |
| `cxv eval l2 --candidate <ref> --baseline <ref>` | Pairwise judge, both orders | L2 report + traces | FR-E2 |
| `cxv eval calibrate --labels <file>` | Judge vs human agreement, position bias | Calibration report | FR-E3 |
| `cxv gate run --candidate <ref>` | L1 → L2 → decision against `gates/thresholds.yaml` | Pass: registered version (Hub repo + commit SHA, idempotent per SHA) with alias `candidate`. Fail: exit 2 | FR-E4, FR-E5 |
| `cxv publish` | For the `candidate` version: `swift export --merge_lora true --push_to_hub true --use_hf true` (queued), Hub tag `vK`, model card, MLflow version tag `hub_tag=vK` | Hub tag `vK` with `adapter/`, `merged/`, `README.md` | FR-P1, FR-P2 |
| `cxv serve set-stage <uat\|champion> <vK>` | Move the alias; for `uat`, restart `cx-voice-serve` on `merged/` at `vK` and smoke-test it | MLflow alias; endpoint serving `cx-voice-uat` | FR-P3, FR-P4 |
| `cxv feedback export --since <date>` | Export reviewed UAT feedback as a source dataset | Feedback dataset on the Hub | FR-U4 |
| `cxv queue submit --image swift -- <cmd...>` / `status` / `list` / `cancel` / `worker` | One-GPU FIFO queue. The worker stops `cx-voice-serve`, runs the job under the watchdog as a labelled, memory-capped `docker run` (ADR-011), and restarts serve only if alias `uat` exists | Job ID, state, logs under `CXV_CACHE_DIR/queue` | FR-O1, FR-O2, NFR-4 |

Preconditions (exit 3): training on an unapproved dataset; `--adapter` not on the Hub; publishing without a `candidate` alias; `set-stage uat` on a version without a model card; MLflow unreachable or rejecting the login; a dirty git tree for a release run.

## 2. Data contracts

JSONL rows pushed to the dataset repo. Training files use **ms-swift's dataset format** so ms-swift reads them with no plugin. Fields marked * are required. Pydantic models in `cx_voice.common.schemas` validate every row before publish.

### 2.1 Conversation (loader output, internal)

| Field | Type | Notes |
|---|---|---|
| `conversation_id`* | string | `<source>:<original id>` |
| `source`* | enum | `abcd`, `twitter`, `ubuntu`, `xlam`, `bitext`, `feedback`, later `cx` |
| `license`* | string | SPDX-style id or `unknown` |
| `turns`* | list | `{role: customer\|agent\|tool, text, ts?, action?}` |
| `intent`, `meta` | string, object | Optional |
| `language`* | string | ISO 639-1 |

### 2.2 SFT row → `sft/{train,dev}.jsonl`

| Field | Type | Notes |
|---|---|---|
| `messages`* | list | `{role: system\|user\|assistant\|tool, content}`; ends with the target agent turn (`assistant`) |
| `id`*, `source`*, `license`* | string | Lineage columns. ms-swift ignores extra columns; verify at the pinned commit with `remove_unused_columns` |
| `score` | float | Scorer result, 0–1 |

Loss is on the last assistant turn only: `loss_scale: last_round` in the SFT config.

### 2.3 OPSD prompt row → `opsd/voice.jsonl`, `opsd/base.jsonl`

| Field | Type | Notes |
|---|---|---|
| `messages`* | list | Chat messages ending with a customer (`user`) turn |
| `teacher_prompt` | string | Voice rows only. Replaces the content of the last user message **for the teacher only** (ms-swift `swift/rl_core/data.py`). Built by `cx_voice.train.privileged.build_teacher_prompt(prompt, resources/persona.md [+ exemplars])`; must contain the customer turn |
| `teacher_id`* | enum | `voice` (file `voice.jsonl`) or `base` (tools, policy; file `base.jsonl`) |
| `tools` | list | Tool schemas for `base` rows (xLAM), in ms-swift's `tools` format |
| `id`*, `source`*, `license`* | string | |

### 2.4 Eval item → `eval/eval-vE.jsonl` (frozen per version)

| Field | Type | Notes |
|---|---|---|
| `id`*, `context`*, `reference`* | | Conversation up to an agent turn; the real agent reply |
| `kind`* | enum | `voice`, `tool`, `policy`, `slop_negative` |
| `expected_tool_call` | object | For `tool` items |

### 2.5 Feedback record

| Field | Type | Notes |
|---|---|---|
| `trace_id`*, `model_version`* (`vK`) | string | |
| `mode`* | enum | `blind_review`, `draft_edit` |
| `decision`* | enum | `prefer_model`, `prefer_human`, `tie`, `send`, `edit`, `reject` |
| `draft`, `final_text`, `reason`, `flags` | | Flags such as `wrong_fact`, `policy`, `slop`, `claims_human` |
| `reviewer`* | string | Pseudonymous ID |

## 3. Configuration

### 3.1 Two kinds of config

| Kind | Files | Validated by |
|---|---|---|
| **Training (ms-swift)** | `configs/swift/*.yaml`: ms-swift argument files, passed to `swift sft\|rlhf\|export` unchanged apart from injected keys | ms-swift's own argument parsing; `cxv train run --dry-run` runs `swift <cmd> --help`-level checks in the image |
| **Ours (typed)** | `configs/data/*.yaml`, `configs/gates/thresholds.yaml`, `configs/serve/serve.yaml` | Pydantic models in `cx_voice.common.config` (ADR-010): `extra="forbid"`, `Literal` fixed values, `${VAR}` expansion, secrets refused |

Training config models (`ModelConfig`, `SFTConfig`, `OPDConfig`, `LoraConfig`, `TeacherConfig`) are removed (ADR-013).

### 3.2 Required keys in every `configs/swift/*.yaml`

`model`, `use_hf: true`, `torch_dtype: bfloat16`, `attn_impl: sdpa`, `tuner_type: lora`, `seed`, `report_to: [mlflow]`, and the chat-template setting that keeps thinking off. `cxv train run` refuses a file missing any of these, or one that sets a key it injects.

### 3.3 Keys injected by `cxv train run`

| Key | Value |
|---|---|
| `dataset` | Hub paths of the approved `vN` split files, for example `<hf-org>/cx-voice-data:sft/train.jsonl@vN` (exact ms-swift Hub dataset syntax verified in M2) |
| `val_dataset` | the matching `dev` file |
| `adapters` | `--adapter` reference (OPSD starts from the voice LoRA) |
| `output_dir` | `$CXV_RUNS_DIR/<run_id>` |
| `run_name`, `logging_dir` | MLflow child-run name |

The resolved file goes to `$CXV_RUNS_DIR/<run_id>/resolved.yaml` and is logged as an artifact. `config_hash` is the first 12 hex chars of SHA-256 over the sorted-key JSON of the resolved YAML plus the data and gate configs.

### 3.4 Repository configs

```yaml
# configs/swift/sft-qwen35-4b.yaml   (swift sft)
model: Qwen/Qwen3.5-4B
use_hf: true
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

# configs/swift/opsd-qwen35-4b.yaml   (swift rlhf --rlhf_type gkd; ms-swift examples/train/rlhf/opsd/opsd.sh)
rlhf_type: gkd
model: Qwen/Qwen3.5-4B
use_hf: true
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

# configs/swift/*-qwen4-35b.yaml: same keys; model Qwen/Qwen4-35B-A3B, FP8 or 4-bit base,
# lora_rank 8-16, experts_impl grouped_mm, router_aux_loss_coef 1e-3 (ms-swift examples/models/qwen4_moe/).
# Values are set from the M7 memory check, not guessed.

# configs/serve/serve.yaml   (typed: ServeConfig)
serve:
  port: 8000
  max_model_len: 8192
  gpu_memory_utilization: 0.6
  served_model_name: "cx-voice-{stage}"

# configs/gates/thresholds.yaml   (typed: GateThresholds; reviewed PR only)
l1:
  pii_leaks_max: 0                   # hard limit; must be 0
  claims_human_max: 0                # hard limit; must be 0
  slop_rate_max_vs_champion: 1.0
  tool_call_validity_min_vs_base: 1.0
  ifeval_drop_max: 0.02              # IFEval via swift eval
l2:
  judge: {backend: anthropic, model: "${CXV_JUDGE_MODEL}"}   # or backend: openai_compatible + base_url
  human_likeness_ci: 0.95
  correctness_drop_max: 0.0
  policy_drop_max: 0.0
  min_pairs: 300

# configs/data/phase-minus-1.yaml   (typed: DataConfig) — unchanged sources; scorer uses the judge settings
```

Validation rules carried over from ADR-010: unknown keys fail; `thinking: true` is rejected wherever it appears; mixes sum to 1; `l1.pii_leaks_max` and `l1.claims_human_max` must be 0; `${VAR}` names containing `TOKEN`, `KEY`, `SECRET` or `PASSWORD` are refused.

## 4. Naming and versioning

| Thing | Pattern | Example |
|---|---|---|
| Dataset repo / version | `<hf-org>/cx-voice-data` / tag `vN`; approved = `vN-approved` + MLflow tag | `v3` |
| Eval set | tag `eval-vE` in the dataset repo | `eval-v1` |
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

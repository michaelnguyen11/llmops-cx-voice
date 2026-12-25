# ADR-013: ms-swift-native repository: keep only what ms-swift does not do

- **Status:** Accepted
- **Date:** 2026-12-08
- **Extends:** ADR-012 (ms-swift for SFT and OPSD)
- **Serves:** G2 (repeatable), G3 (lineage), NFR-5 (cycle time)

## Context

ADR-012 moved training to ms-swift. The earlier repo design kept its own layer around training (typed training configs, training images, export and serving); ms-swift already covers all of it, as checked in its source (commit 93e0f54):

| Need | ms-swift |
|---|---|
| SFT, OPSD/GKD, GRPO | `swift sft`, `swift rlhf --rlhf_type gkd` |
| Config files | Every command accepts a YAML or JSON argument file: `swift sft configs/swift/x.yaml` |
| Merge, quantize, push | `swift export --merge_lora`, `--quant_method`, `--push_to_hub --hub_model_id` |
| Serving | `swift deploy` (vLLM, OpenAI-compatible API) |
| Benchmarks | `swift eval` (EvalScope) |
| Hugging Face Hub | `use_hf: true` (the default is ModelScope) |
| Tracking | `report_to: mlflow` (transformers callback) |

ms-swift does **not** cover:
1. Turning CX transcripts into training data: PII redaction, de-macro, conversation splits, licences, `teacher_prompt`.
2. Human-likeness gates: L1 style checks, the calibrated L2 judge, L3 human review.
3. A model registry with promotion aliases, lineage, and a UAT feedback loop.

## Decision

The repo keeps those three things plus GB10 operations, and delegates everything else to ms-swift.

| Keep (ours) | Delegate to ms-swift |
|---|---|
| `cxv data` (build, approve) → ms-swift JSONL on the Hub | Training: `swift sft`, `swift rlhf` from `configs/swift/*.yaml` |
| `cxv eval` (L1, L2, calibrate) and `cxv gate` | Merge and push: `swift export` |
| `cxv train run`: a thin wrapper for lineage (approved-data check, MLflow parent run, Hub push of the adapter) | Serving: `swift deploy` as the `cx-voice-serve` Compose service |
| `cxv publish`, `cxv serve` (MLflow aliases + restart of the serve service) | Benchmarks (IFEval etc.): `swift eval` |
| UAT app, feedback export | |
| MLflow server, queue + watchdog, one `swift` image | |

Rules that follow:
- **Training configs are ms-swift YAML**, checked in under `configs/swift/`. `cxv train run` passes them to ms-swift unchanged, except for the run-specific keys it injects (`dataset`, `output_dir`, `adapters`, `run_name`). Typed Pydantic models (ADR-010) remain for our own configs only: data, gates, serve.
- **`config_hash`** for a training run hashes the ms-swift YAML after injection, plus our data and gate configs.
- **Serving** is vLLM through `swift deploy`, which uses the same image as training. The model served for UAT is the merged weights at Hub tag `vK`. For the 35B target, vLLM serves Qwen4 MoE directly.
- **The queue stops `cx-voice-serve`** before a GPU job (ADR-011).
- **Models:** Qwen3.5-4B is the experiment track and Qwen4-35B-A3B is the target. One model family keeps one tokenizer story.

## Consequences

- Less code to write and maintain. M2/M3 become ms-swift configs and a wrapper, not trainers.
- New ms-swift features (Megatron, GRPO, new models) are one config change away.
- Contract: `common/config.py` types only our configs (data, gates, serve); the golden `config_hash` test covers the inputs above.
- ms-swift is pinned to a main commit until a release contains Qwen4. Bumps need the GB10 spike checks (`scripts/gb10/install-ms-swift.sh`).
- `swift deploy` keeps the model in GPU memory. The queue must stop it before every training job, and the watchdog floor still applies.

## Amendment (task 4.4, 2026-12-22): gate run

- **Explicit evidence flags.** `cxv gate run` takes `--candidate`, `--champion`, `--brand-swap-report`, `--drift-report`, `--frozen-gen-dir`, `--champion-frozen-gen-dir`, `--l2-run` and `--calibration-run`, not the original `--candidate <ref>` alone. The gate collects evidence that queued jobs and judge runs already produced; it never runs a GPU job or a judge call (one GPU, one job: ADR-011). Each piece is verified to belong to the candidate before it counts.
- **Exit codes.** Exit 2 means an evaluated check failed. Exit 3 means a precondition was refused, or evidence is missing, not evaluated or belongs to another model or rule. A Typer usage error (a missing flag) also exits 2; read the JSON on stdout to tell them apart.
- **Champion and L2 baseline.** If the registry has a `champion` alias, `--champion` must be that version's training run. With no alias (today), `--champion` is a declared comparison and the report, summary and gate-run tag `cxv.gate.champion_source` say `declared`. The L2 baseline must be the stock base model at the candidate's own model and revision, or the `--champion` run; anything else is refused.

## Amendment (task 4.4, 2026-12-25): reference model of the first release

Owner decision: remove everything built on the retail data. This replaces the parts above that depended on it.

- **No frozen-file evidence.** `--frozen-gen-dir` and `--champion-frozen-gen-dir` are gone, with the frozen retail test file and its secret-ask exemptions. The slop comparison and a second hard-limit check read the replies the L2 run judged, so both models answer the same pinned eval sample. The second hard-limit check is therefore smaller: 320 replies (the default L2 sample) instead of the 1,134 of the frozen file, so a rare violation is less likely to show up in it.
- **`--champion base` (implementation choice, not part of the owner decision above).** With no `champion` alias there is no model trained on this data to compare with, so the reference may be the stock base model, for slop, the brand-swap raw guards and L2, under unchanged thresholds. It is refused once an alias exists. The slop comparison needs an L2 run whose baseline is the reference model.

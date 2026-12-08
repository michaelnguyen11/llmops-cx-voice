# ADR-013: ms-swift-native repository: keep only what ms-swift does not do

- **Status:** Accepted
- **Date:** 2026-12-08
- **Extends:** ADR-012 (ms-swift for SFT and OPSD)
- **Supersedes:** ADR-005 (Ollama serving), the Ollama parts of ADR-011, the GGUF export of ADR-002, and the training config models of ADR-010 (`ModelConfig`, `SFTConfig`, `OPDConfig`, `LoraConfig`, `TeacherConfig`)
- **Serves:** G2 (repeatable), G3 (lineage), NFR-5 (cycle time)

## Context

ADR-012 moved training to ms-swift. The repo still planned its own layer around training: typed SFT and OPD configs, `cxv train` logic, two training images (Unsloth, TRL), GGUF export and Ollama serving. ms-swift already covers all of it, as checked in its source (commit 93e0f54):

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

| Keep (ours) | Replace with ms-swift | Remove |
|---|---|---|
| `cxv data` (build, approve) → ms-swift JSONL on the Hub | Training: `swift sft`, `swift rlhf` from `configs/swift/*.yaml` | `docker/base`, `sft`, `opd` Dockerfiles, `sft`/`opd` extras, Unsloth, TRL |
| `cxv eval` (L1, L2, calibrate) and `cxv gate` | Merge and push: `swift export` | GGUF export, `configs/serve/Modelfile.j2` |
| `cxv train run`: a thin wrapper for lineage (approved-data check, MLflow parent run, Hub push of the adapter) | Serving: `swift deploy` as the `cx-voice-serve` Compose service | `deploy/ollama/`, Ollama in the queue worker |
| `cxv publish`, `cxv serve` (MLflow aliases + restart of the serve service) | Benchmarks (IFEval etc.): `swift eval` | Training config models in `config.py` |
| UAT app, feedback export | | |
| MLflow server, queue + watchdog, one `swift` image | | |

Rules that follow:
- **Training configs are ms-swift YAML**, checked in under `configs/swift/`. `cxv train run` passes them to ms-swift unchanged, except for the run-specific keys it injects (`dataset`, `output_dir`, `adapters`, `run_name`). Typed Pydantic models (ADR-010) remain for our own configs only: data, gates, serve.
- **`config_hash`** for a training run hashes the ms-swift YAML after injection, plus our data and gate configs.
- **Serving** is vLLM through `swift deploy`, which uses the same image as training. The model served for UAT is the merged weights at Hub tag `vK`. For the 35B target, vLLM serves Qwen4 MoE directly. GGUF conversion of Qwen4's PLE and MTP parts is unproven.
- **The queue stops `cx-voice-serve`** before a GPU job, not Ollama (an update to ADR-011).
- **Models:** Qwen3.5-4B is the experiment track and Qwen4-35B-A3B is the target. Gemma 4 E4B is dropped from Phase −1: it had VLM-processor issues, and keeping one family keeps one tokenizer story.

## Consequences

- Less code to write and maintain. M2/M3 become ms-swift configs and a wrapper, not trainers.
- New ms-swift features (Megatron, GRPO, new models) are one config change away.
- Contract change: training config models leave `common/config.py`, and the golden `config_hash` test is rebuilt around the new inputs.
- ms-swift is pinned to a main commit until a release contains Qwen4. Bumps need the GB10 spike checks (`scripts/gb10/install-ms-swift.sh`).
- `swift deploy` keeps the model in GPU memory. The queue must stop it before every training job, and the watchdog floor still applies.

# ADR-012: ms-swift for SFT and on-policy self-distillation

- **Status:** Accepted (2026-12-08, owner decision: follow ms-swift). Pins are confirmed by the GB10 spike in `docs/runbooks/ms-swift-spike.md`.
- **Date:** 2026-12-08
- **Supersedes:** ADR-002 (Unsloth for SFT, TRL for OPD) and ADR-008 (synchronous TRL `DistillationTrainer`), once Accepted.
- **Task:** 3.1-3.3
- **Serves:** FR-T1, FR-T2, NFR-4 (memory)

## Context

1. **Target model.** The production student is **Qwen4-35B-A3B**: MoE, 35B total and 3B active, plus 20B N-gram embeddings and a 2B MTP module, so about 114 GB of BF16 weights. Its tokenizer is Qwen4's own (remote code, tiktoken). Qwen3.5-4B is the experiment model.
2. **Teacher constraint.** OPD scores the student's own tokens, so the teacher must share the student's tokenizer. For Qwen4-35B-A3B, no other open model is known to share that tokenizer, and a second copy of the weights does not fit in 128 GB. The practical teacher is **the student itself with privileged context**: OPSD (arXiv 2601.18734). The voice signal comes from the SFT voice LoRA plus a hidden persona prompt.
3. **TRL 1.19.0 gaps** (`gb10-notes.md`): no privileged teacher context, no per-token KL clip, VLM processors rejected with multiple teachers, and one model copy per teacher. Closing them means maintaining a fork of TRL's loss code.
4. **ms-swift 4.x** (Apache-2.0) already has these, per `examples/train/rlhf/opsd/` and `swift/arguments/rlhf_args.py` at commit 93e0f54 (4.7.0.dev0):
   - OPSD through a `teacher_prompt` column, which replaces the last user message for the teacher only (`swift/rl_core/data.py`);
   - three teacher modes: **dynamic** self-teacher (no `--teacher_model`: the teacher is the student's current weights, so one copy); **fixed** self-teacher (`--teacher_model` = `--model` with LoRA: the base model through `disable_adapter()`, still one copy); and a separate teacher (`--teacher_adapters`, which loads a second frozen copy);
   - multi-teacher routing through `--teacher_model_server` (vLLM, top-k logprobs, routed by a dataset column via `--teacher_tag_key`);
   - vLLM colocate rollouts, LoRA/QLoRA/FP8, Megatron-SWIFT for MoE, GRPO/OPD-RL (`--rlhf_type grpo` with a teacher) as a later step;
   - SFT in the same tool (`swift sft`), so one stack covers both stages.

## Decision

1. **ms-swift is the stack for SFT and OPD/OPSD.** It is pinned to main `93e0f54` (Qwen4 `qwen4_moe` template; examples `examples/models/qwen4_moe/`) and moves to a release tag once one contains Qwen4. It runs in one image, `docker/swift.Dockerfile`, built on NVIDIA's `nvcr.io/nvidia/vllm:26.09-py3` (torch + vLLM for GB10). pip may not replace NVIDIA's torch or vLLM builds. This image replaces the `sft` (Unsloth) and `opd` (TRL) images. `cxv train` writes ms-swift arguments from our typed configs, and `cxv data` exports ms-swift JSONL (`messages`, `teacher_prompt`, `teacher_tag`).
2. **Data contract follows the ms-swift convention.** `OPDPrompt.teacher_prompt: str | None` is the teacher's replacement for the last user message: hidden persona notes plus the customer turn, built by `cx_voice.train.privileged.build_teacher_prompt`. The student never sees it. `TeacherConfig.shares_weights_with` declares the base teacher as "the voice teacher's model with the adapter off".
3. **Recipe by scale:**

   | | Qwen3.5-4B (experiment) | Qwen4-35B-A3B (target) |
   |---|---|---|
   | SFT | `swift sft`, LoRA, voice data | same, on FP8 or 4-bit base weights (QLoRA-style) |
   | OPD | `swift rlhf --rlhf_type gkd --lmbda 1 --beta 1`; the student LoRA starts from the voice LoRA; **dynamic** self-teacher with `teacher_prompt` | same, single copy of the weights; FSDP2 or Megatron-SWIFT per the `qwen4_moe` examples |
   | Base teacher (tools, policy rows) | second teacher through `--teacher_model_server` (two small vLLM servers fit) | fixed self-teacher pass and/or `--sft_alpha`; see consequences |

4. **Follow ms-swift; no custom trainer.** Gaps are handled with ms-swift's own options (teacher modes, `--sft_alpha`, `--teacher_model_server`) or its `--external_plugins` hook, never a fork. A TRL `DistillationTrainer` subclass was prototyped (privileged view, per-token clip, adapter-off teachers) and dropped by this decision. It lives in the ADR-012 discussion history if it is ever needed.

## Consequences

- One training tool instead of two, and no Unsloth/TRL import clash. GGUF export for Ollama moves from Unsloth to llama.cpp `convert_hf_to_gguf.py` after merging the LoRA (M5). That needs checking for Qwen4.
- **Open (spike):**
  1. ms-swift on GB10 (aarch64, sm_121): `scripts/gb10/install-ms-swift.sh` builds and verifies the image (sm_121, Qwen4 template, vLLM generation); then vLLM colocate, SDPA, DeepSpeed zero0.
  2. Qwen4-35B-A3B on the GB10. ms-swift supports it (`examples/models/qwen4_moe/fsdp2_sft.sh`, `megatron_sft.sh`), but its example offloads the ~20B PLE table (~38 GiB bf16) to host memory. On unified memory that saves nothing, so measure the real peak. The NGC 26.09 transformers or vLLM may predate Qwen4; `scripts/gb10/install-ms-swift.sh` checks this.
  3. Tool and policy drift in the 35B run, handled the ms-swift way: dynamic self-teacher for voice rows, plus a fixed-teacher pass (`--teacher_model` = `--model`, base through `disable_adapter()`) and/or `--sft_alpha` on tool and policy rows. Choose from measured drift in tool and policy evals.
  4. **No per-token KL clip in ms-swift** (`gkd_loss.py` sums JSD). Measure the style-token spike first. If needed, add it through `--external_plugins`, or ask upstream for a flag.
  5. MLflow logging through `--report_to mlflow` (transformers callback), plus our parent/child run linking.
- Spec 2.3 changes (contract PR); training configs become `configs/swift/*.yaml` (ADR-013). The golden config hash moved from `5735eece37e5` to `3a9e3324c168` because `TeacherConfig` gained a field. No OPD runs exist yet, so lineage is unaffected.

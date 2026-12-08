# GB10 notes (ARM64 + Blackwell sm_121)

What does not work, or only works with care, on the Dell Pro Max GB10. Per CLAUDE.md, record
library gaps here and stop to ask rather than hacking around them. Facts are marked
**[verified]** (installed source, registry metadata, or official docs) or **[to verify]**
(inferred; proven by the container smoke test in `tests/smoke/`).

Host: driver 580.159.03, CUDA 13.0, Docker 29.2.1.

## Container stack (task 0.2)

| Component | Pin | Notes |
|---|---|---|
| Base | `nvcr.io/nvidia/pytorch:26.09-py3@sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6` | arm64 manifest `sha256:307c449df7dabed6b36e017a2b2f2e45bdec9dc203b81507111315f1e971de6e`; torch `2.14.0a0+b2c75dd`, CUDA 13.4.1 |
| uv | 0.13.13 | |
| flash-linear-attention / fla-core | 0.6.1 / 0.6.1 | no `[cuda]` extra |
| sft image | unsloth 2026.12.4, unsloth_zoo 2026.12.3, transformers 5.17.0, trl 1.15.0, peft 0.22.0, accelerate 1.16.0, datasets 4.8.5 | |
| opd image | trl 1.19.0, peft 0.22.0, transformers 5.17.0, accelerate 1.16.0 | no unsloth |
| google/gemma-4-E4B-it | `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | |
| Qwen/Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | |
| llama.cpp converter (Unsloth fork) | `b13042-mix-589382b` | `UNSLOTH_LLAMA_CPP_CONVERTER_TAG` in the sft image |

Get or re-check a digest without pulling:
`docker buildx imagetools inspect nvcr.io/nvidia/pytorch:26.09-py3`.

## Base image and CUDA

- **NGC >= 26.10 cannot be used for SFT yet.** 26.10 and 26.11 ship torch `2.15.0a0`, and under
  PEP 440 a pre-release of 2.15.0 fails unsloth's `torch<2.15.0`, so the resolver would try
  to replace the NGC torch. Stay on 26.09 (26.08 is the fallback, also torch 2.14) until
  unsloth lifts the cap. [verified: wheel metadata, image config]
- **No explicit sm_121 build.** NGC 26.09 sets `TORCH_CUDA_ARCH_LIST=8.0 8.6 9.0 10.0 11.0 12.0+PTX`.
  The GB10 runs the sm_120 kernels. [verified: image config; sm_120 to sm_121 binary
  compatibility to verify]
- **Driver 580 runs the CUDA 13.4 image** through CUDA minor-version compatibility (CUDA 13.x
  needs driver >= 580). The image's compat driver is 615.71.09. PTX built by the 13.4
  toolchain cannot be JIT-compiled by driver 580, so any kernel that relies on PTX JIT will
  fail. [verified: CUDA compatibility guide; runtime behaviour to verify]
- **uv ignores `PIP_CONSTRAINT`.** NGC sets `PIP_CONSTRAINT=/etc/pip/constraint.txt`, but uv only
  reads `UV_CONSTRAINT`. The base image sets `UV_CONSTRAINT` explicitly, and
  `cxv-guarded-install` fails the build if an install changes torch or triton. [verified:
  image config, `uv pip install --help`] Whether the NGC constraint file conflicts with our
  pins (e.g. unsloth's `typer<0.29`) is unknown until the first build. [to verify]

## Libraries

- **xformers** is not used on aarch64: unsloth only depends on it for x86_64 and falls back to
  SDPA. The sft image fails to build if xformers is present. [verified: unsloth metadata]
- **causal-conv1d** has no wheel (1.7.0 is source only), so it is not installed; transformers
  uses its torch fallback for the Qwen3.5 short convolution. [verified: PyPI, transformers source]
- **flash-linear-attention 0.6.1** is pure Python with Triton kernels, so there is no aarch64
  build. Install it without the `[cuda]` extra, which would pull torch and triton from PyPI.
  transformers uses the local `fla` package before its torch fallback. [verified: wheel
  metadata, `transformers/integrations/hub_kernels.py`] Triton compiling the gated-delta-rule
  kernels for sm_121 is untested; there are forum reports of Triton GDN compile errors on DGX
  Spark. [to verify]
- **bitsandbytes**: use >= 0.50.2 if 4-bit is ever needed (it adds an sm121 dispatch rule);
  0.48.0, used by older DGX Spark guides, is excluded by unsloth. The default is bf16 LoRA
  (Unsloth advises against QLoRA for Qwen3.5). [verified: bnb release notes, unsloth metadata]
- **Gemma 4 needs `attn_implementation="sdpa"`.** Its global layers have head_dim 512, and
  FlashAttention-2 rejects head dims above 256. `ModelConfig` has no `attn_implementation`
  field, so the training code must set sdpa for Gemma 4 until a contract change adds one.
  [reported in unsloth#5154 on sm_120; to verify on GB10]
- **Gemma 4 `use_cache=False`** produced garbage logits before transformers#45312
  (issue #45242). transformers 5.17.0 contains the fix: KV-shared layers read
  `shared_kv_states` instead of the cache. [verified: source; logits parity in the smoke test]
- **Gemma 4 E4B tokenizer**: revision `4ecc2ba` remediates 219 glitch tokens in
  `tokenizer.json`. Every container, teacher and GGUF must use this same revision.

## GGUF export (M5)

- Unsloth's `save_pretrained_gguf` downloads converter sources from the `unslothai/llama.cpp`
  fork at export time. The sft image pins `UNSLOTH_LLAMA_CPP_CONVERTER_TAG=b13042-mix-589382b`
  (a published release with a source tarball; Gemma 4 support starts at upstream b8637).
  [verified: `unsloth_zoo/llama_cpp.py`, GitHub releases API]
- **M5 TODO:** bake the converter sources and a `llama-quantize` binary into the image (or set
  `UNSLOTH_LLAMA_CPP_SCRIPTS_DIR`), so exports work offline and are reproducible. Not done in
  0.2 because it needs a build that has not been verified on the GB10.
- Gemma 4 conversion skips the audio tower (llama.cpp PR #21309). Ollama support for the
  exported Gemma 4 GGUF is still to be checked.

## OPD with TRL `DistillationTrainer` (M3 design items)

TRL 1.19.0 `DistillationTrainer` is synchronous, takes a PEFT student, and routes each row to a
teacher by its `teacher_id` column when `teacher_model` is a dict (added in TRL v1.19.0, PR
#7215). A `PeftModel` teacher keeps its adapter active. TRL only checks that teacher and
student `vocab_size` match, so our same-tokenizer rule needs its own check. [verified: source]

Gaps against `docs/specs/specification.md`. **Superseded by ADR-012:** training moves to ms-swift, which has privileged-context OPSD and self-teacher modes. Kept for history. Spike: `docs/runbooks/ms-swift-spike.md`.

1. **Per-token KL clip (`kl_clip_per_token`)** is not supported. `_chunked_divergence_loss`
   computes `per_token_divergence` before summing it, which is where a clamp belongs. That
   needs a `DistillationTrainer` subclass (not a monkeypatch).
2. **`hidden_system_prompt` for the voice teacher** is not supported. Every teacher scores the
   student's own `input_ids`. Privileged-context distillation exists only in `GOLDTrainer`
   (TRL v1.18). Options: a subclass that re-tokenises the teacher prompt and aligns the
   completion tokens, or drop the feature.
3. **Multiple teachers are rejected for VLM processors.** TRL treats the model as a VLM when
   `processing_class` is a processor, and both Gemma 4 E4B and Qwen3.5 ship as VLM-style
   checkpoints. Workaround [to verify]: pass an `AutoTokenizer` and load with
   `AutoModelForCausalLM`. Qwen3.5 then loads text-only (`Qwen3_5ForCausalLM`); Gemma 4 still
   loads `Gemma4ForConditionalGeneration` with its vision and audio towers in memory.

Memory: each teacher is a separate copy of the base weights (about 8B parameters each for
E4B). Measure peaks in the smoke test before the first full run.

## Smoke test peaks (2026-12-08)

`pytest -m smoke` runs inside each image through `cxv queue` (the images set `CXV_IMAGE`).
Tiny models only (`trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` at its pinned revision,
random Gemma 4 text config), so these are floors, not training budgets. CUDA peak, GB.

| Image (id) | Test | max allocated | max reserved |
|---|---|---|---|
| sft `4aac10e31c53` | FLA gated delta rule | 0.282 | 0.295 |
| sft | Gemma 4 tiny logits parity | 0.067 | 0.084 |
| sft | Unsloth LoRA + SFTTrainer, 3 steps | 0.123 | 0.141 |
| opd `e6fd326fbb98` | FLA gated delta rule | 0.282 | 0.283 |
| opd | Gemma 4 tiny logits parity | 0.036 | 0.037 |
| opd | two-teacher DistillationTrainer, 3 steps | 0.095 | 0.104 |

Host MemAvailable stays near 106-110 GB. Notes: trl 1.15.0 (sft) already contains
`trl.trainer.distillation_trainer` and unsloth imports it, so the no-mixing guard compares
the trl version (1.15.0 = sft pin) instead of module names. The tiny SFT losses are flat
(about 11.93) because the model is random; the test checks finiteness only.

## Unverified reports

- Gemma 4 system freeze on DGX Spark at high utilisation (NVIDIA forum topic 366060; could
  not be read). Keep the memory watchdog on.
- Triton crashes and GDN compile errors on DGX Spark (NVIDIA forum topic 380704).

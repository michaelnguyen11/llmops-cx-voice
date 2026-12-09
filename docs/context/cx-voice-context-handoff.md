# CX Voice — Context Handoff for Claude Code

2026-12-08 · Hiep Nguyen (AI Platform) · Source doc: https://claude.ai/artifact/5BuiSwtEkQSUfR9xqqwnKF

## How to use this doc

This doc carries all context from the design conversation (Oct–Dec 2026) into the Claude Code session that rebuilds and continues `llmops-cx-voice`. Read it once, then treat the repo docs as the source of truth: `CLAUDE.md`, ADR-012, ADR-013, `docs/specs/specification.md`, `docs/plans/implementation-plan.md`.

Reading order: project summary and decision log → method and ms-swift research → models and GB10 facts → repo history and working rules → open questions and next steps.

Status words: **Decided** = do not reopen without asking the owner. **Verified** = checked in source or docs. **Open** = needs a measurement or an answer.

## Project summary

CX Voice fine-tunes an open-weight model so Ozzy, OPSWAT's CX chatbot on the OSCAR platform, replies like a skilled human support agent instead of a generic assistant. Built by the AI Platform team (not branded "VibeVault"), runs entirely on one Dell Pro Max GB10, uses ms-swift for all model work.

| Item | Value |
| --- | --- |
| Owner | Hiep Nguyen, AI Platform team (Enterprise Platform & Intelligence), OPSWAT |
| Product goal | Human-like CX replies, never claiming to be human; no loss in correctness, policy or tool calling |
| Business goal | Keep customer data in-house; reduce reliance on hosted Anthropic/OpenAI models for customer-data processing |
| Source data (later) | ~2 years of CX agent–customer chat history from ODM (OPSWAT Master Data), owned by the Data team; AI Platform builds the dataset pipeline from ODM |
| Hardware | Dell Pro Max GB10: ARM64 (Grace), one Blackwell GPU (sm_121), 128 GB unified memory. No Azure |
| Experiment model | Qwen/Qwen3.5-4B |
| Target model | Qwen/Qwen4-35B-A3B (MoE, 35B total, ~3B active) |
| Method | SFT voice LoRA, then on-policy self-distillation (OPSD) |
| Stack | ms-swift (train, export, serve) · HF Hub (data, models) · self-hosted MLflow 3 (runs, registry, traces) · NGC vLLM container · Claude (L2 judge, scorer) |
| Repo | `michaelnguyen11/llmops-cx-voice` (public); GB10 clone at `/home/user/Desktop/workspace/llmops-cx-voice` |
| Phase | Phase −1: public-data dry run of the full loop. Next milestone MR: clean up and rebuild the repo around ms-swift |
| Decision model | Separate track (OpenAI Decisions API baseline first); not in this repo |

## Decision log (newest first; reversed choices kept so nobody re-proposes them)

| Date | Decision | Reason | Replaces |
| --- | --- | --- | --- |
| 2026-12-08 | **ms-swift-native repo** (ADR-013): repo keeps data, gates, lineage, GPU ops, UAT; ms-swift does training, export, serving, benchmarks | ms-swift "has all I need"; less custom code | Custom `cxv train` logic, typed training configs |
| 2026-12-08 | **Serving via `swift deploy` (vLLM)** as Compose service `cx-voice-serve` | Same image as training; vLLM supports Qwen4 MoE; GGUF of Qwen4 unproven | Ollama + GGUF Q8_0 |
| 2026-12-08 | **Drop the custom TRL trainer**; follow ms-swift, extend only via `--external_plugins` | Owner: "follow the ms-swift" | TRL `DistillationTrainer` subclass (prototyped, 10 tests, removed) |
| 2026-12-08 | **ms-swift for SFT and OPSD** (ADR-012), pinned to main `93e0f54` | Built-in OPSD, self-teacher modes, Qwen4 support | Unsloth SFT + TRL OPD (ADR-002, ADR-008) |
| 2026-12-08 | **Target Qwen4-35B-A3B; Qwen3.5-4B experimental only** | Owner's production target | 4B as product, 27–35B later |
| 2026-12-08 | **Self-teacher (OPSD) for the target** | No other open model shares Qwen4's tokenizer; a second 35B copy does not fit | Separate larger teacher |
| 2026-12-08 | **Gemma 4 E4B dropped from Phase −1** | VLM-processor issues with multi-teacher; one model family | Two tracks (Qwen3.5-4B + Gemma 4 E4B) |
| 2026-12-08 | **Claude as L2 judge and data scorer** (not OPD teacher) | Owner wants Claude used as much as possible; OPD teachers need token logprobs and the same tokenizer | Local Ollama judge |
| 2026-12-07 | **Self-hosted MLflow 3** (ADR-009) | Owner preference; own hardware | Weights & Biases (ADR-004) |
| 2026-12 | **Repo based on open source, not from scratch** | Owner | First hand-written setup |
| 2026-12 | **Names: repo `llmops-cx-voice`, project "CX Voice", team "AI Platform"** | Owner | "VibeVault" branding |
| 2026-12 | **HF Hub** for datasets and models (tags `vN`, `vK`) | Versioned, private, no server | Azure Blob / AML |
| 2026-12 | **GB10 only, no Azure** | Owner | Azure AML / Foundry |
| 2026-11 | **Phase −1 public-data dry run** before exporting real ODM data | De-risk the loop | Start with real data |
| 2026-11 | **On-policy distillation, not SFT→DPO** | Dense per-token signal, less capability loss; proven by public human-like chat models | SFT→DPO |
| 2026-11 | **Start from proven open source; 3–4B first, then scale** | Owner | Design from an idea |

Also fixed: Claude Code builds the repo with subagents routed by complexity (Opus: architect, ml-engineer; Sonnet: implementer, verifier; Haiku: test-writer, chore), never one model for everything.

## Method research

Recipe: SFT learns the voice, then on-policy self-distillation makes the model write that way on its own replies. It follows public human-like chat work (Kristian Vybiral's Qwen3.8-27B-Humanlike-Chat) and the community preference for on-policy distillation over DPO.

**Why OPD, not SFT→DPO.** DPO gives a sequence-level signal from fixed pairs; models drift back to assistant style and lose capability. OPD trains on the student's own samples with a dense per-token teacher signal: reverse KL (`beta = 1`, `lmbda = 1` in ms-swift), the Thinking Machines on-policy distillation setting.

**Teacher rule (hard).** The teacher scores the student's exact tokens, so it must share the student's tokenizer and expose per-token logprobs.
- Qwen3.5 sizes share a 248,320-token vocabulary: any Qwen3.5 model can teach Qwen3.5-4B.
- Qwen4 ships its own tokenizer/processor (remote code, tiktoken); no other open model is known to share it.
- Claude (or any closed API) cannot be the OPD teacher.

**OPSD (arXiv 2601.18734).** The teacher is the same model reading privileged context the student never sees; teacher sequence = `[teacher view][student completion]`. For CX Voice the privileged context = hidden persona + example agent replies. Reference code: `siyan-zhao/OPSD` (clamps per-token JSD with `jsd_token_clip`).

**Multi-teacher routing (MOPD).** `teacher_id`: `voice` rows (chat turns) learn the voice; `base` rows (tools, policy, instructions) anchor to the stock model so facts and tool calls do not drift.

**Per-token KL clip.** Style tokens can show 6–15× higher divergence and dominate the gradient. ms-swift has no clip flag: measure first, add via plugin only if needed.

**Where Claude fits.** L2 judge (different family from Qwen, avoids self-preference) and calibration partner; scorer/filter for training turns; author of the hidden persona and rubrics; engineering via Claude Code. Real agent replies stay the training targets; judge outputs are scores, never training targets. Check Anthropic's commercial terms before using Claude on real customer data.

**Considered:** LessThanThree's Qwen3.8-27B-Humanlike-Chat as a ready-made voice teacher (only if tokenizer and licence fit). Does not fit the Qwen4 target.

## ms-swift research (verified at commit `93e0f54f4866bc09569d69e2901989f675ffce25`, main, 4.7.0.dev0)

Latest release tag seen: v4.6.2 (may not include Qwen4), so pin the commit.

| Need | ms-swift | Where verified |
| --- | --- | --- |
| SFT | `swift sft <args.yaml>`; `loss_scale: last_round` trains only the last assistant turn | `swift/loss_scale/base.py` |
| OPSD | `swift rlhf --rlhf_type gkd` + column `teacher_prompt` (**string** replacing the last user message for the teacher only) | `swift/rl_core/data.py::build_teacher_view`; `examples/train/rlhf/opsd/opsd.sh`, `opsd_plugin.py` |
| Teacher modes | No `teacher_model` = **dynamic** self-teacher (current weights). `teacher_model` = `model` + LoRA, no `teacher_adapters` = **fixed** self-teacher (base via `disable_adapter()`, no extra copy). `teacher_adapters` = separate frozen copy | `swift/arguments/rlhf_args.py`; `gkd_trainer.py:175` |
| Multi-teacher | `teacher_model_server` JSON `[{url, tags}]` + `teacher_tag_key`; needs `gkd_logits_topk` (e.g. 64), servers `max_logprobs` ≥ k | distillation docs; `rlhf_args.py:763` |
| OPD-RL | `--rlhf_type grpo` + teacher; `teacher_kl_coef` | distillation docs |
| Rollouts | `use_vllm: true`, `vllm_mode: colocate`, `vllm_gpu_memory_utilization`, `sleep_level` | `opsd.sh` |
| Start OPSD from SFT | `adapters: [<voice LoRA>]` loads adapter weights (no optimizer state) | `base_args.py` |
| Config files | Any command takes a YAML/JSON args file (`ENV:` block allowed) | `swift/cli/main.py::parse_yaml_args` |
| Hugging Face | `use_hf: true` required (default ModelScope); `hub_token` | `base_args.py:151` |
| Export | `swift export --merge_lora`, `quant_method`, `push_to_hub`, `hub_model_id`, `hub_private_repo`, `to_ollama` (Modelfile only) | `swift/arguments/export_args.py` |
| Serving | `swift deploy --infer_backend vllm` (OpenAI-compatible) | `swift/cli/deploy.py` |
| Eval | `swift eval` (EvalScope) | `eval_args.py` |
| Qwen4 | `qwen4_moe` template; `examples/models/qwen4_moe/{fsdp2_sft.sh,megatron_sft.sh}` | `swift/template/templates/qwen4_moe.py` |
| Tracking | `report_to` → HF TrainingArguments (mlflow supported) | `sft_args.py` |

Gaps (open):
- No per-token KL clip (`gkd_loss.py` sums JSD) → plugin only if measured spikes justify it.
- Dynamic mode gives no signal on rows without `teacher_prompt` → tool/policy anchoring via a fixed-teacher pass on `opsd/base.jsonl` or `sft_alpha`, chosen by measured drift.
- Per-row teacher routing only via servers (second weight copy): fine for 4B, impossible for 35B.
- `requirements/framework.txt` caps `transformers<5.27`.
- Qwen4 PLE (n-gram) table ~20B params, ~38 GiB bf16; FSDP2 example offloads it to host — saves nothing on unified memory. With LoRA it stays frozen.
- arXiv 2606.00755 ran OPSD through swift's GKD framework (evidence the path is used).

## Models and GB10 facts

The 128 GB unified memory is the binding constraint: "offload to host" frees nothing, and an OOM hangs the whole machine.

| Model | Role | Size | Tokenizer | Fit on GB10 |
| --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-4B | Experiment student | ~4.5B; hybrid Gated DeltaNet + attention; VLM-style checkpoint | vocab 248,320 | Easy; two 4B vLLM servers also fit |
| Qwen/Qwen4-35B-A3B | Target student + its own teacher | 35B MoE (256 experts, 8 routed + 1 shared, ~3B active; HF says ~3.8B) + ~20B PLE + 2B MTP ≈ 57B weights, ~114 GB bf16 | own impl, `trust_remote_code=True`, tiktoken | Only FP8/4-bit base + LoRA, one weight copy; measure in M7 |
| Qwen3.5-27B / 35B-A3B, Qwen3.8-27B | Considered 4B teachers | ~54 / ~70 GB bf16 | Qwen3.5 vocab (3.8: verify) | Fit; not needed with OPSD |

Qwen4-35B-A3B: released 2026-12-03/04, Apache-2.0, 1M context, day-0 support in transformers, vLLM, SGLang, llama.cpp, MLX; architecture previewed as Qwen3.8-Flash-Next.

GB10 runtime facts:
- NGC 26.09 (CUDA 13.4.1). Swift image base: `nvcr.io/nvidia/vllm:26.09-py3` (NVIDIA vLLM build for DGX Spark/GB10, arm64). Don't move to NGC 26.10+ without checking.
- Never let pip replace NVIDIA's torch/vLLM (Dockerfile freezes them as constraints). Upstream vLLM wheels hit OOM and `libcudart.so.13` issues on Spark.
- vLLM on unified memory can OOM at start-up: drop caches first, keep `gpu_memory_utilization` well below 1.0.
- NGC 26.09 `TORCH_CUDA_ARCH_LIST=8.0 8.6 9.0 10.0 11.0 12.0+PTX` (no explicit sm_121); install script asserts capability (12, 1).
- `attn_impl: sdpa`; don't assume flash-attn on aarch64.
- Watchdog floor `CXV_MEM_FLOOR_GB=18`; containers capped with `--memory` (`CXV_JOB_MEM_LIMIT_GB`, default 100).

## Target architecture (ADR-013)

```mermaid
flowchart LR
    subgraph repo["This repo (cxv, host)"]
        D[Data: cxv data → JSONL vN]
        G[Gates: L1, L2 Claude, L3 → candidate]
        U[UAT app: review, edit, feedback]
    end
    subgraph swift["ms-swift (swift image, via cxv queue)"]
        S[SFT: swift sft → voice LoRA]
        O[OPSD: swift rlhf gkd + persona]
        E[Export: merge LoRA, push vK]
        V[Serve: swift deploy, vLLM]
    end
    D -->|approved vN| S --> O -->|checkpoint| G -->|pass| E --> V -->|alias uat| U
    U -->|feedback → next vN| D
```

Shared: HF Hub (data vN, models vK) · MLflow (runs, aliases, traces) · Claude API (judge, scorer) · GPU jobs via `cxv queue`.

| Keep (repo) | Replace with ms-swift | Remove |
| --- | --- | --- |
| `cxv data` build/approve → ms-swift JSONL on the Hub | `swift sft`, `swift rlhf --rlhf_type gkd` from `configs/swift/*.yaml` | Unsloth, TRL, `docker/{base,sft,opd}`, `sft`/`opd` extras |
| `cxv eval` (L1, L2, calibrate), `cxv gate` | `swift export` (merge, push) | GGUF export, `Modelfile.j2` |
| `cxv train run`: approved-data check, key injection, MLflow parent run, adapter push | `swift deploy` as `cx-voice-serve` | `deploy/ollama/`, Ollama in the queue |
| `cxv publish`, `cxv serve` (aliases, model card, serve restart) | `swift eval` for IFEval/benchmarks | Training config models in `config.py` |
| UAT app, feedback export; MLflow server; queue + watchdog; one `swift` image | | Gemma 4 configs |

Recipe: `swift sft` (LoRA, `loss_scale: last_round`) → `swift rlhf --rlhf_type gkd` (`lmbda 1`, `beta 1`), student LoRA starts from the voice LoRA, dynamic self-teacher reads `teacher_prompt`. Anchor pass (fixed self-teacher on base rows, or `sft_alpha`) only if tool/policy drift shows. Qwen4-35B-A3B: same configs, FP8/4-bit base, FSDP2 or Megatron per ms-swift `qwen4_moe` examples.

## Datasets and data contracts

| Source | Role | Location | Licence | Use |
| --- | --- | --- | --- | --- |
| ABCD (ASAPP) | voice | github.com/asappresearch/abcd | see repo | Main voice source, weight 1.0 |
| Customer Support on Twitter | voice | HF `TNE-AI/customer-support-on-twitter-conversation` | CC-BY-NC-SA-4.0 | Short agent replies, weight 0.5; strip handles, sign-offs, URLs, promos |
| Ubuntu Dialogue | voice | HF `ubuntu_dialogs_corpus` | see card | Tech-support style, weight 0.2 |
| xLAM function calling 60k | base | HF `Salesforce/xlam-function-calling-60k` | CC-BY-4.0 | Tool-call anchoring; tool-validity eval |
| Bitext customer support | negative | HF `bitext/Bitext-customer-support-llm-chatbot-training-dataset` | CDLA-Sharing-1.0 | Templated bot slop; never training targets |

Pipeline (`cxv data build`): load → clean (min 2 agent turns) → Presidio redaction with surrogates → de-macro (template match + MinHash 0.85) → score agent turns (Claude, min 0.6) → format → split by conversation (dev 5%, eval 5%, seed 42) → push `<hf-org>/cx-voice-data` tag `vN` + dataset card → `cxv data approve vN`. Models trained on non-commercial data are internal-only.

| File | Row | Key fields |
| --- | --- | --- |
| `sft/{train,dev}.jsonl` | SFT | `messages` ending with the target `assistant` turn; `id`, `source`, `license`, `score`; loss `last_round` |
| `opsd/voice.jsonl` | OPSD voice | `messages` ending with a customer turn; `teacher_prompt` (str: hidden persona + exemplars + the customer turn, built by `train/privileged.py::build_teacher_prompt`); `teacher_id: voice` |
| `opsd/base.jsonl` | OPSD anchor | `messages`; `tools` (xLAM); no `teacher_prompt`; `teacher_id: base` |
| `eval/eval-vE.jsonl` | Eval (frozen) | `context`, `reference`, `kind` (voice, tool, policy, slop_negative), `expected_tool_call` |
| feedback | UAT | `trace_id`, `model_version`, `mode`, `decision`, `flags`, `reviewer` |

OPSD prompt mix: voice 0.7, base 0.3. Resources: `resources/persona.md`, `slop_phrases.txt`, `judge_rubric.md`, `pii_canaries.txt`.

## Repo history and current state

Main = PRs #1–#5 (merged by another Claude Code session) + a two-commit patch to apply: `cx-voice-ms-swift-rebuild.patch` at the repo root.

| Date | Item | Content | State |
| --- | --- | --- | --- |
| 2026-12-08 | Patch commit 2 `docs: rewrite for ms-swift-native repo (ADR-013)` | README, CLAUDE.md, vision, PRD, architecture, spec, plan (MR + M7), workstreams, ADR-013, indexes, agent guidance | Verified to apply on PRs 1–5 |
| 2026-12-08 | Patch commit 1 `contract: OPSD teacher_prompt + ms-swift for SFT and OPD (ADR-012)` | `OPDPrompt.teacher_prompt: str`, `TeacherConfig.shares_weights_with`, `train/privileged.py`, `docker/swift.Dockerfile`, `scripts/gb10/install-ms-swift.sh`, ADR-012, `ms-swift-spike.md`; golden `config_hash` 5735eece37e5 → 3a9e3324c168 | 209 tests pass, ruff + mypy clean |
| 2026-12-07 | PR #4 | Queue, watchdog, GPU launcher (labels, `--memory`, env allowlist, digest), Ollama compose, ADR-011 | Ollama parts removed in MR |
| 2026-12-07 | PR #5 | NGC 26.09 base, pins (trl 1.19.0/1.15.0, unsloth 2026.12.4, transformers 5.17.0, peft 0.22.0), `gb10-notes.md`, smoke tests | Unsloth/TRL parts removed in MR |
| 2026-12-07 | PR #3 | Typed configs, `${VAR}` expansion, resolved-config logging, ADR-010 | Training config models removed in MR |
| 2026-12-07 | PR #2 | MLflow 3.18 + PostgreSQL 19 compose, basic auth, backup; `common/{tracking,hub,lineage,env}.py`; ADR-009 | Kept |
| 2026-12-07 | PR #1 | Lint fixes | Kept |
| 2026-12 | Initial setup | README, CLAUDE.md, docs, configs, resources, src skeleton, tests, `.claude/agents`, CI, Makefile, pre-commit | Owner committed |

Other artifacts: Claude Doc "AI Platform LLMOps on GB10 — Human-like CX Model (Ozzy)" (`faf9d716-518b-451f-8493-426f87247212`) = first architecture write-up (superseded on stack; still useful rationale). Claude Doc "aip-ozzy-voice" is unwanted (owner deletes). Claude in claude.ai has no push access; the GB10 Claude Code session does.

## Working rules for the Claude Code session

- **Use ms-swift, don't rebuild it.** No trainer, loss, export or serving code; extend only through `--external_plugins`, and ask first.
- **ms-swift only in the `swift` image.** Host `cxv` never imports `swift`, `vllm`, `trl`, `unsloth`. Every ms-swift config sets `use_hf: true`.
- **Contracts** (`common/schemas.py`, `common/config.py`) change only in a `contract:` PR that also updates the spec.
- **No data or weights in git**; no `.env`/secrets committed; never print tokens.
- **One GPU, one job** via `cxv queue`; the queue stops `cx-voice-serve` first; keep the watchdog on.
- **Gates are code**; aliases only via `cxv gate` / `cxv serve`. Thinking off everywhere. The model never claims to be human.
- **Subagent routing**: Opus (architect, ml-engineer), Sonnet (implementer, verifier), Haiku (test-writer, chore); escalate after two failures.
- **Verify before relying**: cite the ms-swift source file at the pinned commit for every option used.
- **Ask the owner before**: contract changes, bumping ms-swift commit or NGC base, creating HF/MLflow resources, GPU jobs > 2 h, deleting anything outside the task inventory.
- **Owner preferences**: concise, direct, ready-to-use outputs; minimal back-and-forth; proven open source over custom code; small PRs with task IDs, Conventional Commits, branches `ws/<letter>-<topic>/<task-id>`.

## Open questions, risks and next steps

Next: milestone MR — apply the patch, clean up and rebuild (R.1–R.9), run `scripts/gb10/install-ms-swift.sh`.

- [ ] MR: apply patch; remove Unsloth, TRL, Ollama, GGUF; contract PR; `configs/swift/*.yaml`; `cx-voice-serve`; launcher; Makefile; runbooks
- [ ] R.8 (GB10): build + verify swift image; pin NGC vLLM digest; 10-step `swift sft` smoke on Qwen3.5-0.8B via the queue, visible in MLflow
- [ ] M1 dataset `cx-voice-data:v1`; M4 evaluation in parallel
- [ ] M2 SFT, M3 OPSD on Qwen3.5-4B; M5 export and serve; M6 UAT
- [ ] M7 Qwen4-35B-A3B readiness: FP8/4-bit + LoRA load, 5 OPSD steps, peak memory

| Open question | How it gets answered |
| --- | --- |
| Does NGC 26.09 transformers/vLLM know `qwen4_moe`? | Install script; else newer NGC vLLM or transformers upgrade within ms-swift cap (<5.27) |
| ms-swift Hub dataset path syntax for a file at a tag | M2 task 2.1, check source |
| Does `adapters` resume the voice LoRA (not stack a new one) in `swift rlhf`? | M3 task 3.1, source + logs |
| Tool/policy drift under dynamic OPSD | L1 tool/policy checks; anchor pass or `sft_alpha` (3.2) |
| Do style tokens dominate divergence? | Per-token histogram (3.3); plugin clip only if yes |
| Does Qwen4-35B-A3B fit with rollouts? | M7 measurement |
| May real CX data go to the HF Hub and the Claude API? | Owner / legal; fallback local judge via `swift deploy` |
| Languages in real CX chats; do transcripts log KB/CRM lookups? | Data team (ODM) |
| Who from CX joins L3 review, how many hours? | CX lead |

Risks: ms-swift main moves fast (pin + smoke on every bump); Qwen4 is days old on the stack; unified-memory OOM hangs the box (watchdog, memory caps, serve stopped during jobs); public data is noisy (ABCD first).

## Sources

- ms-swift: https://github.com/modelscope/ms-swift (commit `93e0f54`: `swift/rl_core/data.py`, `swift/arguments/rlhf_args.py`, `swift/arguments/export_args.py`, `swift/loss_scale/base.py`, `swift/cli/main.py`, `examples/train/rlhf/opsd/`, `examples/train/rlhf/gkd/teacher_server.sh`, `examples/models/qwen4_moe/`)
- ms-swift distillation docs: https://swift.readthedocs.io/en/latest/Instruction/Distillation.html · GKD: https://swift.readthedocs.io/en/v4.4/Instruction/GKD.html
- OPSD: https://arxiv.org/abs/2601.18734 (code: siyan-zhao/OPSD) · OPSD via swift GKD: https://arxiv.org/pdf/2606.00755
- Thinking Machines, on-policy distillation: https://thinkingmachines.ai/blog/on-policy-distillation/
- Qwen4-35B-A3B on vLLM: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b · recipe: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B · release notes: https://braindetox.kr/en/posts/qwen4_on_device_release_2026.html
- Transformers Qwen3.5 docs: https://huggingface.co/docs/transformers/model_doc/qwen3_5
- NVIDIA vLLM 26.09: https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-26-09.html · NGC: https://catalog.ngc.nvidia.com/orgs/nvidia/-/containers/vllm/26.09-py3 · DGX Spark vLLM: https://build.nvidia.com/spark/vllm
- Repo docs after the patch: `CLAUDE.md`, ADR-009…013, `docs/specs/specification.md`, `docs/plans/implementation-plan.md`, `docs/runbooks/ms-swift-spike.md`

# Grounded voice training (task G.6, ADR-018)

Two ms-swift configs train the grounded voice model next to the plain voice baseline. Both are
copies of the plain configs; every change carries a `G.6:` comment with its reason and the
ms-swift line it relies on (commit `93e0f54`).

| Config | Command | Data (dataset `vN`) | Changes from the plain config |
|---|---|---|---|
| `configs/swift/sft-qwen35-4b-grounded.yaml` | `swift sft` | `grounded/sft/train.jsonl`, `grounded/sft/dev.jsonl` | `max_length` 4096 → 3072 |
| `configs/swift/opsd-qwen35-4b-grounded.yaml` | `swift rlhf --rlhf_type gkd` | `grounded/opsd/voice.jsonl`; `--adapter` = the grounded SFT LoRA | `max_length` 4096 → 3072, `max_completion_length` 256 → 128, `vllm_gpu_memory_utilization` 0.5 → 0.25, new `vllm_max_model_len: 3072` |

Everything else is unchanged and fixed by the owner: LoRA r64/α128 on all linear layers,
`loss_scale: last_round` (SFT), `use_hf: true`, `enable_thinking: false`, the GB10 Conv3d plugin,
and OPSD as GKD with `lmbda: 1`, `beta: 1`, `sft_alpha: 0` and the dynamic self-teacher (no
`teacher_model`): the student's own weights read `teacher_prompt`.

> **The RAG layout is PROVISIONAL** (`provisional-last-user-v0`, spec §2.7). A layout change
> renders the rows again (new `vN`) and needs a retrain with these configs; the numbers below then
> need measuring again.

## How to run

GPU work goes through the queue, one job at a time, with the watchdog on. Runs over 2 hours need
the owner's approval first (CLAUDE.md); see the estimates below.

**With `cxv train run` (task 2.1, not implemented yet).** Planned shape:

```bash
uv run cxv train run configs/swift/sft-qwen35-4b-grounded.yaml  --data vN
uv run cxv train run configs/swift/opsd-qwen35-4b-grounded.yaml --data vN --adapter <grounded SFT adapter ref>
```

Spec §3.3 lists the plain files (`sft/train.jsonl`, `opsd/voice.jsonl`, ...). Task 2.1 must
inject the `grounded/...` files for these two configs, and must leave `val_dataset` out when
`grounded/sft/dev.jsonl` is empty (today G.3 labels train turns only, so the dev file is empty
until dev turns are labelled).

**Until then**, by hand through the queue (as in `ms-swift-spike.md`). `swift <cmd> <file.yaml>`
expands the YAML into flags placed before the ones that follow, so later flags win (`swift/cli/main.py:38-71`). Copy the dataset files
under `$CXV_RUNS_DIR` (mounted at the same path in the job container):

```bash
RUN=grounded-sft-$(date -u +%Y%m%dT%H%M%SZ); OUT=$CXV_RUNS_DIR/$RUN; D=$OUT/inputs/data
uv run cxv queue submit --image swift -- \
  swift sft configs/swift/sft-qwen35-4b-grounded.yaml \
  --dataset $D/grounded/sft/train.jsonl --val_dataset $D/grounded/sft/dev.jsonl \
  --output_dir $OUT --add_version false --run_name $RUN

RUN=grounded-opsd-$(date -u +%Y%m%dT%H%M%SZ); OUT=$CXV_RUNS_DIR/$RUN
uv run cxv queue submit --image swift -- \
  swift rlhf configs/swift/opsd-qwen35-4b-grounded.yaml \
  --dataset $D/grounded/opsd/voice.jsonl --adapters <grounded SFT checkpoint dir> \
  --output_dir $OUT --add_version false --run_name $RUN
```

Drop `--val_dataset` when the dev file is empty. Record the queue's `host.mem_peak_delta_gb`
and the per-step time of the first run in `gb10-notes.md`, and replace the estimates below.

## Token lengths (measured 2026-12-09)

Qwen/Qwen3.5-4B tokenizer at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (tokenizer files only),
`apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`, so the student
system message, the role markers and the empty `<think>\n\n</think>\n\n` prefix are counted. A
target adds its tokens plus `<|im_end|>\n` (2). Rows rendered with `cx_voice.common.rag_prompt`;
teacher views with `build_teacher_prompt(messages, resources/persona.md)`, replacing the last user
message as ms-swift does.

**Grounded sample (approximation).** 1,000 seeded MultiDoc2Dial train agent turns (customer
message right before, at least one indexed gold section) with local BM25 retrieval at `top_k: 3`
(G.2). Labels are not used: supports = the gold sections; distractors = 1–2 retrieved non-gold
chunks (topped up with chunks from other documents when retrieval had none); one ` [n]` marker per
support. `not_covered` shape on the same turns: 1–3 non-gold chunks and a fixed real hold text.
G.4 picks supports and distractors from Claude's labels, which changes which chunks are shown but
not materially how long they are. G.4's drop rules (target over 1,000 characters, docs over 12,000,
URL in the target) applied (8 dropped). The same procedure over the whole pool (24,475 turns)
checks the tail. The 281 real G.4 rows (`reports/data/grounded-pilot-sample.md`, 170 grounded /
54 not_covered / 57 small_talk) check the approximation: their p99 is within 3%.

| View | Sample | n | p50 | p90 | p99 | max |
|---|---|---|---|---|---|---|
| SFT row, grounded (prompt + target) | 1k approx | 992 | 320 | 509 | 711 | 1,130 |
| SFT row, grounded, 2 extra markers | 1k approx | 992 | 326 | 515 | 717 | 1,136 |
| SFT row, not_covered shape | 1k approx | 992 | 263 | 445 | 593 | 985 |
| SFT row, grounded | whole pool | 24,475 | 316 | 515 | 713 | 1,535 |
| SFT row, all variants | G.4 rows | 281 | 331 | 526 | 701 | 1,377 |
| SFT row, grounded | G.4 rows | 170 | 360 | 570 | 731 | 1,377 |
| SFT row, small_talk | G.4 rows | 57 | 255 | 350 | 454 | 480 |
| OPSD student prompt, grounded | 1k approx | 992 | 290 | 476 | 669 | 1,105 |
| OPSD student prompt, grounded | whole pool | 24,475 | 289 | 483 | 676 | 1,521 |
| OPSD student prompt, all variants | G.4 rows | 281 | 311 | 509 | 680 | 1,322 |
| Teacher view (persona + docs + customer), grounded | 1k approx | 992 | 399 | 585 | 778 | 1,214 |
| Teacher view, not_covered shape | 1k approx | 992 | 359 | 541 | 689 | 1,081 |
| Teacher view, grounded | whole pool | 24,475 | 398 | 592 | 785 | 1,630 |
| Teacher view, all variants | G.4 rows | 281 | 402 | 600 | 771 | 1,413 |
| Target with markers, grounded | whole pool | 24,475 | 24 | 47 | 73 | 225 |
| Target, all variants | G.4 rows | 281 | 17 | 44 | 70 | 110 |
| Documents block (last user message) | whole pool | 24,475 | 127 | 233 | 399 | 1,099 |
| Plain SFT row | 1k of the unscored plain build | 1,000 | 159 | 317 | 501 | 745 |
| Plain target | same | 1,000 | 18 | 36 | 65 | 242 |
| Plain OPSD prompt | 1k of `opsd/voice.jsonl` | 1,000 | 118 | 306 | 518 | 1,923 |
| Plain teacher view | same | 1,000 | 209 | 397 | 609 | 2,014 |

Chunks shown per grounded row: 2–4 in the approximation (mean 2.3); G.4 shows 2–5 (72% two).
All MultiDoc2Dial agent replies with two markers: 0.07% are over 128 tokens, 0.004% over 256.
Plain OPSD prompts by source (whole file, 48,838 rows): ABCD max 860, Ubuntu max 1,080, Twitter
max 2,266 (teacher view 2,357).

**Chosen.**

- `max_length: 3072` (both configs). The teacher view plus the completion must fit, because the
  teacher view is encoded with truncation `raise` and is not resampled
  (`swift/rlhf_trainers/gkd_helpers.py:46`); an over-long one stops the run. Whole-pool max
  1,630 + 128 = 1,758. ABCD-native `not_covered` rows put MultiDoc2Dial chunks on ABCD histories
  (max 860), estimated up to ~2k. 3072 covers that with ~1k margin; 2048 would not. 8192 is not
  needed. Batches pad to their longest row, so the value is a ceiling, not a per-step cost.
- `max_completion_length: 128` (OPSD): p99 of grounded targets with markers is 73–78; 128 covers
  all but 0.07%. Rollouts stop at EOS, so this only cuts runaway replies and halves the worst-case
  rollout and KL tensors against 256.
- `vllm_max_model_len: 3072`: the default (None) lets vLLM use the model's 262,144 tokens.
  Equal to `max_length`, ms-swift caps each rollout at `max_model_len - prompt` tokens
  (`swift/infer_engine/infer_engine.py:245-256`), so the student sequence always fits the trainer.

## Memory (OPSD colocate on the GB10)

Arithmetic in `gb10-notes.md` ("Grounded OPSD memory plan"). Summary: `vllm_gpu_memory_utilization:
0.25` reserves 30.4 GiB for vLLM, about 8 times what one rollout needs. Expected job peak is
~44 GiB in the rollout phase and ~31 GiB in the training phase, against ~74 GiB at 0.5.
`per_device_train_batch_size: 4` and `gradient_accumulation_steps: 4` are unchanged (effective
batch 16). Grounded SFT at worst-case length (4 × 3072) is ~48 GiB, realistic ~25 GiB.

## Expected rows

- **Grounded, as G.4 stands: ~3.6k train rows.** `plan_counts` takes the largest N that fills
  60/20/20, and `small_talk` binds: the train split has 715 small-talk pairs (G.4 report: 57 kept +
  658 trimmed), and MultiDoc2Dial small talk needs no label, so labelling all ~26.5k train turns
  does not grow it. N ≤ 715 / 0.2 = 3,575: ~2.1k grounded, ~0.7k not_covered, ~0.7k small_talk.
  **That is a grounded share of ~0.08, under `min_grounded_share: 0.2`, so a full build refuses**
  (open risk for G.4 / the owner).
- **Grounded, if small talk does not bind: ~25k rows.** 170 of 300 labelled turns became grounded
  rows (57%), so ~15k grounded rows from 26.5k turns, and N ≈ 15k / 0.6.
- **Plain SFT: ~38k rows** (`configs/data/phase-minus-1.yaml`: 75k turns sent to scoring, ~38k
  expected to pass `min_score`).
- **OPSD** stops at `max_steps: 500` × 16 prompts = 8,000 prompts in both runs (2.2 passes over a
  3.6k-row grounded prompt file).

## Time estimates (before any GPU run)

No 4B throughput has been measured on the GB10 yet; the R.8 smoke (0.8B, 10 steps) is too short to
use. So these are derived, not measured:

- Compute per token: 4.2B matrix parameters (LM layers 3.57B + tied `lm_head` 0.64B) × 6 FLOPs for
  LoRA with gradient checkpointing (forward 2, recompute 2, activation gradients 2; no gradients for
  the frozen weights). Teacher: forward only, × 2.
- Peak bf16 213 TFLOPS: a third-party `mmapeak` run on a DGX Spark (same GB10 chip; NVIDIA
  developer forum, topic 351993), not an NVIDIA spec and not measured here. MFU 15–35%
  (32–75 TFLOPS), plus 0.10–0.25 s fixed cost per micro-batch and 3–6 min start-up.
- Padding: batches of 4 padded to their longest row, simulated from the measured lengths.
- SFT eval: every 200 optimizer steps on dev (`eval_steps` = `save_steps`,
  `swift/arguments/sft_args.py:419-428`), dev = 5% of the rows.
- OPSD per optimizer step: one rollout of 16 prompts (`steps_per_generation` defaults to
  `gradient_accumulation_steps`, `swift/rlhf_trainers/args_mixin.py:205-207`). Generation 3–5 s
  (decode is bandwidth-bound: 9.3 GB of weights / 273 GB/s ≈ 34 ms per token step for the whole
  batch, up to 128 steps, plus prefill); weight sync and vLLM wake/sleep 3–8 s (assumed); then
  4 micro-batches of student forward/backward and teacher forward.

| Run | Work | Tokens per micro-batch (padded) | Estimate |
|---|---|---|---|
| Plain SFT | 38k rows × 2 epochs = 19,000 micro-batches (4,750 steps) | 1,182 | 3.3–7.7 h |
| Grounded SFT, as G.4 stands | 3.6k rows × 2 epochs = 1,800 micro-batches (450 steps) | 2,029 | 0.5–1.0 h |
| Grounded SFT, if small talk does not bind | 25k rows × 2 epochs = 12,500 micro-batches (3,125 steps) | 2,021 | 3.1–7.4 h |
| Plain OPSD | 500 steps × 16 prompts | student 1,545–1,662, teacher 1,923–2,019 | 1.3–3.1 h (rollout + sync 0.8–1.8 h) |
| Grounded OPSD | 500 steps × 16 prompts | student 2,325–2,438, teacher 2,686–2,799 | 1.5–3.5 h (rollout + sync 0.8–1.8 h) |

Grounded rows are about twice as long as plain rows (docs), so per row they cost ~1.7× (padded).
In OPSD, rollout and weight sync weigh about as much as the training, so the gap there is smaller.

## Train/serve gap and other limits

- **k.** Training shows at most `top_k: 3` retrieved chunks plus 1–2 distractors (2–5 chunks,
  docs p99 ~400 tokens). Production rag returns the top 20 chunks of up to 1,024 tokens each
  (~20k tokens), and the agentic mode merges sub-agents, so what the answering model sees is
  unknown (ADR-018 open item). A 20-chunk prompt would not fit `max_length: 3072`; if production
  k is confirmed, it needs a new data build, a new `max_length` and a new memory plan.
- **Layout.** `provisional-last-user-v0` is a placeholder; a model is only valid with the template
  sha256 it was trained on (spec §2.7).
- **Columns.** With `remove_unused_columns: false`, `rag_context`, `retrieval` and `variant`
  (JSON strings) reach the trainer, go to `OnPolicySample.extra` (`swift/rl_core/data.py:158-182`)
  and are left out of `template.encode` (`data.py:184-200`) and of colocate rollout requests
  (`swift/rlhf_trainers/rollout_mixin.py:1635`). `teacher_prompt` replaces the last user message
  for the teacher only (`data.py:85-108`); it holds the persona plus that whole message, docs
  included (all 170 grounded G.4 rows checked).
- **Estimates.** Derived; replace them with the measured step time after the first run.

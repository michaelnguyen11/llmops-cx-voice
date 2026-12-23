# Grounded voice training (task G.6, ADR-018)

Two ms-swift configs train the grounded voice model next to the plain voice baseline. Both are
copies of the plain configs; every change carries a `G.6:` comment with its reason and the
ms-swift line it relies on (commit `93e0f54`).

| Config | Command | Data (dataset `vN`) | Changes from the plain config |
|---|---|---|---|
| `configs/swift/sft-qwen35-4b-grounded.yaml` | `swift sft` | `grounded/sft/train.jsonl`, `grounded/sft/test.jsonl` | `max_length` 4096 → 3072 |
| `configs/swift/opsd-qwen35-4b-grounded.yaml` | `swift rlhf --rlhf_type gkd` | `grounded/opsd/voice.jsonl`; `--adapter` = the grounded SFT LoRA | `max_completion_length` 256 → 128, `vllm_gpu_memory_utilization` 0.5 → 0.25, new `vllm_max_model_len: 4224` (= max_length + max_completion_length, 3.1), new `vllm_limit_mm_per_prompt: '{"image": 0, "video": 0}'` (`max_length` stays 4096) |

Everything else is unchanged and fixed by the owner: LoRA r64/α128 on all linear layers,
`loss_scale: last_round` (SFT), `use_hf: true`, `enable_thinking: false`, the GB10 Conv3d plugin,
and OPSD as GKD with `lmbda: 1`, `beta: 1`, `sft_alpha: 0` and the dynamic self-teacher (no
`teacher_model`): the student's own weights read `teacher_prompt`.

> **The RAG layout is PROVISIONAL** (`provisional-last-user-v2`, spec §2.7; G.8 replaced v0's
> `[n]` chunk numbers with `<document>` blocks and a `URL:` line, G.10 with `<document id="n">`,
> a `link="yes"` marker, no url and a `{{link:n}}` instruction line). A layout change renders the rows
> again (new `vN`) and needs a retrain with these configs; the numbers below were measured on v0
> with `[n]` markers and need measuring again (see the G.8 note below).
>
> **Link targets (G.5).** Grounded targets carry `{{link:n}}` (a URL of the real reply that matches a
> shown chunk, or one mined closing line when the main supporting chunk is linkable, spec §2.2).
> The N6 publish guard is gone. See "Link targets" below for the counts to check.

## How to run

GPU work goes through the queue, one job at a time, with the watchdog on. Runs over 2 hours need
the owner's approval first (CLAUDE.md); see the estimates below.

**With `cxv train run` (task 2.1; see [train-run.md](train-run.md)).**

```bash
uv run cxv train run configs/swift/sft-qwen35-4b-grounded.yaml  --data vN
uv run cxv train run configs/swift/opsd-qwen35-4b-grounded.yaml --data vN --adapter <grounded SFT adapter ref>
```

For these two configs (file stem ending `-grounded`) it injects the `grounded/...` files and leaves
`val_dataset` out while `grounded/sft/test.jsonl` is empty (G.3 labels train turns only). The file
was called `dev.jsonl` before task 1.6; for a dataset with no `test.jsonl` at all, `cxv train run` falls back to the legacy `dev.jsonl` (SFT only, tagged `cxv.val_legacy_split=true`).

**By hand (fallback):** through the queue (as in `queue-and-watchdog.md`). `swift <cmd> <file.yaml>`
expands the YAML into flags placed before the ones that follow, so later flags win
(`swift/cli/main.py:38-71`). Note the flag names: `cxv train run --adapter <Hub ref>` (spec §1)
but `swift rlhf --adapters <local dir>` (ms-swift).

1. **Copy the dataset files** of the approved tag under `$CXV_RUNS_DIR` (mounted at the same path in
   the job container). `HF_TOKEN` must be in the environment (from the repo `.env`; never print it):

   ```bash
   DATA=$CXV_RUNS_DIR/inputs/grounded-vN      # one fixed path per dataset tag
   uv run hf download "$HF_ORG/cx-voice-data" --repo-type dataset --revision vN \
     --include "grounded/*" --local-dir "$DATA"
   ls "$DATA/grounded/sft" "$DATA/grounded/opsd"
   ```

2. **Drop the page cache before each job.** On the GB10, vLLM counts page cache as free memory
   (psutil `available`, see `gb10-notes.md`), but it must actually be reclaimed when vLLM allocates;
   R.8 failed at start-up that way. `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` (needs
   sudo; a sudoers entry for this one command is an owner decision, `gb10-notes.md`).

3. **SFT** (each block sets its own variables, so it works in a fresh shell):

   ```bash
   DATA=$CXV_RUNS_DIR/inputs/grounded-vN
   RUN=grounded-sft-$(date -u +%Y%m%dT%H%M%SZ); OUT=$CXV_RUNS_DIR/$RUN
   uv run cxv queue submit --image swift -- \
     swift sft configs/swift/sft-qwen35-4b-grounded.yaml \
     --dataset "$DATA/grounded/sft/train.jsonl" --val_dataset "$DATA/grounded/sft/test.jsonl" \
     --output_dir "$OUT" --add_version false --run_name "$RUN"
   ```

   Drop `--val_dataset` when `grounded/sft/test.jsonl` is empty (today it is: only train turns are
   labelled), and then there is no eval during SFT.

4. **OPSD**, from the SFT checkpoint directory:

   ```bash
   DATA=$CXV_RUNS_DIR/inputs/grounded-vN
   SFT_CKPT=$CXV_RUNS_DIR/<grounded SFT run>/checkpoint-<step>
   RUN=grounded-opsd-$(date -u +%Y%m%dT%H%M%SZ); OUT=$CXV_RUNS_DIR/$RUN
   uv run cxv queue submit --image swift -- \
     swift rlhf configs/swift/opsd-qwen35-4b-grounded.yaml \
     --dataset "$DATA/grounded/opsd/voice.jsonl" --adapters "$SFT_CKPT" \
     --output_dir "$OUT" --add_version false --run_name "$RUN"
   ```

Record the queue's `host.mem_peak_delta_gb` and the per-step time of the first run in
`gb10-notes.md`, and replace the estimates below.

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

**G.8 layout change (not re-tokenised).** `provisional-last-user-v1` drops the `[n]` markers from
targets and wraps each chunk in `<document>` / `Title:` lines (plus a `URL:` line when the chunk has
a url; MultiDoc2Dial chunks have none). On the full-train G.8 mix (21,919 SFT rows, the same rows,
targets and chunks as the v0 build) a row grows by 51.5 characters on average and at most 130
(longest row 7,434 -> 7,512 characters), i.e. roughly 15-40 tokens. The measured maxima below
(SFT 1,541, teacher view 1,630 + 128) keep more than 1,400 tokens of headroom against
`max_length` 3072 / 4096, so the configs stand; re-measure with the tokenizer before the M2 run.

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

- **The binding length is the OPSD teacher view, not the student prompt.** ms-swift resamples a
  student prompt that is over `max_length` (`swift/rlhf_trainers/gkd_trainer.py:306-307`), but not
  the teacher view. At 93e0f54 the trainer encodes both views under `_template_context` with
  `max_length` None (`swift/rlhf_trainers/rollout_mixin.py:1776-1783`, called from
  `gkd_trainer.py:282`, `:288`), so an over-long teacher view does not raise (3.1 review
  correction): its memory has no cap. Invariant, kept as a memory bound and pinned in
  `tests/test_swift_configs.py`: measured teacher-view max (1,630) + `max_completion_length` ≤
  `max_length`.
- OPSD `max_length: 4096` (unchanged from the plain config; owner decision). Measured need is
  1,630 + 128 = 1,758, and ABCD-native `not_covered` rows (MultiDoc2Dial chunks on ABCD histories,
  max 860) are estimated up to ~2k. With G.4's docs cap (being lowered) the theoretical bound is
  ~3.1k, so 3072 had no margin left.
- SFT `max_length: 3072`. An SFT row over it is skipped, not fatal; the longest measured row is
  1,541. Batches pad to their longest row, so either value is a ceiling, not a per-step cost.
- **Open item for M2:** a pre-flight token-length check in `cxv train run` (2.1) that tokenizes every
  row (and every OPSD teacher view + `max_completion_length`) and refuses a dataset that does not fit.
- `max_completion_length: 128` (OPSD): p99 of grounded targets with markers is 73–78; 128 covers
  all but 0.07%. Rollouts stop at EOS, so this only cuts runaway replies and halves the worst-case
  rollout and KL tensors against 256.
- `vllm_max_model_len: 4224` (= `max_length` 4096 + `max_completion_length` 128; was 4096 before 3.1): the default (None) lets vLLM use the model's 262,144 tokens.
  `max_length` limits the prompt (over-long student prompts are resampled,
  `swift/rlhf_trainers/gkd_trainer.py:306-307`) and the completion comes on top
  (`swift/rlhf_trainers/utils.py:791-795`); vLLM caps max_tokens at `max_model_len - prompt` and
  raises when that is ≤ 0 (`swift/infer_engine/infer_engine.py:245-256`). So the cap is
  `max_length + max_completion_length`, never `max_length`.
- `vllm_limit_mm_per_prompt: '{"image": 0, "video": 0}'`: rollouts are text only, so vLLM builds
  no vision tower and does not profile it at start-up. Supported for rlhf colocate at ms-swift
  `93e0f54` (`swift/rlhf_trainers/args_mixin.py:45`, parsed at `:59-60`, passed at
  `rollout_mixin.py:518` and `swift/infer_engine/vllm_engine.py:328-329`). To confirm on the first
  run: the per-step weight sync still sends the `visual.*` weights (`rollout_mixin.py:619-640`).

## Memory (OPSD colocate on the GB10)

Arithmetic in `gb10-notes.md` ("Grounded OPSD memory plan"). Summary: `vllm_gpu_memory_utilization:
0.25` reserves 30.4 GiB for vLLM, several times what one rollout needs. Expected job peak is
~44 GiB in the rollout phase (up to ~53 GiB if the pinned-host weight backup of vLLM's sleep mode
stays allocated, unmeasured) and ~32 GiB in the training phase, against ~74–83 GiB at 0.5.
OPSD keeps `per_device_train_batch_size: 4` and `gradient_accumulation_steps: 4` (effective
batch 16). Grounded SFT follows plain SFT at 8 × 2 (task 2.3), also 16 rows per step: worst case
(8 × 3072 tokens) is roughly twice the old 4 × 3072 estimate of ~48 GiB, so measure the first
grounded SFT run; plain SFT on v1 peaked at 42.2 GiB with group_by_length (longest batch first).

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

## Same-text chunks (`dup_text`, G.2-fix)

MultiDoc2Dial repeats a section under several `doc_id`s (`...#1_0#8`, `...#2_0#8`). The variants
stage drops a shown chunk whose casefolded, whitespace-collapsed text matches one already chosen
(`variants.dedup_labels`, fillers, ABCD-native retrieval). It runs at row assembly, after labelling:
the label stage's prompts and cache keys do not change, so no label is re-requested. Check
`chunk_filters.dup_text.*` in `grounded/manifest.json`. Full-train mix: rows per variant unchanged
(14,107 / 4,699 / 3,113), rows showing duplicate text 1,294 + 497 -> 0, one-support grounded rows
12,028 -> 12,759, two or more 2,079 -> 1,348.

## Option C re-split (G.9)

`data.grounded.resplit` (set in `configs/data/grounded-pilot.yaml`) moves 5% + 5% of the train
conversations (whole, per domain, seed 42) to test and eval; the conversations `data.split` put in
test / eval are not used. Build with `--label-splits train,test,eval`: moved conversations keep their label
`custom_id`, so the verdicts come from the label store and nothing new is sent. Check
`retrieve` report `resplit` (moved per domain and split, unused per original split). The
eval file is frozen like `eval-grounded-v1`; a different plan needs a new eval version. Test / eval
documents also appear in train (ADR-018 amendment 4, accepted).

## Full CPU build with no judge call (G.9)

`cxv data build --config configs/data/grounded-pilot.yaml --no-score --no-publish --label-all
--label-splits train,test,eval --label-cache-only` runs load, clean, redact, de-macro, sample, format,
retrieve, label (store only), variants and write, and logs one MLflow run. What can call `claude`:

- **score** (v1 scoring, `claude_cli`): skipped with `--no-score`. The score stores hold about a
  thousand verdicts, far from the 75k turns the budget sends, so they cannot be reused. Without
  scores the ABCD filler conversations are not filtered by `min_score`, and the plain files are
  unscored (not published: `--no-publish`).
- **label**: `--label-cache-only` builds a `CacheOnlyJudge` over `$CXV_RUNS_DIR/label/judge-<digest>`;
  it starts no process (not even `claude auth status`) and raises `LabelCacheMiss` on any turn
  without a stored verdict. A dry run is the same call without the rest of the build.
- Redact has no cache hit after the redact library list changed (the cache key covers library
  versions): expect about 45 minutes for 797k conversations on 8 workers. It needs
  `uv sync --extra dev --extra data` (Presidio, spaCy model).
- `--label-cache-only` needs `--no-score` or `--stored-only` (exit 3 otherwise: the score stage would run
  `claude auth status` and `claude -p`) and a non-empty label store (checked before the pipeline).
- **Provisional freeze (G.11, spec §2.4 Grounded eval freeze, ADR-018 amendment 6).** The eval of
  record for a key (template id, `E`) lives in the freeze index at `$CXV_RUNS_DIR/freeze/`
  (`cxv data freeze list` shows it), not in a build directory, so a changed config hash or a new
  directory name cannot lose it.
  - An unscored build writes `grounded/eval/eval-grounded-vE.jsonl` only with
    `--freeze-unscored-eval`; the freeze is **provisional** (`scored: false`). Without the flag the
    file is not written (`unscored_not_frozen`) and a build that would publish is refused.
  - A scored build replaces a provisional freeze only with `--replace-provisional-eval` (new final
    entry, old one kept as `superseded_by`); a byte-identical scored build stays provisional and
    warns; a final freeze is never replaced. A refusal says "bump the eval version": use a new
    `--eval-version`. One `E` belongs to one template id.
  - A build that would freeze needs an MLflow run (even with `--no-publish`): it refuses when
    MLflow is down. Every index write is logged as the artifact `eval_freeze/eval-grounded-vE.json`
    of the build run.
  - Publish uploads the `grounded/` files; a provisional eval needs `--allow-provisional` and then
    creates **no** eval tag (neither `eval-grounded-vE` nor `eval-vE`); the card carries a
    PROVISIONAL banner. `--card-note "text"` (repeatable) adds a line under the card banner, for
    example for a PARTIAL push: `--card-note "The full scored release will be v3."`; it is also in
    `manifest.json` (`build.card_notes`) and the MLflow param `card_notes`, and has no other effect.
  - `cxv data approve` refuses any grounded version without a final grounded eval, with no
    override. `cxv eval grounded` refuses a provisional, superseded or unregistered eval file
    without `--allow-provisional` (the report is then marked PROVISIONAL).
  - Migration (once, after the G.11 code is merged; owner approves the step):
    `uv run cxv data freeze register --eval <build dir>/grounded/eval/eval-grounded-v2.jsonl
    --mlflow-run b556c2a05dd643e187cbcfc9a1d28964`, and the same for `eval-grounded-v1.jsonl` with
    run `bc570d85355f42f8909412b8670e4b0e`. It reads the git tags and end time of the run, checks
    the run's `manifest.json` artifact lists the sha256 and never touches the Hub.
  - A PARTIAL grounded build writes `scored: false` and no grounded eval (`partial_not_frozen`).
  - A publish with a manifest that lists a pre-1.6 path (`sft/dev.jsonl`, `grounded/sft/dev.jsonl`)
    is refused for plain and grounded builds alike: rebuild.
- **Freeze index recovery** (index at `$CXV_RUNS_DIR/freeze/`, spec §2.4).
  - *Artifact log failed* (warning `eval_freeze artifact not logged`): log the key file again on
    the run named in the warning, e.g. `uv run mlflow artifacts log-artifact --local-file
    $CXV_RUNS_DIR/freeze/grounded-eval/<template_id>/eval-grounded-v<E>.json --run-id <run id>
    --artifact-path eval_freeze` (MLflow credentials from the repo `.env`). Publish reuses the
    build's run, so the build run and the publish run are the same run and the artifact is
    overwritten in that one run.
  - *`published` write failed after a Hub push* (warning naming `vN`): run
    `uv run cxv data freeze mark-published vN`; it reads the Hub manifest and tags of `vN` and is
    idempotent.
  - *Corrupt key file* (every command refuses with exit 3): move the bad file aside (do not
    delete it), download the newest `eval_freeze/eval-grounded-v<E>.json` artifact of the runs
    that wrote the key (MLflow search: artifact path `eval_freeze`, newest run first; the
    publish run is newer than the build run), check it parses, its entries' blobs exist under
    `blobs/` with matching sha256, and its current entry matches the Hub tag when one exists,
    then put it back at the key path. A missing blob is restored from the build directory
    or the Hub file of a tagged `vN` (sha256 must match).

### Result of the G.9 full CPU build (2026-12-10, provisional, unscored)

Historical record, written before task 1.6 renamed the `dev` split to `test` (owner decision
2026-12-11): `dev` below is today's `test`, `sft/dev.jsonl` is `sft/test.jsonl` and the directory
suffix `-lstrain+dev+eval` is kept on purpose (the build directory hash and suffix keep the legacy
name, so a rebuild with `--label-splits train,test,eval` lands in the same directory; it then
writes `sft/test.jsonl` next to the old `sft/dev.jsonl`). `eval` is unchanged.

Built from a clean worktree at `154a9de` with the command above; MLflow run
`bc570d85355f42f8909412b8670e4b0e` (first run, from a dirty tree: `1263ef51ec324d02b29054224e33f0d2`).
Clean, redact and de-macro came from the stage cache (no 45 minute redact). Label stage: pool 26,476
(train 23,854, dev 1,317, eval 1,305), **0 misses**, `store_hits` 26,476, 26,467 labelled, 9
`inconsistent`; the label store file (`judge-e16652f726ba8e14/verdicts.jsonl`) is unchanged (mtime
2026-12-10 13:02 +0700, 12,552,164 bytes). `grounded/manifest.json` has `scored: false`.

| split | grounded | not_covered | small_talk |
|---|---|---|---|
| train | 12,751 | 4,247 | 3,113 |
| dev | 706 | 235 | 235 |
| eval (items) | 712 answer | 237 abstain | 237 |

Files (`$CXV_CACHE_DIR/data/4bf059a15474-e1-unscored-lstrain+dev+eval/grounded/`):

| file | rows | sha256 |
|---|---|---|
| `eval/eval-grounded-v1.jsonl` (frozen, provisional) | 1,186 | `3e307cc7a2dcef83bcf37f372a1e66ee185cebf6172fb7044aa3cb0e09d74351` |
| `sft/train.jsonl` | 20,111 | `48b6c8f889217a670b4765714ff1919a6b20a608cf9337cdbab910954492c9cf` |
| `sft/dev.jsonl` | 1,176 | `8029c81ff4543d7b91ae48dcab2202810f3b3fd7e15dfbea813d1685256fd3fe` |
| `opsd/voice.jsonl` | 20,110 | `25e7d4374e7a1d0c0b6de3180c3d293a26a5c306f02632b34f31bb35ac34c9a5` |

The eval sha256 did not change between the two builds: the second build re-ran retrieval (new
`called_at`) and the freeze check kept the frozen bytes. The train, dev and OPSD hashes differ from
the first build only because their rows carry the new retrieval time (`called_at` 13:xx UTC instead of
12:xx UTC); counts are identical.

## Link targets (G.5)

`grounded/manifest.json` `links` (MLflow `variants.links.*`): `mapped` (rule 1), `appended` and
`appended_by_phrase` (rule 3), `main_not_linkable` (nothing appended), `chunks_linkable` /
`chunks_not_linkable`, `drops` (`url_not_in_context`, `url_not_supporting`, `too_many_links`,
`link_malformed`, `link_line_not_identical`), `phrases` and `phrases_sha256`. The pilot's chunks are
MultiDoc2Dial pages (no url), so rule 1 cannot fire there: every URL in a real reply drops the row
(`url_not_in_context`) and every kept row gets a closing line. Re-mine the phrases (3 to 5 minutes,
needs the raw ABCD file and the Twitter and Ubuntu HF datasets in the local cache):
`uv run python -m cx_voice.data.link_mining --config configs/data/grounded-pilot.yaml`
(writes `resources/link_phrases.json`; review the diff: every phrase must read like a generic link
line). A new phrase list changes the targets, so it means a new dataset `vN`.

A grounded build uses prompt template v2, so its eval is a new version: `--eval-version 2` writes
`grounded/eval/eval-grounded-v2.jsonl` in a new directory (`<hash>-e2-...`); the frozen
`eval-grounded-v1.jsonl` of the template-v1 build stays where it is and is never overwritten.

### Build directory carries the template (task G.5)

A grounded build directory ends in `-t<8 hex>`, the first 8 hex of the prompt template sha256
(`cx_voice.common.rag_prompt.template_token()`; the manifest `template.sha256` has the full value),
for example `704d7355a97b-e2-stored-lstrain+dev+eval-tb0c41c49`. Reason: the template is not in
`data_config_hash`, so two templates under one config shared a directory, and a build with the
new template either refused (an eval file already existed there) or mixed its files with the other
template's. The sha, not the id (`...-v2`), is used because it moves when any format string
changes even if nobody bumps the id. Plain builds keep their name. The score, judge and label
stores and all config hashes are unchanged, so verdicts are reused.

- **Old dirs.** Grounded directories made before this change (no `-t` part) are not matched by a
  new build: it creates a new directory, and nothing on disk is renamed or deleted.
- **Empty `.stages`.** A template change starts in a new directory with an empty `.stages`, so
  clean, redact, demacro and retrieve run again (about 2 GB and tens of minutes of redaction),
  although none of them depends on the template. With a future `oscar_rag` backend, re-retrieval
  can return different chunks, which gives label-store misses and `LabelCacheMiss` under
  `--label-cache-only`. Possible follow-up (not in this change): share `.stages` across template
  directories.
- **Attempt group.** The attempt group (`cxv.attempt_group`) does not read the template: it is
  shared across template directories of one config.
- **`--out-dir`.** An explicit `--out-dir` skips the token, so two templates built into the same
  `--out-dir` still collide.
- **Eval version.** The eval-freeze guard in the build directory no longer sees another
  template's directory, but the freeze index (G.11, `$CXV_RUNS_DIR/freeze/grounded-eval`) does:
  once that `E` has an index entry, a build that would freeze it with a new template is refused
  ("bump the eval version"), whichever directory it builds in. Pilots, PARTIAL `--stored-only`
  builds, builds that do not label `eval`, and unscored builds without `--freeze-unscored-eval`
  freeze nothing and are not refused. A template change needs a new `E`.

### Result of the G.5 CPU build (2026-12-11, provisional, unscored, template v2)

`--eval-version 2` with the G.9 command, MLflow run `b556c2a05dd643e187cbcfc9a1d28964` (rebuilt at `7772f3f` after the owner's tone decision, 9 phrases; the earlier v2 files were deleted), directory
`$CXV_CACHE_DIR/data/4bf059a15474-e2-unscored-lstrain+dev+eval/` (the `.stages` of the e1 build were
copied in; redact still re-ran, the stage key moved with the code). Rows are those of the G.9 build
(train 12,751 / 4,247 / 3,113, dev 706 / 235 / 235, eval 712 / 237 / 237). Links: mapped 0 (no
MultiDoc2Dial chunk has a url), appended 14,169 (every kept grounded row, 1,470 to 1,676 per phrase over 9 phrases without "steps" or "how" claims and without the three tone-excluded ones), append skipped for length 0,
main chunk not linkable 0, drops `url_not_in_context` 98 and 0 for the other four reasons.
`eval/eval-grounded-v2.jsonl` (1,186 items) sha256
`c9c8bd516ebb6743eb5842c9c95261e088ac671f5b13176926619b426c5e5a05`; `eval-grounded-v1.jsonl` is
unchanged (`3e307cc7...`).

## Time estimates (before any GPU run)

No 4B throughput has been measured on the GB10 yet; the R.8 smoke (0.8B, 10 steps) is too short to
use. So these are derived, not measured:

- Compute per token: 4.2B matrix parameters (LM layers 3.57B + tied `lm_head` 0.64B) × 6 FLOPs for
  LoRA with gradient checkpointing (forward 2, recompute 2, activation gradients 2; no gradients for
  the frozen weights). Teacher: forward only, × 2.
- Peak bf16: **unverified**. 213 TFLOPS is a third-party `mmapeak` run on a DGX Spark (same GB10
  chip; NVIDIA developer forum, topic 351993), not an NVIDIA spec and not measured here. ~125 TFLOPS
  is the dense BF16 figure implied by NVIDIA's 1 PFLOP sparse FP4 (÷2 sparsity, ÷4 FP4 → BF16).
  Both at MFU 15–35%, plus 0.10–0.25 s fixed cost per micro-batch and 3–6 min start-up. The low
  ends of the ranges (35% MFU) may be optimistic on a 273 GB/s memory system with ~2k-token
  micro-batches.
- Padding: batches of 4 padded to their longest row, simulated from the measured lengths.
- SFT eval: every 500 optimizer steps on the test split (task 2.3) (`eval_steps` = `save_steps`,
  `swift/arguments/sft_args.py:419-428`): plain test ≈ 2.1k rows. Grounded SFT has no eval while
  `grounded/sft/test.jsonl` is empty, so none is counted.
- OPSD per optimizer step: one rollout of 16 prompts (`steps_per_generation` defaults to
  `gradient_accumulation_steps`, `swift/rlhf_trainers/args_mixin.py:205-207`). Generation 3–5 s
  (decode is bandwidth-bound: 9.3 GB of weights / 273 GB/s ≈ 34 ms per token step for the whole
  batch, up to 128 steps, plus prefill); weight sync and vLLM wake/sleep 3–8 s (assumed); then
  4 micro-batches of student forward/backward and teacher forward.

| Run | Work | Tokens per micro-batch (padded) | at 213 TFLOPS | at 125 TFLOPS |
|---|---|---|---|---|
| Plain SFT | 38k rows × 2 epochs = 19,000 micro-batches (4,750 steps), with eval | 1,182 | 3.3–7.7 h | 5.1–12.0 h |
| Grounded SFT, as G.4 stands | 3.6k rows × 2 epochs = 1,800 micro-batches (450 steps), no eval | 2,029 | 0.4–1.0 h | 0.7–1.6 h |
| Grounded SFT, if small talk does not bind | 25k rows × 2 epochs = 12,500 micro-batches (3,125 steps), no eval | 2,021 | 2.8–6.5 h | 4.4–10.4 h |
| Plain OPSD | 500 steps × 16 prompts | student 1,545–1,662, teacher 1,923–2,019 | 1.3–3.1 h | 1.6–3.8 h |
| Grounded OPSD | 500 steps × 16 prompts | student 2,325–2,438, teacher 2,686–2,799 | 1.5–3.5 h | 2.0–4.6 h |

OPSD includes 0.8–1.8 h of rollout and weight sync (not FLOP-bound, the same at either peak).

Grounded rows are about twice as long as plain rows (docs), so per row they cost ~1.7× (padded).
In OPSD, rollout and weight sync weigh about as much as the training, so the gap there is smaller.

## Train/serve gap and other limits

- **k.** Training shows at most `top_k: 3` retrieved chunks plus 1–2 distractors (2–5 chunks,
  docs p99 ~400 tokens). Production rag returns the top 20 chunks of up to 1,024 tokens each
  (~20k tokens), and the agentic mode merges sub-agents, so what the answering model sees is
  unknown (ADR-018 open item). A 20-chunk prompt would not fit `max_length` (3072 SFT, 4096 OPSD); if production
  k is confirmed, it needs a new data build, a new `max_length` and a new memory plan.
- **Layout.** `provisional-last-user-v2` is a placeholder; a model is only valid with the template
  sha256 it was trained on (spec §2.7).
- **Columns.** With `remove_unused_columns: false`, `rag_context`, `retrieval` and `variant`
  (JSON strings) reach the trainer, go to `OnPolicySample.extra` (`swift/rl_core/data.py:158-182`)
  and are left out of `template.encode` (`data.py:184-200`) and of colocate rollout requests
  (`swift/rlhf_trainers/rollout_mixin.py:1635`). `teacher_prompt` replaces the last user message
  for the teacher only (`data.py:85-108`); it holds the persona plus that whole message, docs
  included (all 170 grounded G.4 rows checked).
- **Estimates.** Derived; replace them with the measured step time after the first run.

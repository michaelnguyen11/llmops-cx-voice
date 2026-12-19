# Sweep selection (tasks 4.1, 4.2)

This runbook covers picking winners of the owner-delegated hyperparameter sweep. It is built in small PRs; this page grows with them.

## Rule: never select on the frozen eval

Sweep selection uses its own prompt set, drawn from a dataset's `sft/test` split. The frozen eval (`eval/eval-vE.jsonl`) stays for the gate only. If we picked winners on it, the gate's numbers would be biased by that choice. `select_set build` refuses any path that looks like an eval file.

## 1. Selection set (task 4.1)

```bash
uv run python -m cx_voice.eval.select_set build \
  --test <dataset dir>/sft/test.jsonl --dataset v3 [--n 300] [--seed 42] [--out <dir>]
```

- **One turn per conversation.** `sft/test` holds several prefixes of one conversation, so only one is kept: the one with the smallest `sha256("<seed>:<id>")`.
- **Stratified by `source`.** The `n` prompts are split across sources in proportion to their usable conversations (largest remainder), with at least one per source.
- **Rows are copied unchanged** into `selection-<sha12>.jsonl`. Next to it, `selection-<sha12>.json` records the input file's sha256, the dataset label, the seed and the counts.
- **The sha256 is the lineage key.** Every candidate's MLflow eval run records it, and candidates are compared only on the same sha256.
- **Default output directory:** `$CXV_CACHE_DIR/eval-select/` (`~/.cache/cx-voice/eval-select/`).

The v3 set used for the first sweep (2026-12-14): `tienhiep11/cx-voice-data@058499ba9fd1a7abf3be6c7037d06089e97bc048` `sft/test.jsonl` (sha256 `9578f1e4…`), 300 prompts (abcd 224, twitter 61, ubuntu 15), `selection-d97c18f5837f.jsonl`. Download the file pinned to the commit, never the tag name.

## 2. Compare a candidate with a reference (tasks 4.1, 4.2)

```bash
CXV_SESSION=<session> CXV_TASK=4.1 \
uv run cxv eval select --candidate <run_id> --reference <run_id> \
  --selection ~/.cache/cx-voice/eval-select/selection-d97c18f5837f.jsonl \
  --judge-backend claude_cli [--drift-report <drift score json>] [--sweep S --variant V] [--no-wait]
```

- A queue worker must be running (`cxv queue worker`). The command queues one `swift infer` per run that has no replies yet; the reference's replies are reused by every later comparison.
- `--no-wait` returns once the jobs are queued. Run the same command again later: it reuses the jobs, the MLflow run and the judge store.
- `claude` must be logged in with the Claude subscription (`claude` → `/login`). The judge runs both orders: 600 items for 300 prompts, at most 660 real invocations per comparison (candidate and reference) ever (`$CXV_RUNS_DIR/eval-select/calls.json`). If the ceiling stops a run the summary says incomplete and the MLflow run stays open. A usage-limit pause exits 1 with `paused_usage_limit` and the reset time, before any summary; re-run after the reset (stored verdicts are kept).
- `--reference base` compares with the candidate's base model (same model, revision and infer settings, no adapter, thinking off). Its replies live in `base-<model>-<rev8>/` and are shared by every comparison against that base.
- `--reference human` compares with the human agent's gold reply (the final assistant turn of the same selection rows); no infer job runs for it. A win rate near 50% means the judge cannot tell the candidate from the human agent. The human column's L1 numbers are informative only: gold replies carry the redaction's fake PII surrogates.
- Prompt rendering (task 4.3): use the selection set drawn from the candidate's own dataset. From v3b on, rows carry per-source brand system prompts, so a v3b model is selected on `selection-4eb0b899df72` (v3b, same 300 prompts as `selection-d97c18f5837f`) and a v3 model on `selection-d97c18f5837f`. Build one for a new dataset with `python -m cx_voice.eval.select_set build --test <build>/sft/test.jsonl --dataset "<repo>@<commit> (<tag>)"`; the label must name the full commit. `eval select` refuses a candidate trained on another dataset (exit 3) unless the dataset is equivalent: same `student_system_sha256` and a byte-identical `sft/test.jsonl` (sha256 equal to the selection manifest's `source_sha256`), as v3c is to v3b, which runs on `selection-4eb0b899df72` tagged `cxv.rendering_match=equivalent`. A v3j candidate is never equivalent to an older set (v3j cleans `sft/test` of secret asks, task 1.6): build a selection set from the v3j `sft/test` and select v3j models on it; the val loss on `sft/test` is not comparable with earlier versions either. `--allow-cross-dataset` runs any other mismatch anyway and marks the summary. The judge never sees the system prompt, so the gold side's stored verdicts carry across sets wherever the texts match.
- Gold normalisation (task 4.3): a new `--reference human` comparison judges the gold after `v1` normalisation (entities unescaped; anonymised @handles, Twitter agent sign-offs and trailing junk removed; stripped-link stubs and known redaction slips left out of L2), named `<candidate> vs human@gold-v1`. The summary lists what changed and how many prompts were left out. A comparison already judged on the raw gold keeps it (default `off` there, never re-judged); rows the normaliser leaves unchanged reuse the raw-gold verdicts at no cost; `--gold-norm v1` on such a candidate starts a separate comparison with new judge calls, so only do that when a decision needs a re-baseline. Win rates on `human@gold-v1` are not comparable with raw-gold ones; compare candidates on the same reference.
- Position bias: the summary prints the flip rate, both-A / both-B and slot A's share of decisive answers, with a bold warning above A-share 0.60 or flip rate 0.30 (also tag `cxv.l2.position_warning`). A warning does not bias the win rate (the both-orders rule cancels the lean) but means more ties and wider intervals; report it with the result.
- `--candidate-checkpoint checkpoint-200` judges a saved checkpoint of the candidate run instead of its final one (task 3.7; OPSD runs too). It is its own comparison (`<run>@checkpoint-200`, before any decoding tag) with its own replies, eval run, state, 660-call ceiling and tag `cxv.checkpoint`; a missing checkpoint is refused before any job; the final checkpoint named explicitly is the plain comparison. The reference stays the run's final checkpoint. Run the L1 gate on the same checkpoint with `cxv train generate <run> --adapter <dir>` (`docs/runbooks/train-run.md`).
- `--temperature 0.7 --top-p 0.9 --seed 42` samples the candidate instead of greedy decoding (the default: temperature 0; Qwen3.5 ships no `generation_config.json`, so top_p 1, top_k off, repetition penalty 1). A sampled candidate is its own comparison (`<run>@t0.7-p0.9-s42`) with its own replies and 660-call ceiling. The drift report stays the greedy one.
- Tool drift: run `drift.py plan --base` / `score` separately (`docs/runbooks/drift-check.md`) and pass the score report whose baseline is `base`.
- Output: the summary markdown next to the replies (path in the JSON output) and the MLflow run `select-<candidate>-vs-<reference>` under the candidate's training run.
- Read the summary: `selection_eligible` false means too many failed verdicts; differences under about 7·√(300/n) pp are ties (7 pp at n = 300; the summary prints the value for its n).

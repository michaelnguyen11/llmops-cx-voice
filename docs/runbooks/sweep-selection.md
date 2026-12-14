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
- `--temperature 0.7 --top-p 0.9 --seed 42` samples the candidate instead of greedy decoding (the default: temperature 0; Qwen3.5 ships no `generation_config.json`, so top_p 1, top_k off, repetition penalty 1). A sampled candidate is its own comparison (`<run>@t0.7-p0.9-s42`) with its own replies and 660-call ceiling. The drift report stays the greedy one.
- Tool drift: run `drift.py plan --base` / `score` separately (`docs/runbooks/drift-check.md`) and pass the score report whose baseline is `base`.
- Output: the summary markdown next to the replies (path in the JSON output) and the MLflow run `select-<candidate>-vs-<reference>` under the candidate's training run.
- Read the summary: `selection_eligible` false means too many failed verdicts; differences under about 7·√(300/n) pp are ties (7 pp at n = 300; the summary prints the value for its n).

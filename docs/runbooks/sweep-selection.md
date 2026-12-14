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

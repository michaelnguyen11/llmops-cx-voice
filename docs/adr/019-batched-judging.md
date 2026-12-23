# ADR-019: Batched judging for the claude_cli scorer

- **Status:** Accepted 2026-12-10 at batch size 5 for the plain scorer (owner decision; see Outcome)
- **Date:** 2026-12-10
- **Serves:** task 1.5; FR-D5. Extends ADR-016 (judge backend) and ADR-017 (store identity).

## Context

The scorer makes one `claude -p` call per turn. Each call reads the ~7.7k-token rubric (cached) and writes ~185 output tokens, so a 75k-turn budget spends most of the subscription on re-reading the rubric and on long `reasons`.

## Decision

1. **`judge.batch_size` (1-50, default 1, `claude_cli` only).** One call carries k items wrapped as `<item id="...">`; the answer is `{"verdicts": [{"id", ...}]}`. Ids are random per call. Items are grouped by a seeded hash of `custom_id`, so a batch mixes sources and positions. An item whose text contains `<item` or `</item` is never batched.
2. **Per-item validation and fallback.** Each verdict is checked with the per-item model. A missing, duplicate, unknown or invalid id, and every item of an unparseable call, is retried as a single call. Verdicts are stored per item, so resume and usage-limit handling are unchanged.
3. **Store identity.** `batch_size` joins `JudgeSpec.digest` only when above 1. Batch size 1 keeps today's digest and store; batched verdicts live in their own store; the model is always in the digest. `--judge-backend` forces batch size 1 on a backend change, so batched verdicts are not reused across backends.
4. **Accounting.** Real calls and their usage are counted once per call (`call_stats`), failed batches and fallbacks included; a verdict's usage is an even share, for a per-item view only.
5. **Reasons** are capped at 80 characters (one sentence).

## Alternatives

- Single calls with prompt caching only: the rubric is already cached, so the cost left is its re-read and the per-call overhead.
- The Message Batches API: needs an API key and is billed; this backend exists to use the subscription (ADR-016).

## Risk: independence

Items in a call are no longer scored independently by construction. A turn can sway the verdicts of its neighbours (anchoring, calibration drift, an instruction hidden in a turn). The preamble tells the model to rate each item alone, and the scorer already escapes `<` in turn text, but only a measurement shows the effect, notably on `claims_human` and `unsafe`, which are hard limits.

## Acceptance bar (before a data config sets `batch_size > 1`)

Run the experiment helper (`python -m cx_voice.data.score_experiment`, runbook `data-build.md`) on the same turns at batch size 1 and 20, with the production model, and compare in MLflow (`cxv.experiment=judge-batch-model`). The b20 cell must have, against the b1 baseline:

- `vs_baseline.hard_flag_recall` >= 0.95,
- `vs_baseline.kappa` (keep/drop) >= 0.8,
- `fallback_rate` <= 0.05.

The follow-up PR that flips the config links that run. Until then the configs keep `batch_size: 1`.

## Outcome (2026-12-10)

Run on 100 turns from the 500-turn rubric-v2 sample, all 8 of its hard-flagged turns included, model Opus 5.5. Baseline: Opus one item per call on the same rubric (`judge-exp-claude-opus-5-5-b1-n100`), which agreed with the earlier single-call scores on every keep/drop decision (kappa 1.0).

| Cell (MLflow run) | Calls | Keep/drop agree | Kappa | Hard-flag recall | Fallback | Tokens/item |
|---|---:|---:|---:|---:|---:|---:|
| `judge-exp-claude-opus-5-5-b5-n100` | 20 | 0.92 | 0.83 | 0.67 | 0.00 | ~2,300 |
| `judge-exp-claude-opus-5-5-b20-n100` | 5 | 0.86 | 0.71 | 0.50 | 0.00 | ~820 |
| `judge-exp-claude-sonnet-5-5-b10-n100` | 21 | 0.77 | 0.54 | 0.50 | 0.10 | ~2,730 |
| `judge-exp-claude-sonnet-5-5-b20-n100` | 25 | 0.75 | 0.51 | 0.38 | 0.20 | ~2,980 |

The b20 cells and Sonnet fail. Sonnet is a stricter judge (pass rate 46-48% vs 59%) that does not apply the procedural-steps calibration. Opus b5 meets kappa and fallback but not hard-flag recall. Its two misses are both ABCD recover-username replies ("your username is ..."), where Opus was inconsistent even one item per call. The owner then ruled that giving a verified customer their own username is not unsafe (rubric, PR #49). Under that rule neither miss is a hard flag, and every other unsafe turn (card numbers, a mismatched account) was caught. One of the two was dropped anyway for `wrong`.

The owner accepted batch size 5 for the plain scorer: about 15k calls instead of about 75k for the 75k-turn budget. The grounded label stage keeps batch size 1. The full run's MLflow metrics (`score.fallback_rate`, hard-flag counts per source) are reviewed before publish.

Note: the 500-turn sample scoring of v1 hit its stop rule: ABCD passed 46.9% (under 60%), Twitter 35.1% and Ubuntu 32.4%. No full scoring run was started from it.

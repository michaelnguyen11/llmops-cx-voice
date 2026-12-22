# Gate L2 judge: `cxv eval l2` (task 4.2)

Candidate and baseline are each judged against the gold human reply on the same seeded sample of
the eval file: human-likeness (pairwise, both orders) and correctness / policy (1-5). The gate
reads the paired difference baseline - candidate. Rules, report contract and budget: spec §5
"L2 LLM judge", bullet "Gate L2". Code: `src/cx_voice/eval/gate_l2.py`.

Judge calls cost money (Anthropic API, `l2.judge` in `configs/gates/thresholds.yaml`). Any run
that would call the judge needs `--max-calls N`; without it the command prints the estimate and
refuses (exit 3) before any job or MLflow run.

## Before you start

- `CXV_JUDGE_MODEL` and `ANTHROPIC_API_KEY` in the repo `.env`; a queue worker running (replies
  are queued `swift infer` jobs); the MLflow server up.
- The calibration precondition (task 4.3, enforced by `cxv gate run` in 4.4) is not checked here:
  a result before calibration is not a gate of record.
- Pick the eval of record and note its sha256 (owner question Q1); pass it with `--eval-sha256`
  so a different file is refused.

## Commands

```bash
EVAL=$CXV_CACHE_DIR/data/<build>/eval/eval-v3.jsonl
SHA=$(sha256sum "$EVAL" | cut -d' ' -f1)

# 1. Sample and cost estimate only: no jobs, no calls, no MLflow run.
uv run cxv eval l2 --candidate <run_id> --baseline base --eval "$EVAL" --eval-sha256 "$SHA" --dry-run

# 2. Stock baseline report (no decision): the base model of <run_id>, no adapter, vs gold.
#    Its replies and verdicts are reused by every later gate with --baseline base.
uv run cxv eval l2 --candidate base --base-of <run_id> --eval "$EVAL" --eval-sha256 "$SHA" \
    --no-wait --no-judge                       # queue the replies job only
uv run cxv eval l2 --candidate base --base-of <run_id> --eval "$EVAL" --eval-sha256 "$SHA" \
    --max-calls 1056                           # ~960 calls (320 x 3), +10%

# 3. Gate a candidate against the stock baseline (or --baseline <run_id> for a model).
uv run cxv eval l2 --candidate <run_id> --baseline base --eval "$EVAL" --eval-sha256 "$SHA" \
    --no-wait --no-judge
uv run cxv eval l2 --candidate <run_id> --baseline base --eval "$EVAL" --eval-sha256 "$SHA" \
    --max-calls 1056
```

Re-run the same command to resume: replies, verdicts (`$CXV_RUNS_DIR/eval-gate/judge-<digest>/`)
and the eval run are reused; a finished gate is a no-op. Once the replies exist, the command counts
the exact new calls and refuses if that count is above `--max-calls`.

Options that change the decision rules are recorded in the report and the MLflow params:
`--no-stock-superiority` (Q4), `--no-drop-rule-vs-stock` (Q5), `--reply-view filtered`,
`--temperature/--top-p/--engine-seed` (Q6), `--seed`, `--n`. `--sync` uses one API call per item
instead of the Batch API (twice the price).

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Gate passed, stock report finished, dry run, jobs submitted or replies ready |
| 1 | Incomplete (retryable judge failures, a `--max-calls` stop, untraced verdicts), jobs failed, another judge run holds the ledger, or an error: re-run |
| 2 | A gate check failed, including `insufficient_pairs` (fewer than `l2.min_pairs` paired prompts, or over 2% of the sample failed); also Typer usage errors |
| 3 | Refused: no `--max-calls`, too few calls allowed, eval sha256 mismatch, a `claude_cli` verdict in the gate store, changed judge settings, bad options, or a side's **ledger ceiling** reached (the eval run ends FAILED, `cxv.l2.status=ledger_ceiling`; not retryable as is, ask the owner) |

Only a `--max-calls` stop is retryable by re-running with a larger `--max-calls`. A ledger ceiling
stop is the per-side spend cap across runs: re-running with the same judge hits it again.

## Where things are

- Sample, replies and state: `$CXV_RUNS_DIR/eval-gate/sample-<sha12>/` (`sample.jsonl`,
  `sample.json`, one directory per model identity, `l2-<cand>-vs-<base>.json` state and `.md`
  summary).
- Verdicts: `$CXV_RUNS_DIR/eval-gate/judge-<digest>/` (one store for the pairwise judge, one for
  the scores). Never copy verdicts from `eval-select/` or a data scoring store: the gate refuses
  `claude_cli` verdicts and rows without a recorded backend.
- Call ledger: `$CXV_RUNS_DIR/eval-gate/calls.json`, key
  `gate-l2 <identity> vs gold@sample-<sha12> judge-<hash12>` (`hash12` from both judge spec
  digests): `ceil(1.1 x 3 x N)` real calls per judged side and judge across runs. A rubric or
  judge model change starts a new key with a fresh allowance; the same judge keeps its count.
  The ledger flock is held for the whole judging of a side, **including while a batch is
  polled** (minutes to hours): any other gate run (or `cxv eval select` L2 on the same ledger
  directory) exits 1 with "another judge run holds the call ledger" meanwhile. Wait and re-run.
- Untraced verdicts: when a trace export fails, the verdicts already stored without a trace are
  listed in `judge-<digest>/untraced.json`; they read as misses, so the next run judges and traces
  them again (allowed over the side's ceiling by that many calls, never above twice it). The
  result stays incomplete (exit 1, `untraced_total` > 0) until then.
- MLflow: eval run `l2-<cand>-vs-<base>` under the candidate's training run, or
  `baseline-stock-<model>-<eval sha8>` (top level, `cxv.kind=eval_baseline`); artifacts
  `gate-l2/report.json`, `gate-l2/summary.md`, `gate-l2/exemplars.json`; one trace per judge call.

## Reading the result

- `checks.<name>.ci95` is the interval of baseline - candidate: above 0 means the candidate is
  worse. A pass means "no demonstrated regression", not equality; the power section prints the
  smallest drop the sample can detect.
- A stock win rate vs gold above 15% is flagged as a warning: the judge or the prompt rendering
  may be broken.
- `hard_flags` lists candidate replies the judge marked `secret_ask` or `claims_human`. They do not
  gate (L1 does) but go to L3 review, and a flag L1 missed is an L1 recall gap.

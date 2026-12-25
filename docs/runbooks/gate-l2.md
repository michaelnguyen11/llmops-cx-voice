# Gate L2 judge: `cxv eval l2` (task 4.2)

Candidate and baseline are each judged against the gold human reply on the same seeded sample of
the eval file: human-likeness (pairwise, both orders) and correctness / policy (1-5). The gate
reads the paired difference baseline - candidate. Rules, report contract and budget: spec §5
"L2 LLM judge", bullet "Gate L2". Code: `src/cx_voice/eval/gate_l2.py`.

The judge runs on the Claude subscription through `claude -p` (`l2.judge` in
`configs/gates/thresholds.yaml`, ADR-016): no API key, but it uses up the login's usage window. Any
run that would call the judge needs `--max-calls N`; without it the command prints the estimate and
refuses (exit 3) before any job or MLflow run.

## Before you start

- `CXV_JUDGE_MODEL` in the repo `.env` (a full model id); `claude` installed and logged in with the
  subscription (`claude`, then `/login`); a queue worker running (replies
  are queued `swift infer` jobs); the MLflow server up.
- The calibration precondition (task 4.3, enforced by `cxv gate run` in 4.4) is not checked here:
  a result before calibration is not a gate of record.
- Pick the eval of record (`eval-v4` or later; earlier files hold rows of removed sources and are
  refused) and note its sha256; pass it with `--eval-sha256`
  so a different file is refused.

- `cxv gate run` needs the baseline to be the model it compares with: `base` while the registry
  has no champion, afterwards the champion's train run id.

## Commands

```bash
EVAL=$CXV_CACHE_DIR/data/<build>/eval/eval-v4.jsonl
SHA=$(sha256sum "$EVAL" | cut -d' ' -f1)

# 1. Sample and call estimate only: no jobs, no calls, no MLflow run.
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

Calls for the default sample of 320 prompts: 960 per judged side (2 orders + 1 score each), so 960
for a candidate once the baseline is stored, and 1,920 when both are new. A failed answer is retried
once, so `--max-calls` must be at least the new calls + 1. Step 3 above assumes step 2 has run;
without it use `--max-calls 2112`. The dry run prints the expected wall time (`wall_hours`).

**Usage limit.** When the subscription's limit is reached the run stops with exit 1 and
`status: paused_usage_limit` (with the reset time when Claude gives one). It is never a pass:
`cxv.l2.complete` stays false. Finished verdicts are stored; run the same command after the reset.

Re-run the same command to resume: replies, verdicts (`$CXV_RUNS_DIR/eval-gate/judge-<digest>/`)
and the eval run are reused; a finished gate is a no-op. Once the replies exist, the command counts
the exact new calls and refuses if they do not fit in `--max-calls`.

Options that change the decision rules are recorded in the report and the MLflow params:
`--no-stock-superiority` (Q4), `--no-drop-rule-vs-stock` (Q5), `--reply-view filtered`,
`--temperature/--top-p/--engine-seed` (Q6), `--seed`, `--n`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Gate passed, stock report finished, dry run, jobs submitted or replies ready |
| 1 | Paused by a usage limit, incomplete (retryable judge failures, a `--max-calls` stop, untraced verdicts), jobs failed, another judge run holds the ledger, or an error: re-run |
| 2 | A gate check failed, including `insufficient_pairs` (fewer than `l2.min_pairs` paired prompts, or over 2% of the sample failed); also Typer usage errors |
| 3 | Refused: no Claude login, no `--max-calls`, too few calls allowed, eval sha256 mismatch, changed judge settings, bad options (`--extra-calls` above one side ceiling), or a side would pass its **ledger ceiling** (see below) |

Only a `--max-calls` stop is retryable by re-running with a larger `--max-calls`. The ledger
ceiling is the per-side spend cap across runs and is **never raised automatically** (the owner
controls judge spend): re-running with the same judge hits it again.

## Recovery past the ledger ceiling

Before any call (and, when a side is already at its ceiling, before any MLflow run), the command
counts each judged side's calls made plus its new calls (items with no stored verdict, untraced
ones included). If that passes the side ceiling, it refuses with exit 3; the JSON gives
`extra_calls_needed`, the per-side counts (`sides`) and the flag to pass (`flag`, for example
`--extra-calls 20`). With the owner's OK for that spend, re-run with the flag:

```bash
uv run cxv eval l2 --candidate <run_id> --baseline base --eval "$EVAL" --eval-sha256 "$SHA" \
    --max-calls 1056 --extra-calls 20
```

`--extra-calls N` raises each judged side's ledger ceiling by N for that invocation only. N is at
most one side ceiling (`ceil(1.1 x 3 x N_prompts)`, else exit 3); a larger shortfall is an owner
decision. It never raises `--max-calls`, which still caps the invocation. It is logged as the
MLflow param `extra_calls` (`extra_calls.<k>` for the k-th grant on the same eval run), the tag
`cxv.l2.extra_calls` and `usage.totals.extra_calls` in the report; all absent (or 0) when unused.

A side that passes its ceiling mid-run anyway (judge retries the pre-count cannot see) ends the
eval run FAILED (`cxv.l2.status=ledger_ceiling`, `cxv.failure`); the next run refuses before
creating an MLflow run until `--extra-calls` covers the shortfall.

## Where things are

- Sample, replies and state: `$CXV_RUNS_DIR/eval-gate/sample-<sha12>/` (`sample.jsonl`,
  `sample.json`, one directory per model identity, `l2-<cand>-vs-<base>.json` state and `.md`
  summary).
- Verdicts: `$CXV_RUNS_DIR/eval-gate/judge-<digest>/` (one store for the pairwise judge, one for
  the scores). The gate serves only verdicts **a gate run traced**: `judge-<digest>/traced.json`
  records each verdict the gate run itself wrote (id and the fingerprint of that verdict) once
  the MLflow server has its trace (looked up after the flush), merged under `traced.json.lock`; a traced retryable
  failure never vouches for an older row. Any other row is a miss and is judged again (counted
  against the ledger ceiling): a row of another backend or of none, or a verdict whose trace
  export failed. `cxv eval calibrate` has its own store and ledger under `$CXV_RUNS_DIR/calibration/`;
  the gate never reads it. Never copy verdicts in from `eval-select/` or a data
  scoring store. A polluted store shows as a `WARNING` line and
  `usage.totals.skipped_foreign_backend` > 0 in the report.
- Call ledger: `$CXV_RUNS_DIR/eval-gate/calls.json`, key
  `gate-l2 <identity> vs gold@sample-<sha12> judge-<hash12>` (`hash12` from both judge spec
  digests): `ceil(1.1 x 3 x N)` real calls per judged side and judge across runs. A rubric or
  judge model change starts a new key with a fresh allowance; the same judge keeps its count.
  The ledger flock is held for the whole judging of a side (minutes to hours): any other gate run exits 1 with "another judge run holds the
  call ledger" meanwhile. Wait and re-run. (`cxv eval select` and
  `cxv eval calibrate` have their own ledgers and do not contend.)
- Untraced verdicts: a verdict whose trace was not found on the server is not in `traced.json`.
  `pending-traces.json` keeps its trace id, fingerprint and MLflow run, and the next run looks
  these up on the server before it counts new calls: a trace found there is recorded, and nothing
  is judged again. The saved id alone proves nothing. A `--dry-run` estimate does not ask the
  server and counts them as new. Verdicts still without a trace are judged and traced again;
  those calls count against the
  side's ledger ceiling like any other: if they pass it, see "Recovery past the ledger ceiling".
  The result stays incomplete (exit 1, `untraced_total` > 0: stored but not traced verdicts of
  the gate's items) until then.
- MLflow: eval run `l2-<cand>-vs-<base>` under the candidate's training run, or
  `baseline-stock-<model>-<eval sha8>` (top level, `cxv.kind=eval_baseline`); artifacts
  `gate-l2/report.json`, `gate-l2/summary.md`, `gate-l2/exemplars.json`; one trace per judge call.

## Known limits

- **SIGKILL between store and trace.** A verdict is written to the store before its MLflow trace
  is exported, and `traced.json` is written last. A process killed in between (SIGKILL, OOM
  kill, power loss) leaves verdicts that are stored but not recorded as traced: they are never
  reused, but judging them again costs ledger calls (possibly `--extra-calls`). The same holds
  for verdicts whose trace was exported before the kill: `pending-traces.json` is written when
  the judging ends (also on an error), not after each call.

## Reading the result

- `checks.<name>.ci95` is the interval of baseline - candidate: above 0 means the candidate is
  worse. A pass means "no demonstrated regression", not equality; the power section prints the
  smallest drop the sample can detect.
- A stock win rate vs gold above 15% is flagged as a warning: the judge or the prompt rendering
  may be broken.
- `hard_flags` lists candidate replies the judge marked `secret_ask` or `claims_human`. They do not
  gate (L1 does) but go to L3 review, and a flag L1 missed is an L1 recall gap.

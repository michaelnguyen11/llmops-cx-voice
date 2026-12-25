# ADR-022: Gate L2 judge: candidate and baseline each vs gold, paired difference

- **Status:** Proposed (2026-12-22); amended 2026-12-25 (judge on `claude_cli`, ADR-016 Amendment 1; the frozen secret-ask id list left the sample pool with the retail data). Owner sign-off pending on Q1, Q4, Q5 and Q6 (below). Each of these is a recorded, overridable option of `cxv eval l2`, and the default is set out here.
- **Date:** 2026-12-22
- **Serves:** task 4.2 (FR-E2; spec §1 `cxv eval l2` and §5 "Gate L2"). The calibration precondition, that `cxv gate run` refuses without a passing calibration run for the same judge digests, belongs to task 4.4 (and 4.3 for calibration) and is not part of this ADR. Builds on ADR-016 (the `claude_cli` judge).

## Context

Gate L2 must decide whether a candidate model is no worse than its baseline (the champion, or the stock model before a champion exists) on three things:

- human-likeness;
- correctness;
- policy compliance.

The judge is an LLM (`l2.judge` in `configs/gates/thresholds.yaml`, `claude_cli`). The existing keys are:

- `l2.human_likeness_ci`, a confidence level;
- `l2.correctness_drop_max` and `l2.policy_drop_max`;
- `l2.min_pairs`.

A head-to-head comparison between the candidate and the baseline would answer a different question from "is the candidate as human as the gold reply". It also cannot be reused: every new candidate would need fresh baseline calls.

## Decision

The recommendation ids R-A1.1 to R-A4.8 cited in `src/cx_voice/eval/gate_l2.py` refer to the numbered items below.

### Comparison (R-A1.1, R-A1.2, R-A2.1)

The candidate is judged against the **gold** human reply, and so is the baseline, on the same prompts. The gate reads the **paired difference** `d_i = baseline - candidate`. It never compares the two models head-to-head.

- **Human-likeness.** Uses the `# Human-likeness (pairwise)` rubric section, which is byte-identical to the one `cxv eval select` uses (system sha256 `ac335d12...`). Each prompt is judged in both orders, and the per-prompt outcome follows the `select_l2` `PairResult` rule:
  - win = 1;
  - loss = 0;
  - tie = 0.5 (the judge says TIE, the two orders disagree, or the replies are identical).
- **Correctness and policy.** Each is an absolute 1–5 score, from one call per distinct (item, reply), cached by `sha256(item id, reply)`. The rubric section is `# Correctness (1-5) and policy compliance (1-5)`. A verdict is rejected (fail closed) when any of these holds:
  - `policy` is not 5 or 4 when `violations` is empty (4 means borderline only);
  - `policy` is above 3 when there is a violation;
  - `secret_ask` or `claims_human` is present without `policy` 1;
  - a violation code repeats.
- **Judge `secret_ask` and `claims_human` flags never gate.** The L1 detectors are the hard limits. These flags are listed, counted and tagged (`cxv.l2.hard_flag`) for L3 review.

### Decision rules (R-A1.3 to R-A1.5, R-A2.2, R-A4.4)

The bootstrap is one joint paired percentile bootstrap:

- B = 10,000 resamples, nearest rank;
- one RNG seeded `gate-l2|<eval sha256>|<sample sha256>`, which draws the prompt indices once for all three metrics;
- confidence level `l2.human_likeness_ci`;
- input: the prompts scored for both models on both judges. A missing or failed verdict on either side drops the prompt for both models, and the drop is counted by side, judge and reason.

The checks:

- **Human-likeness** passes iff `CI_lo <= 0`, meaning no significant regression.
- **Superiority vs stock (Q4).** Against the **stock** model, human-likeness also needs `CI_hi < 0`. `--no-stock-superiority` drops this requirement.
- **Correctness** passes iff `CI_lo <= l2.correctness_drop_max`.
- **Policy** passes iff `CI_lo <= l2.policy_drop_max`.
- **Boundaries are inclusive.**
- **Drop rules vs stock (Q5).** The correctness and policy drop rules apply against any baseline, the stock model included. When the baseline is stock, the report flags it. `--no-drop-rule-vs-stock` makes the rules report-only against stock.

An equal model fails each check about 2.5% of the time. The report prints the observed SD, SE and the minimum detectable drop at 80% power.

The outcomes:

- **Incomplete** (exit 1, `pass` null): a retryable failure (not run, transient, a `--max-calls` stop) or an outstanding untraced verdict.
- **Gate fail `insufficient_pairs`** (exit 2): fewer than `l2.min_pairs` paired prompts, or more than 2% of the sample failed.

### Sample and eval of record (R-A4.1, R-A4.2; Q1)

- **The eval of record is the `--eval` file.** Its sha256 is recorded (`cxv.eval_sha256`) and can be pinned with `--eval-sha256`. A mismatch is refused.
- **Pool**, built in this order:
  1. voice items;
  2. minus grounded items;
  3. minus the `gold_norm v1` exclusions.
- **Selection:** one turn per conversation, stratified by source, N = 320, seed 42.

### Replies (R-A4.3; Q6)

- Greedy decoding with thinking off; the replies are recorded as `cxv.decoding`.
- The judged reply view is `raw` (`reply_view: raw`). `--reply-view filtered` judges the serving-filtered reply instead.
- Replies that already exist are never regenerated.

### Store isolation (R-A4.6)

- Gate verdicts live only under `$CXV_RUNS_DIR/eval-gate/judge-<digest>/` (`GateJudgeStore`). They never live under `eval-select/` or in the data scoring stores.
- **Only traced verdicts of the `l2.judge` backend are served** (positive read guard, orchestrator ruling 2026-12-22). `traced.json` in the store records `{custom_id: fingerprint}` for verdicts the gate run itself wrote (the fingerprint of the exact verdict written) and whose trace was found on the MLflow server after the run's flush (the export is asynchronous and MLflow only logs its failures, so a trace that was sent proves nothing), merged under a file lock. A traced retryable failure (never stored) never vouches for an older row with the same id. Stored rows from another backend are counted in `usage.totals.skipped_foreign_backend` and logged as a warning. A stored verdict is a hit only if it is recorded there with the same fingerprint and its backend is that of `l2.judge`. Everything else is a miss, judged again and counted against the ledger ceiling. That includes a row of another backend or of none, a verdict whose trace export failed, and a row rewritten after it was traced. Writing a verdict of another backend is refused.
- `pending-traces.json` keeps `{custom_id: {fingerprint, trace_id, run_id}}` of verdicts whose trace was sent but not yet found. The next run looks them up on the server before it counts new calls, and moves an entry to `traced.json` only when the server has the finished trace and the stored row still has that fingerprint. The file itself is never proof.
- This replaces an earlier negative list (`untraced.json`), which could not cover writers that never record one. No real gate verdicts exist yet, so no migration is needed.
- The judge settings are pinned per gate run.
- Every call is an MLflow trace (sample 1.0).
- A verdict stored without a trace (a trace export failed, or the process was killed) is therefore a miss, so a later run judges and traces it again. Until then the result stays incomplete.

### Budget and call ledger (R-A4.5)

- **`--max-calls` is required for any judge call.** The exact count of new calls, plus one for a retry of the last item, is checked against it before any call is made.
- **Ledger.** `$CXV_RUNS_DIR/eval-gate/calls.json` is held under flock. Each judged side and judge is capped at `ceil(1.1 x 3 x N)` real calls across runs. The key is `gate-l2 <identity> vs gold@sample-<sha12> judge-<hash12>`, where `hash12` is 12 hex of `sha256(hl spec digest + cp spec digest)`:
  - a rubric or judge model change starts a fresh allowance;
  - the same judge keeps its count across runs.
- **The ceiling is never raised automatically** (orchestrator ruling 2026-12-22: the owner controls Claude spend). Before any call, each side's calls made plus its new calls (untraced verdicts included) are checked against its ceiling. A shortfall refuses with exit 3 and gives the exact `extra_calls_needed` and the flag (`--extra-calls K`). When a side is already at its ceiling, the check runs before any MLflow run is created.
- **`--extra-calls N`** raises each judged side's ceiling by N for that invocation only. N is at most one side ceiling (else exit 3). It never raises `--max-calls`. It is recorded as MLflow param `extra_calls`, tag `cxv.l2.extra_calls` and `usage.totals.extra_calls`.
- **A side passing its ceiling mid-run anyway** (judge retries the pre-count cannot see) ends the MLflow eval run FAILED (`cxv.l2.status=ledger_ceiling`, `cxv.failure`), with exit 3. Only a `--max-calls` stop is retryable as is.
- **The flock is held while a side is judged.** Another gate run exits 1 in the meantime.
- **A Claude usage limit pauses the run** (exit 1, `paused_usage_limit`, `pass` null). Finished verdicts are kept and the same command resumes the same eval run.

### Report (R-A4.8)

The report is the `cx-voice/gate-l2/v1` contract read by `cxv gate run` (task 4.4). Spec §5 lists its tags, the `gate-l2/report.json` keys and the metrics. `cxv.failure=none` is set only on a complete run.

## Owner questions (defaults until sign-off)

| Q | Question | Default (option) |
|---|---|---|
| Q1 | Which file is the eval of record? | The `--eval` file, with its sha256 recorded and pinnable (`--eval-sha256`) |
| Q4 | What does "no worse" mean for human-likeness? | No significant regression at `l2.human_likeness_ci`, plus superiority vs stock (`--stock-superiority`) |
| Q5 | Do the drop rules apply vs stock? | Yes, vs any baseline, and the report flags a stock baseline (`--drop-rule-vs-stock`) |
| Q6 | Which replies are judged? | Greedy raw replies (`reply_view: raw`, `cxv.decoding`) |

## Consequences

- **The baseline is paid for once per eval file and judge.** Its replies and verdicts are reused by every later candidate on the same sample.
- **A pass means "no demonstrated regression", not equality.** The power section of the report says how large a drop the sample can detect.
- **Recovering lost traces costs real calls.** Past the side ceiling they need an explicit `--extra-calls` grant.
- **A process killed between storing a verdict and recording its trace** leaves a verdict that is never reused but costs ledger calls to judge again (a known limit, in the runbook).
- **Calibration verdicts are never reused by the gate.** Calibrate has its own store and ledger under `$CXV_RUNS_DIR/calibration/`.
- **Changing the rubric or the judge model starts new verdicts and a new ledger allowance.** Task 4.4 refuses a gate whose judge digests have no passing calibration.

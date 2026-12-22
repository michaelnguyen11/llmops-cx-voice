# Judge calibration (task 4.3)

`cxv eval calibrate` measures how well the L2 pairwise human-likeness judge agrees with human annotators, and how much it leans on slot position. The rules and the report contract are in spec §5 "Calibration and L3". This page covers how to prepare labels and run it.

Scope today: the **pairwise human-likeness** judge only. Score rows (correctness and policy) are validated and reported `deferred`. Score calibration follows the 4.2 rubric.

## When to run it

- Before the first gate (`cxv gate run` will need a passing calibration for the same judge model, HL system sha256 and backend; task 4.4).
- Again whenever the judge model, the `# Human-likeness (pairwise)` rubric section, `select_l2.ANSWER_FORMAT` or the prompt version changes. Any of these changes `cxv.judge.hl_system_sha256`, `cxv.judge.model` or `cxv.judge.prompt_version`.

## 1. Prepare the labels

There is no sheet generator yet. A `--prepare` step is open question Q7 for the owner. Until then, build the file by hand or with a one-off script, outside git, under `$CXV_RUNS_DIR/calibration/`.

Recommended composition (design B.1):
- **At least 100 distinct pairs** (the pass rule needs 100 judged non-repeat pairs), all candidate vs gold. These are the gate's comparison type.
  - Draw them from stored `vs human@gold-v1` select comparisons, so their verdicts are already in a judge store.
  - Stratify by source (proportional) and spread them across candidates.
- **About 10 repeat pairs.** Each one shows a pair again in the swapped slot order. It sets `repeat_of` to the original `pair_id` and copies its item, context, replies and prompt version byte for byte.
- **3 annotators per pair** (at least 2 on every pair, or the run cannot pass), with ids `a1`, `a2`, `a3`. Never use names or emails; the schema accepts only `a<digits>`.
- Randomise the slot order per annotator per pair (a seeded coin), and record it as `shown_a`.
- Copy the texts **exactly as the judge saw them**: the gold after gold_norm, and the same `judge_prompt_version` as the source comparison (version 2 for comparisons started after task 4.3's escape fix).
  - Calibrate re-renders the prompt and matches the stored sha256.
  - Any byte difference is a `not_stored` miss, never a wrong verdict.

One pairwise row (one line in the file):

```json
{"task": "pairwise", "pair_id": "cal-001", "item_id": "abcd:1234#7", "set": "sel-d97c18f5837f",
 "context": [{"role": "user", "content": "..."}], "candidate": "...", "reference": "...",
 "candidate_ref": "run:<id>@t0.7-p0.9-s42", "reference_ref": "human:<dataset>/test.jsonl@gold-v1",
 "judge_prompt_version": 2, "repeat_of": null,
 "labels": [{"annotator": "a1", "shown_a": "candidate", "answer": "B", "confidence": 2},
            {"annotator": "a2", "shown_a": "reference", "answer": "TIE"},
            {"annotator": "a3", "shown_a": "candidate", "answer": "A"}]}
```

- `answer` is the slot the annotator picked as written by a real human agent: `A`, `B` or `TIE`.
- `confidence` (1-3) is optional.
- `reference_ref` must start with `human:` on every non-repeat pair: calibration is candidate vs gold, like the gate. Any other reference fails the run.
- Each distinct pair appears once as a non-repeat row. The same `(judge_prompt_version, item_id, candidate, reference)` under a second `pair_id` is refused (exit 3, naming both lines); show it again only as a `repeat_of` row.

A bad file is refused (exit 3), and the error names the line. Refused cases:
- an unknown field;
- a duplicate `pair_id`, a duplicate pair under a new `pair_id`, or an annotator twice on one pair;
- an `answer` other than A/B/TIE, or a missing `shown_a`;
- a non-pseudonymous annotator id;
- a repeat that differs from its original;
- a file with no pairwise row.

## 2. Run it at zero cost (default)

Read the verdicts that already exist, for example the select store where the `claude_cli` selection comparisons were judged:

```bash
CXV_SESSION=<session> CXV_TASK=4.3 \
uv run cxv eval calibrate --labels $CXV_RUNS_DIR/calibration/labels-v1.jsonl \
  --judge-backend claude_cli \
  [--store $CXV_RUNS_DIR/eval-select/judge-<digest>/] [--out-dir <dir>]
```

- `CXV_JUDGE_MODEL` must be the model the verdicts were made with. The store's spec digest has to match, otherwise the run is refused.
- Without `--store`, the default store is the `eval-select` store for `claude_cli`, and the gate store `$CXV_RUNS_DIR/eval-gate/judge-<digest>/` for `anthropic` (the default backend).
- The store is opened **read-only**: nothing is written to it and no judge is called.
  - A verdict the store lacks is listed under `missing_by_reason` and lowers `n_pairs`.
  - Any missing verdict fails the run (`fail_reasons`); fill the gaps from the store or with an approved API run (section 3).
  - A stored `refused` verdict (the judge declined that prompt) is permanent: it is never re-judged, so it blocks passing until you remove that pair from the labels.
- Exit codes: 0 when the report is written (pass or fail); 1 on an error or an incomplete run; 3 when refused, including MLflow unreachable or rejecting the login.
- Output:
  - the MLflow run `calibrate-<labels sha8>` (top-level, tag `cxv.calibrate.pass`);
  - `report.json` and `summary.md` under `--out-dir`, by default `$CXV_RUNS_DIR/calibration/calibrate-<sha8>/`.

**What it calibrates.** `cxv.judge.backend` is the backend of the verdicts actually used.
- `claude_cli` verdicts calibrate "the model plus this rubric through the CLI". That is useful for iterating on the rubric.
- They do not unlock a gate. The gate judges through the API (ADR-016), so its calibration must be `anthropic`.
- A gate store (`eval-gate/`) refuses any `claude_cli` verdict (exit 3).

## 3. API parity run (needs owner approval)

Calibrating the gate's backend needs new API calls: about 100 pairs × 2 orders = 200 calls (about $1-2 on Opus 5.5). **Ask the owner first** (design Q3). Then:

```bash
CXV_SESSION=<session> CXV_TASK=4.3 \
uv run cxv eval calibrate --labels $CXV_RUNS_DIR/calibration/labels-v1.jsonl \
  --judge-backend anthropic --allow-judge-calls 220
```

- `--allow-judge-calls N` caps the real calls **this run**.
  - Orders beyond the cap stay unjudged and the run is **incomplete** (exit 1, `cxv.calibrate.complete=false`, pass false), as in 4.2. Nothing is refused.
  - Re-running reuses every stored verdict and only calls for the rest.
- Calls need `--judge-backend anthropic` and `ANTHROPIC_API_KEY` in the repo `.env`.
- They write only to the gate store. Any other `--store` with calls is refused.
- The ledger is `$CXV_RUNS_DIR/eval-gate/calls.json`, with key `calibrate:<labels sha16>`.
- Every call is an MLflow trace on the calibrate run. A retryable failure or an untraced call makes the run incomplete (exit 1, pass false). Re-run to finish it.
- Compare this run's kappa with the zero-cost `claude_cli` run on the same labels. That comparison is the CLI-vs-API parity check.

## 4. Read the result

- **Human-human first.** Check Krippendorff's alpha and the mean pairwise kappa_w.
  - If alpha is below 0.61, the report sets `ceiling_limited: true`: the judge cannot reliably beat noisy humans.
  - The fallback criterion is the owner's decision (design Q2). Do not change the threshold yourself.
- **Pass rule.** `pass` is true only when every check holds; `fail_reasons` lists the ones that did not:
  - `judge_vs_human.kappa_w` (linear-weighted, judge's both-orders outcome vs human majority-else-tie) is at least 0.61. This is a point estimate, and 0.61 itself passes. The CI is shown but does not gate; at n = 100 it spans about ±0.13.
  - `n_missing` is 0: every non-repeat pair has a judge outcome. A zero-cost run with gaps can still be read for the numbers, but it does not pass.
  - `n_pairs` (judged non-repeat pairs) is at least 100 (`MIN_CALIBRATION_PAIRS`). Repeat rows do not count, so label at least 100 distinct pairs plus the repeats.
  - Every non-repeat pair has at least 2 annotators and human alpha is defined (`rule.min_labels_per_pair: 2`). One annotator gives no human-human agreement to judge the judge against.
  - Every non-repeat pair's `reference_ref` starts with `human:`.
  - The run is complete: no retryable failure, every call traced, no stop at the call ceiling.
- **Below 0.61.** Iterate on the rubric (spec §5), then re-run. A rubric change changes the HL system sha256, which means new verdicts and new calls (owner approval).
- **Win-rate bias** is judge minus human win rate. The gate consumes win rates, so a large bias matters even when kappa passes.
- **Position bias** is reported, never failed: the both-orders rule is order-symmetric. Compare the judge's flip rate with the human flip rate from the repeats. The position stats cover the labelled pairs only, not the whole stored comparisons they were drawn from.

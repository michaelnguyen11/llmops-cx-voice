# Judge calibration (task 4.3)

`cxv eval calibrate` measures how well the L2 pairwise human-likeness judge agrees with a set of labels, and how much it leans on slot position. The judge is the gate's own: `l2.judge` in `configs/gates/thresholds.yaml`. The rules and the report contract are in spec §5 "Calibration and L3". This page covers how to make the labels and run it.

**What AI labels can and cannot show.** There are no human annotators, so Claude models make the labels (owner decision 2026-12-25). A passing calibration on AI labels shows **consistency between models, not agreement with people**. The labellers and the judge are one model family and can share the same blind spots. Never call these labels human: every label row, the MLflow tags and params, the calibration report and the gate report carry the source, for example `ai:claude_cli:claude-sonnet-5`. L3 blind review is the human check.

Scope today: the **pairwise human-likeness** judge only. Score rows (correctness and policy) are validated and reported `deferred`. Score calibration is not built.

## When to run it

- Before the first gate: `cxv gate run` needs a passing calibration of the same judge model, HL system sha256, backend and prompt version.
- Again whenever the judge model, the `# Human-likeness (pairwise)` rubric section, `select_l2.ANSWER_FORMAT` or the prompt version changes. Any of these changes `cxv.judge.hl_system_sha256`, `cxv.judge.model` or `cxv.judge.prompt_version`.

## 1. Prepare the labels

The label file lives outside git, under `$CXV_RUNS_DIR/calibration/`.

### AI labels (the current way)

`cxv eval calibrate-labels` takes replies that exist already and has two Claude models label them:

```bash
# pairs and call count only, no call
uv run cxv eval calibrate-labels \
  --replies-dir $CXV_RUNS_DIR/eval-gate/sample-<sha12>/<model dir> \
  --label-model <full model id> --label-model <another full model id> --dry-run

# label: 2 models x (100 pairs + 10 repeats) = 220 calls, a failed answer is retried once
CXV_SESSION=<session> CXV_TASK=4.3 uv run cxv eval calibrate-labels \
  --replies-dir $CXV_RUNS_DIR/eval-gate/sample-<sha12>/<model dir> \
  --label-model <full model id> --label-model <another full model id> --max-calls 242
```

- `--replies-dir` is a replies dir of `cxv eval l2` (`eval-gate/sample-<sha12>/<model>/`) or `cxv eval select` (`eval-select/sel-<sha12>/<run>/`). Repeat it to draw pairs from several models in turn; that gives the labels more spread than one model does.
- To calibrate at no judge cost, use a `cxv eval l2` dir that the gate has already judged, then pass the gate's store to `cxv eval calibrate --store` (section 2).
- Both labellers must differ from `CXV_JUDGE_MODEL` and from each other. The judge labelling itself would only agree with itself, so it is refused. Give full ids: an alias such as `opus` can resolve to the judge.
- The labellers see the judge's rubric and prompt, in a seeded slot order per annotator, and never a judge verdict. Their answers are kept in `$CXV_RUNS_DIR/calibration/labeller-<digest>/`.
- A usage limit stops the command (exit 1, `paused_usage_limit`). Re-run it after the reset: finished labels are reused, and the file is written only when it is complete.
- The output JSON gives the file (`labels`), its sha256 and the label source.
- A pair that a labeller refuses, or that another model answers in 3 runs (`wrong_model`), is left out with its repeat. The file keeps an `excluded` row with the reason; the calibration report and the gate report show how many rows were excluded and why.
- **`labeller_fault` (exit 1, no label file).** The 3-run exclusion is allowed for at most 2% of the pairs (`MAX_FAILED_PROMPT_SHARE`; 2 of 100). More than that means the labeller is broken, not the pairs, for example because the CLI serves another model. The command then stops before any call until you reset it:
  1. Find out which model answered (the traces of the labels run) and repair it, or choose another `--label-model`.
  2. Delete the counters the error names: `$CXV_RUNS_DIR/calibration/labeller-<digest>/failed-runs.json`. Delete only that file; the finished labels beside it are reused.
  3. Re-run the same command. The pairs that failed are asked again.

  Reset the same way when a fault was repaired but had excluded no more than 2%: those pairs stay excluded until the counters are deleted.

### Human labels

Still accepted, and stronger evidence. Build the file by hand or with a one-off script:

- **At least 100 distinct pairs** (the pass rule needs 100 judged non-repeat pairs), all candidate vs gold, spread across sources and candidates.
- **About 10 repeat pairs.** Each one shows a pair again in the swapped slot order. It sets `repeat_of` to the original `pair_id` and copies its item, context, replies and prompt version byte for byte.
- **3 annotators per pair** (at least 2 on every pair, or the run cannot pass), with ids `a1`, `a2`, `a3` and `"source": "human"`. Never use names or emails; the schema accepts only `a<digits>`.
- Randomise the slot order per annotator per pair (a seeded coin), and record it as `shown_a`.
- Copy the texts **exactly as the judge saw them**: the gold after gold_norm, and the same `judge_prompt_version` as the source comparison. Calibrate renders the prompt again and matches the stored sha256, so any byte difference is a `not_stored` miss, never a wrong verdict.

### The row format

One pairwise row (one line in the file):

```json
{"task": "pairwise", "pair_id": "cal-001", "item_id": "jira:1234#7", "set": "sel-d97c18f5837f",
 "context": [{"role": "user", "content": "..."}], "candidate": "...", "reference": "...",
 "candidate_ref": "run:<id>@t0.7-p0.9-s42", "reference_ref": "human:<dataset>/test.jsonl@gold-v1",
 "judge_prompt_version": 2, "repeat_of": null,
 "labels": [{"annotator": "a1", "source": "ai:claude_cli:claude-opus-4-8", "shown_a": "candidate", "answer": "B"},
            {"annotator": "a2", "source": "ai:claude_cli:claude-sonnet-5", "shown_a": "reference", "answer": "TIE"}]}
```

- `source` is required: `human`, or `ai:<backend>:<full model id>`. One source per annotator id; two AI annotators are two different models.
- `answer` is the slot the annotator picked as written by a real human agent: `A`, `B` or `TIE`.
- `confidence` (1-3) is optional.
- `reference_ref` must start with `human:` on every non-repeat pair: calibration is candidate vs gold, like the gate. Any other reference fails the run.
- Each distinct pair appears once as a non-repeat row. The same `(judge_prompt_version, item_id, candidate, reference)` under a second `pair_id` is refused (exit 3, naming both lines); show it again only as a `repeat_of` row.

A bad file is refused (exit 3), and the error names the line. Refused cases:
- an unknown field;
- a duplicate `pair_id`, a duplicate pair under a new `pair_id`, or an annotator twice on one pair;
- an `answer` other than A/B/TIE, or a missing `shown_a`;
- a non-pseudonymous annotator id;
- a missing `source`, a model alias in it, or AI labels made by the judge model;
- a repeat that differs from its original;
- a file with no pairwise row.

## 2. Run it on stored verdicts (default, no call)

```bash
CXV_SESSION=<session> CXV_TASK=4.3 \
uv run cxv eval calibrate --labels $CXV_RUNS_DIR/calibration/labels-ai-<sha8>.jsonl \
  [--store $CXV_RUNS_DIR/eval-gate/judge-<digest>/] [--out-dir <dir>]
```

- `CXV_JUDGE_MODEL` must be the model the verdicts were made with. The store's spec digest has to match, otherwise the run is refused.
- Without `--store` the calibration's own store `$CXV_RUNS_DIR/calibration/judge-<digest>/` is read. The gate never reads it.
- **Only traced verdicts count.** The store's `traced.json` must record the verdict; it is written only for traces found on the MLflow server. When the look-up after a run fails, the trace ids are kept in `pending-traces.json` and the next run looks them up again before it counts missing verdicts, so no call is repeated for a trace the server has. A saved id alone never counts. A stored verdict without that record is missing (`untraced`), and the run is incomplete (exit 1, never a pass), even when it makes no call.
  - The gate's store keeps the record, so `--store $CXV_RUNS_DIR/eval-gate/judge-<digest>/` works for pairs the gate has judged.
  - An `eval-select` store keeps none, so it cannot give a passing calibration. Judge those pairs again (section 3).
- A stored verdict of another backend than `l2.judge` is refused (exit 3).
- The store is opened **read-only**: nothing is written to it and no judge is called.
  - A verdict the store lacks is listed under `missing_by_reason` and lowers `n_pairs`.
  - Any missing verdict fails the run (`fail_reasons`); fill the gaps from the store or with new calls (section 3).
  - A stored `refused` verdict (the judge declined that prompt) is permanent: it is never re-judged, so it blocks passing until you remove that pair from the labels.
- Exit codes: 0 when the report is written (pass or fail); 1 on an error, an incomplete run or a usage-limit pause; 3 when refused, including MLflow unreachable or rejecting the login.
- Output:
  - the MLflow run `calibrate-<labels sha8>` (top-level, tag `cxv.calibrate.pass`);
  - `report.json` and `summary.md` under `--out-dir`, by default `$CXV_RUNS_DIR/calibration/calibrate-<sha8>/`.

## 3. Judge the missing verdicts

About 100 pairs x 2 orders = 200 calls when nothing is stored. Missing and untraced verdicts are judged:

```bash
CXV_SESSION=<session> CXV_TASK=4.3 \
uv run cxv eval calibrate --labels $CXV_RUNS_DIR/calibration/labels-ai-<sha8>.jsonl \
  --allow-judge-calls 220
```

- `--allow-judge-calls N` caps the real calls **this run**.
  - Orders beyond the cap stay unjudged and the run is **incomplete** (exit 1, `cxv.calibrate.complete=false`, pass false), as in 4.2. Nothing is refused.
  - Re-running reuses every stored verdict and only calls for the rest.
- Calls run on the Claude subscription (`claude` logged in) and write only to the calibration store. Any other `--store` with calls is refused. The gate never reuses these verdicts: it judges and traces its own.
- The ledger is `$CXV_RUNS_DIR/calibration/calls.json`, with key `calibrate:<labels sha16>`.
- Every call is an MLflow trace on the calibrate run. A retryable failure or an untraced call makes the run incomplete (exit 1, pass false). Re-run with `--allow-judge-calls` to finish it: untraced verdicts whose trace is still not on the server are judged again.
- An answer from another model than `CXV_JUDGE_MODEL`, or one that names no model, is a retryable failure (`wrong_model`, `model_unknown`) and is not stored.
- **The judge gets `wrong_model` on the same pair in every run.** Nothing is stored, so the pair stays missing and the calibration never completes. Never lower the pass rule.
  1. The report's `missing_pairs` names the pairs; the failed traces of the calibrate run give the reason. If they are more than 2% of the pairs, the judge itself is broken (model id, CLI version, subscription): repair that and exclude nothing.
  2. Otherwise make sure that at least 100 pairs remain: re-run `calibrate-labels` with a larger `--n` (for example 102). It keeps the earlier pairs, reuses their labels and only asks for the new ones.
  3. In a copy of the label file, replace the row of the pair, and the row of its repeat if it has one, by an excluded row. The reports then count it: `{"task": "excluded", "pair_id": "<same>", "item_id": "<same>", "repeat_of": null, "reason": "judge_wrong_model"}` (for the repeat row, keep its `repeat_of`).
  4. Run `cxv eval calibrate` on the copy. Verdicts already stored are reused.
- A usage limit stops the run (exit 1, `paused_usage_limit`, never a pass). Re-run it after the reset.

## 4. Read the result

- **Label source first.** The summary says who made the labels. With AI labels, read every number below as agreement between models.
- **Agreement between annotators.** Check Krippendorff's alpha and the mean pairwise kappa_w.
  - If alpha is below 0.61, the report sets `ceiling_limited: true`: the judge cannot reliably beat noisy labels.
  - The fallback criterion is the owner's decision (design Q2). Do not change the threshold yourself.
- **Pass rule.** `pass` is true only when every check holds; `fail_reasons` lists the ones that did not:
  - `judge_vs_labels.kappa_w` (linear-weighted, judge's both-orders outcome vs the labels' majority-else-tie) is at least 0.61. This is a point estimate, and 0.61 itself passes. The CI is shown but does not gate; at n = 100 it spans about ±0.13.
  - `n_missing` is 0: every non-repeat pair has a judge outcome. A zero-cost run with gaps can still be read for the numbers, but it does not pass.
  - `n_pairs` (judged non-repeat pairs) is at least 100 (`MIN_CALIBRATION_PAIRS`). Repeat rows do not count, so label at least 100 distinct pairs plus the repeats.
  - Every non-repeat pair has at least 2 annotators and annotator alpha is defined (`rule.min_labels_per_pair: 2`). One annotator gives no agreement to compare the judge with.
  - Every non-repeat pair's `reference_ref` starts with `human:`.
  - The run is complete: no retryable failure, every verdict used was traced, no stop at the call ceiling.
- **Below 0.61.** Iterate on the rubric (spec §5), then re-run. A rubric change changes the HL system sha256, which means new verdicts and new calls.
- **Win-rate bias** is judge minus label win rate. The gate consumes win rates, so a large bias matters even when kappa passes.
- **Position bias** is reported, never failed: the both-orders rule is order-symmetric. Compare the judge's flip rate with the annotators' flip rate from the repeats. The position stats cover the labelled pairs only, not the whole stored comparisons they were drawn from.

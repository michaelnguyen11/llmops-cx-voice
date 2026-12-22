# Runbook: `cxv gate run` (task 4.4)

The gate collects evidence and decides; it runs no GPU job and no judge call. Produce each input first, then run it once.

## Inputs (candidate C, champion K: train run ids, both finished)

1. `cxv train finish C` (pushes the adapter; the gate refuses an unpushed run, `--allow-unapproved-dataset` runs, and partial data).
2. `cxv train generate C` for the final adapter (`$CXV_RUNS_DIR/C/generate/`).
3. The frozen v3h dirs for C and K (`--frozen-gen-dir`, `--champion-frozen-gen-dir`). `cxv train generate` cannot make them: it generates on the run's own eval file and has no option to name another. Today they are made by hand, as the R7 and tw50 runs did: run the queued `swift infer` on the frozen v3h test file (sha256 `2acbb674...`, 1134 items) with the run's final adapter, and write `items.json`, `replies.jsonl` and `state.json` (`run_id`, `adapter`, `finished`, `eval_sha256`) in the layout of a generate dir. The gate refuses a dir that is not the whole file or not that run's final adapter. Follow-up: an `--eval-file` option for `cxv train generate` (task 2.2) so the dirs are produced by the command.
4. `drift.py plan --base` / `score` (baseline `base`); the report names C's adapter.
5. `eval ifeval --run C` and `eval ifeval --run C --base`.
6. `brand_swap score ... --champion-*` with K's replies (`--brand-swap-report`).
7. `cxv eval l2` for C (`--l2-run`; greedy, raw replies, pinned eval file, baseline the stock base model or K) and a complete, passing `cxv eval calibrate` of the same judge and prompt version (`--calibration-run`). The calibration covers the pairwise human-likeness judge only; the correctness and policy rubric is not calibrated yet.

## Run

```bash
uv run cxv gate run --candidate C --champion K \
  --brand-swap-report reports/eval/brand-swap-C.json --drift-report reports/eval/drift-C.json \
  --frozen-gen-dir $CXV_RUNS_DIR/frozen/C --champion-frozen-gen-dir $CXV_RUNS_DIR/frozen/K \
  --l2-run <mlflow run id> --calibration-run <mlflow run id>
```

Set `CXV_SESSION`, `CXV_TASK`, `CXV_PR` so the gate run is tagged.

## Exit codes

- 0: all checks passed. The JSON has `version`, `gate_run_id` and `rerun_of` (the previous gate run when this was a rerun, else `null`). Alias `candidate` points at the version.
- 2: a check failed (`decision` lists them). The gate run `gate-C` records it (`cxv.gate.pass=false`); nothing is registered.
- 3: refused. A refusal from the decision (checks not evaluated, such as a missing IFEval result, an incomplete L2 or a `null` brand-swap gate) logs a gate run (`cxv.gate.status=refused`, reasons in `cxv.gate.reasons`). A refusal of the precondition or of evidence that belongs to another model or rule (the message names it) logs no gate run. Either the precondition (experiment-only, unapproved, partial, unfinished, not pushed), evidence that belongs to another model or rule (the message names it), or checks not evaluated (missing IFEval result, incomplete L2, `null` brand-swap gate). Fix the input and re-run.
- 1: error (unreadable file, tracking failure).

Typer usage errors (a missing flag) also exit 2.

## After a pass

`cxv.gate.run_id`, `cxv.train.run_id`, `cxv.adapter_path` and `cxv.filter_version` are tags of the model version; publish and serve read them. The report `gate/report.json` records the L2 baseline (stock or run) and the filter version certified. Re-running is safe: the same sha registers nothing and changes no tag, and each rerun logs a new gate run tagged `cxv.gate.rerun_of=<previous gate run>` (the version keeps naming the first one). If the `candidate` alias points elsewhere, a rerun logs a new gate run, updates `cxv.gate.run_id` and moves the alias.

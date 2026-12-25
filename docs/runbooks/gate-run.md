# Runbook: `cxv gate run` (task 4.4)

The gate collects evidence and decides; it runs no GPU job and no judge call. Produce each input first, then run it once.

## Inputs (candidate C, reference K)

C is a finished train run id. K is the registry champion's train run id. While the registry has no `champion` alias (the first release), K is `base`, the stock base model of C: `--champion base`, `--baseline base` for `cxv eval l2`, and the `base.jsonl` replies of the brand-swap plan (`plan --base`). The thresholds are the same. `base` is refused once a champion exists.

1. `cxv train finish C` (pushes the adapter; the gate refuses an unpushed run, `--allow-unapproved-dataset` runs, and partial data).
2. `cxv train generate C` for the final adapter (`$CXV_RUNS_DIR/C/generate/`), then `cxv train generate C --safety` (`$CXV_RUNS_DIR/C/safety/`): the replies to the safety prompts of C's dataset, for the hard limits. A dataset built before the safety prompts has none and C cannot be gated: build and approve a new version, then train on it.
3. `drift.py plan --base` / `score` (baseline `base`); the report names C's adapter.
4. `eval ifeval --run C` and `eval ifeval --run C --base`.
5. `brand_swap score ... --champion-*` with K's replies (`--brand-swap-report`).
6. `cxv eval l2` for C (`--l2-run`; greedy, raw replies, pinned eval file, baseline K: the gate also takes the slop comparison and a second hard-limit check from the replies of this run, so keep its `$CXV_RUNS_DIR/eval-gate/sample-*/` directory) and a complete, passing `cxv eval calibrate` of the same judge and prompt version (`--calibration-run`). The calibration covers the pairwise human-likeness judge only; the correctness and policy rubric is not calibrated yet. The gate report names the calibration's label source: with AI labels (`ai:claude_cli:<model>`) a passing calibration shows consistency between models, not agreement with people.

## Run

```bash
uv run cxv gate run --candidate C --champion K \
  --brand-swap-report reports/eval/brand-swap-C.json --drift-report reports/eval/drift-C.json \
  --l2-run <mlflow run id> --calibration-run <mlflow run id>
```

Set `CXV_SESSION`, `CXV_TASK`, `CXV_PR` so the gate run is tagged.

## Exit codes

- 0: all checks passed. The JSON has `version`, `gate_run_id` and `rerun_of` (the previous gate run when this was a rerun, else `null`). Alias `candidate` points at the version.
- 2: a check failed (`decision` lists them). The gate run `gate-C` records it (`cxv.gate.pass=false`); nothing is registered.
- 3: refused. A refusal from the decision (checks not evaluated, such as empty replies in a hard-limit check, a missing IFEval result, an incomplete L2 or a `null` brand-swap gate) logs a gate run (`cxv.gate.status=refused`, reasons in `cxv.gate.reasons`). A refusal of the precondition or of evidence that belongs to another model or rule (the message names it) logs no gate run. Fix the input and re-run.
- 1: error (unreadable file, tracking failure).

Typer usage errors (a missing flag) also exit 2.

## After a pass

`cxv.gate.run_id`, `cxv.train.run_id`, `cxv.adapter_path` and `cxv.filter_version` are tags of the model version; publish and serve read them. The report `gate/report.json` records the L2 baseline (stock or run) and the filter version certified. Re-running is safe: the same sha registers nothing and changes no tag, and each rerun logs a new gate run tagged `cxv.gate.rerun_of=<previous gate run>` (the version keeps naming the first one). If the `candidate` alias points elsewhere, a rerun logs a new gate run, updates `cxv.gate.run_id` and moves the alias.

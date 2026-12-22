# Runbook: `cxv gate run` (task 4.4)

The gate collects evidence and decides; it runs no GPU job and no judge call. Produce each input first, then run it once.

## Inputs (candidate C, champion K: train run ids, both finished)

1. `cxv train finish C` (pushes the adapter; the gate refuses an unpushed run, `--allow-unapproved-dataset` runs, and partial data).
2. `cxv train generate C` for the final adapter (`$CXV_RUNS_DIR/C/generate/`), and the same on the frozen v3h test file for C and K (`--frozen-gen-dir`, `--champion-frozen-gen-dir`).
3. `drift.py plan --base` / `score` (baseline `base`); the report names C's adapter.
4. `eval ifeval --run C` and `eval ifeval --run C --base`.
5. `brand_swap score ... --champion-*` with K's replies (`--brand-swap-report`).
6. `cxv eval l2` for C (`--l2-run`) and a passing `cxv eval calibrate` of the same judge (`--calibration-run`).

## Run

```bash
uv run cxv gate run --candidate C --champion K \
  --brand-swap-report reports/eval/brand-swap-C.json --drift-report reports/eval/drift-C.json \
  --frozen-gen-dir $CXV_RUNS_DIR/frozen/C --champion-frozen-gen-dir $CXV_RUNS_DIR/frozen/K \
  --l2-run <mlflow run id> --calibration-run <mlflow run id>
```

Set `CXV_SESSION`, `CXV_TASK`, `CXV_PR` so the gate run is tagged.

## Exit codes

- 0: all checks passed. The JSON has `version`, `gate_run_id`, `rerun`. Alias `candidate` points at the version.
- 2: a check failed (`decision` lists them). The gate run `gate-C` records it (`cxv.gate.pass=false`); nothing is registered.
- 3: refused. Either the precondition (experiment-only, unapproved, partial, unfinished, not pushed), evidence that belongs to another model or rule (the message names it), or checks not evaluated (missing IFEval result, incomplete L2, `null` brand-swap gate). Fix the input and re-run.
- 1: error (unreadable file, tracking failure).

Typer usage errors (a missing flag) also exit 2.

## After a pass

`cxv.gate.run_id`, `cxv.train.run_id`, `cxv.adapter_path` and `cxv.filter_version` are tags of the model version; publish and serve read them. The report `gate/report.json` records the L2 baseline (stock or run) and the filter version certified. Re-running is safe: the same sha registers nothing and keeps the gate run.

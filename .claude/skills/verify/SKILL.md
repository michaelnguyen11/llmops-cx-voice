---
name: verify
description: Run CX Voice for real to confirm a change works - the full check, a small local data build, and the acceptance checks on a finished build. Use before saying a data, label or build change is done.
---

# Verify a change in CX Voice

Tests passing is step one, not the proof. Prove the change on a real (small) run, and show the
numbers.

## 1. The check (always)

```bash
bash scripts/check.sh            # lint, mypy, CPU tests; fake settings; ~6 min on 8 workers
```

It must exit 0. `CXV_CHECK_WORKERS` sets the pytest workers; keep it at 8 or less on the GB10,
where memory is shared with the GPU and an out-of-memory error hangs the machine.

## 2. A small real build (data, label, grounded changes)

Run from the main checkout: it needs the real `.env` (mode 600) and network access to the
source datasets. Never copy `.env` anywhere.

```bash
out="$(uv run --no-sync python -c 'from cx_voice.common.env import resolve_runs_dir as r; print(r())')/verify-$(date +%Y%m%d-%H%M%S)"
uv run cxv data build --config configs/data/grounded-pilot.yaml \
  --no-publish --no-score --no-label --limit 5 --out-dir "$out"
```

- `--no-publish` is required: without it the build pushes to the HF Hub.
- `--no-score --no-label` make no `claude` call. For a label change, use `--label-limit 20`
  instead of `--no-label` (judge calls on the subscription; drop `--no-score` only if the change
  is about scoring).
- Look at `$out/manifest.json`: `build.stages` (counts per stage), `build.drops`, and for a
  grounded build `build.grounded` (retrieval, and `label` when labelled). Quote the numbers that
  show your change working.
- The build opens an MLflow run in experiment `cx-voice` when the server is up. Set
  `CXV_SESSION`, `CXV_TASK` and `CXV_PR` first so the run is tagged, and quote the run id.

## 3. Acceptance checks on a finished build

```bash
CXV_ACCEPT_BUILD_DIR="$out" CXV_ACCEPT_RUN_ID=<mlflow run id> uv run pytest tests/acceptance -v
```

Skipped tests mean an env var is missing, not a pass.

## Never, while verifying

- No `cxv publish`, `cxv data approve`, `cxv gate`, `cxv serve set-stage`, or a build without
  `--no-publish`: they change the Hub, MLflow aliases or the approval record, and only the owner
  decides those.
- No `--label-all` or full scoring run without the owner's go-ahead in this conversation: hours
  of judge calls.
- GPU work only through `cxv queue`, and ask before a job over 2 hours.
- If something is blocked or unreachable, say so; don't work around it.

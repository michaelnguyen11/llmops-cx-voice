#!/usr/bin/env bash
# Rollback drill (task 5.2, spec 7: rollback in under 5 minutes).
# Usage: scripts/gb10/serve-rollback-drill.sh <previous vK> <current vK>
# Runs `cxv serve set-stage uat <previous>` then `... uat <current>`, prints both duration_s and
# fails if either is >= 300 s. Each command records an MLflow run (serve-set-stage-uat-<vK>).
# Needs a GPU, Docker, the MLflow server and the Hub: run it on the GB10 with no job queued.
set -euo pipefail

limit=300
[[ $# -eq 2 ]] || { echo "usage: $0 <previous vK> <current vK>" >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

stage() {
  local out
  out="$(uv run cxv serve set-stage uat "$1" --task 5.2)" || { echo "set-stage uat $1 failed: $out" >&2; return 1; }
  printf '%s' "$out"
}

duration() { python3 -c 'import json,sys; print(json.load(sys.stdin)["duration_s"])'; }

first="$(stage "$1")"; d1="$(duration <<< "$first")"
second="$(stage "$2")"; d2="$(duration <<< "$second")"
echo "rollback to $1: ${d1} s (run $(python3 -c 'import json,sys; print(json.load(sys.stdin)["run_id"])' <<< "$first"))"
echo "restore  to $2: ${d2} s (run $(python3 -c 'import json,sys; print(json.load(sys.stdin)["run_id"])' <<< "$second"))"
python3 - "$d1" "$d2" "$limit" <<'PY'
import sys
d1, d2, limit = (float(x) for x in sys.argv[1:4])
bad = [d for d in (d1, d2) if d >= limit]
sys.exit(f"FAIL: {bad} s >= {limit:.0f} s" if bad else 0)
PY
echo "PASS: both under ${limit} s"

#!/usr/bin/env bash
# Rollback drill (task 5.2, spec 7: rollback in under 5 minutes).
# Usage: scripts/gb10/serve-rollback-drill.sh <previous vK> <current vK>
# Runs `cxv serve set-stage uat <previous>` then `... uat <current>`, times each leg by wall clock
# (`date +%s`), prints both times and the reported duration_s, and fails if either leg is >= 300 s
# or if the first leg was a cold download (the previous weights must already be in the HF cache,
# otherwise it measures a download, not a rollback). Each command records an MLflow run
# (serve-set-stage-uat-<vK>). Needs a GPU, Docker, MLflow and the Hub: run it on the GB10 with no
# job queued.
set -euo pipefail

limit=300
[[ $# -eq 2 ]] || { echo "usage: $0 <previous vK> <current vK>" >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

field() { python3 -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"; }

# leg TAG: sets LEG_JSON and LEG_WALL (seconds, wall clock)
leg() {
  local t0 t1
  t0="$(date +%s)"
  LEG_JSON="$(uv run cxv serve set-stage uat "$1" --task 5.2)" || { echo "set-stage uat $1 failed: ${LEG_JSON:-}" >&2; return 1; }
  t1="$(date +%s)"
  LEG_WALL=$((t1 - t0))
}

leg "$1"; first="$LEG_JSON"; w1="$LEG_WALL"
leg "$2"; second="$LEG_JSON"; w2="$LEG_WALL"
echo "rollback to $1: wall ${w1} s, duration_s $(field duration_s <<< "$first"), cold_download $(field cold_download <<< "$first"), run $(field run_id <<< "$first")"
echo "restore  to $2: wall ${w2} s, duration_s $(field duration_s <<< "$second"), cold_download $(field cold_download <<< "$second"), run $(field run_id <<< "$second")"
if [[ "$(field cold_download <<< "$first")" == "True" ]]; then
  echo "FAIL: the first leg was a cold download of $1: serve it once, then rerun the drill" >&2
  exit 1
fi
for w in "$w1" "$w2"; do
  if (( w >= limit )); then echo "FAIL: a leg took ${w} s >= ${limit} s" >&2; exit 1; fi
done
echo "PASS: both legs under ${limit} s"

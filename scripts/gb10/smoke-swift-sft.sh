#!/usr/bin/env bash
# R.8 smoke: `swift sft` 10 steps on Qwen3.5-0.8B with 50 rows, through `cxv queue`, logged to
# the MLflow experiment from .env (cx-voice). Synthetic rows; nothing is pushed to the Hub.
# Usage: scripts/gb10/smoke-swift-sft.sh      (CXV_DOCKER_CMD="sg docker -c" if the session
#        lacks the docker group)
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS_DIR=$(uv run python -c "from cx_voice.common.env import load_settings; print(load_settings().cxv_runs_dir)")
RUN="smoke-sft-$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$RUNS_DIR/$RUN"
mkdir -p "$OUT"
uv run python - "$OUT/data.jsonl" <<'PY'
import json, random, sys
random.seed(42)
issues = ["my order hasn't arrived", "I was charged twice", "I can't log in", "the app keeps crashing",
          "I want to change my plan", "my refund is late", "the license key doesn't work"]
replies = ["Sorry about that. Can you send me the order number so I can check where it is?",
           "Thanks for flagging it. I can see both charges, and I've started a refund for the second one.",
           "Let's sort that out. Are you getting an error message, or does the page just reload?",
           "That's annoying, sorry. Which version are you on? Updating usually fixes this one.",
           "Happy to help. Which plan would you like to move to?",
           "I checked, and it was sent on Monday. Banks can take 3-5 days, so it should land by Friday.",
           "Could you paste the key here? I'll check whether it's been activated on another device."]
with open(sys.argv[1], "w") as f:
    for i in range(50):
        k = random.randrange(len(issues))
        row = {"messages": [{"role": "user", "content": f"Hi, {issues[k]}."},
                            {"role": "assistant", "content": replies[k]}],
               "id": f"smoke:{i}", "source": "smoke", "license": "CC0-1.0"}
        f.write(json.dumps(row) + "\n")
PY
echo "run: $RUN  output: $OUT"
# `worker --once` drains the WHOLE queue, so refuse to start it if other jobs are waiting.
# If the cxv-queue user service is running it picks the job up; we only poll.
USE_SERVICE=0
if systemctl --user is-active --quiet cxv-queue 2>/dev/null; then
  USE_SERVICE=1
else
  OTHERS=$(uv run cxv queue list | python3 -c "import json,sys; print(sum(j['status'] in ('queued','running') for j in json.load(sys.stdin)['jobs']))")
  [[ "$OTHERS" == "0" ]] || { echo "refusing: $OTHERS other job(s) queued/running; --once would run them all"; exit 2; }
fi
# One run per job: create it here and hand it to the job, so the ms-swift loss curves (HF MLflow
# callback) and the queue record (wait, run time, memory, GPU) land in the same MLflow run.
MLFLOW_RUN_ID=$(MLFLOW_DISABLE_AGENT_HINT=1 uv run python -c "
import sys
from cx_voice.common.env import load_settings
from cx_voice.common.tracking import Tracker
print(Tracker(load_settings()).create_child_run(sys.argv[1]))" "$RUN") \
  || { echo "cannot create the MLflow run (see the error above)" >&2; exit 1; }
[[ -n "$MLFLOW_RUN_ID" ]] || { echo "MLflow run id is empty" >&2; exit 1; }
export MLFLOW_RUN_ID
# If the script exits before the job finished, do not leave the run RUNNING.
JOB_FINISHED=0
close_run() {
  [[ "$JOB_FINISHED" == 1 ]] && return 0
  MLFLOW_DISABLE_AGENT_HINT=1 uv run python -c "
import sys
from cx_voice.common.env import load_settings
from cx_voice.common.tracking import Tracker
Tracker(load_settings()).fail_run_if_running(sys.argv[1])" "$MLFLOW_RUN_ID" \
    || echo "warning: could not end MLflow run $MLFLOW_RUN_ID" >&2
}
trap close_run EXIT
echo "mlflow run: $MLFLOW_RUN_ID"
SUBMIT=$(uv run cxv queue submit --image swift -- \
  swift sft configs/swift/smoke/sft-qwen35-0.8b.yaml \
  --dataset "$OUT/data.jsonl" --output_dir "$OUT/out" --add_version false --run_name "$RUN")
JOB=$(printf '%s' "$SUBMIT" | python3 -c "import json,sys; print(json.load(sys.stdin)['job_id'])")
echo "job: $JOB"
if [[ "$USE_SERVICE" == 1 ]]; then
  while :; do
    ST=$(uv run cxv queue status "$JOB" | python3 -c "import json,sys; print(json.load(sys.stdin)['status'])")
    case "$ST" in done|failed|cancelled) break ;; esac
    sleep 10
  done
else
  uv run cxv queue worker --once || true
fi
JOB_FINISHED=1  # the queue worker ended the job; it also closes the run
uv run cxv queue status "$JOB" | python3 -c "
import json, sys
j = json.load(sys.stdin)
print(json.dumps({k: j.get(k) for k in ('status', 'exit_code', 'note', 'peak_used_gb')}))
sys.exit(0 if j.get('status') == 'done' else 1)"

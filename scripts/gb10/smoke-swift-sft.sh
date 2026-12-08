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
JOB=$(uv run cxv queue submit --image swift -- \
  swift sft configs/swift/smoke/sft-qwen35-0.8b.yaml \
  --dataset "$OUT/data.jsonl" --output_dir "$OUT/out" --add_version false --run_name "$RUN")
echo "$JOB"
uv run cxv queue worker --once
uv run cxv queue list | tail -1
echo "run: $RUN  output: $OUT"

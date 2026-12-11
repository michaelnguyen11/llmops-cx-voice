#!/usr/bin/env bash
# Build and verify the ms-swift image on the GB10 (ADR-012, runbook ms-swift-spike.md step 0).
# Usage: scripts/gb10/install-ms-swift.sh            # build + verify
#        SKIP_BUILD=1 scripts/gb10/install-ms-swift.sh   # verify only
set -euo pipefail
cd "$(dirname "$0")/../.."

IMAGE=${IMAGE:-cx-voice-swift:latest}
# Single source of truth for the base image: ARG VLLM_BASE in docker/swift.Dockerfile.
VLLM_BASE=${VLLM_BASE:-$(sed -n 's/^ARG VLLM_BASE=//p' docker/swift.Dockerfile)}
[[ -n "$VLLM_BASE" ]] || { echo "cannot read ARG VLLM_BASE from docker/swift.Dockerfile"; exit 1; }
HF_CACHE=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p "$HF_CACHE"

[[ "$(uname -m)" == "aarch64" ]] || { echo "expected aarch64 (GB10), got $(uname -m)"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if [[ -z "${SKIP_BUILD:-}" ]]; then
  docker pull "$VLLM_BASE"
  echo "base digest: $(docker inspect --format '{{index .RepoDigests 0}}' "$VLLM_BASE")"
  docker build -f docker/swift.Dockerfile --build-arg VLLM_BASE="$VLLM_BASE" -t "$IMAGE" .
fi

# Free page cache first: vLLM on unified memory can OOM at startup otherwise (NGC vLLM notes).
sync && (echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || echo "note: page cache not dropped (needs passwordless sudo)")

docker run -i --rm --gpus all --ipc=host "$IMAGE" python - <<'PY'
import importlib.metadata as md, torch
cap = torch.cuda.get_device_capability()
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0), "cap", cap)
for pkg in ("ms-swift", "vllm", "transformers", "peft", "trl", "accelerate", "deepspeed", "flash-attn", "triton", "mlflow-skinny",
            "flash-linear-attention", "fla-core", "causal-conv1d"):
    try:
        print(f"{pkg:14s}", md.version(pkg))
    except md.PackageNotFoundError:
        print(f"{pkg:14s}", "-")
assert cap == (12, 1), f"expected sm_121, got {cap}"
import swift  # noqa: F401
from swift.template.templates import qwen4_moe  # noqa: F401  Qwen4 template present
from transformers import AutoConfig
try:
    AutoConfig.for_model("qwen4_moe")
    print("transformers knows qwen4_moe: yes")
except Exception as e:  # remote code path is the fallback
    print("transformers knows qwen4_moe: no (", type(e).__name__, ") -> needs trust_remote_code or a newer transformers")
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().abs().mean()) > 0)
PY

# vLLM smoke: tiny generation with Qwen3.5-0.8B (downloads ~2 GB into the HF cache).
# Run as the invoking user so the shared HF cache stays user-owned (jobs run with --user too).
docker run -i --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp/home \
  -e HF_HOME=/hf -v "$HF_CACHE:/hf" \
  "$IMAGE" bash -c 'cat > /tmp/vllm_smoke.py && python /tmp/vllm_smoke.py' <<'PY'
# Written to a file first: vLLM spawns its engine process, and spawn re-imports __main__ by path.
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM("Qwen/Qwen3.5-0.8B", gpu_memory_utilization=0.3, max_model_len=2048, enforce_eager=True)
    out = llm.generate(["Say hi to a customer in five words."], SamplingParams(max_tokens=16, temperature=0))
    print("vLLM ok:", out[0].outputs[0].text.strip())
PY
# Qwen3.5 Gated DeltaNet fast path (R.8): transformers must resolve fla + causal_conv1d, and the
# kernels must match the torch fallbacks within bf16 noise on sm_121.
parity=$(docker run -i --rm --gpus all --ipc=host -v "$PWD/scripts/gb10:/scripts:ro" "$IMAGE" \
  python /scripts/kernel_parity.py --ops)
echo "$parity" | grep '^PARITY '
echo "$parity" | python3 -c '
import json, sys
got = {}
for line in sys.stdin:
    if line.startswith("PARITY "):
        rec = json.loads(line[7:]); got[rec.pop("check")] = rec
fp, ops = got.get("fast_path", {}), got.get("ops", {})
assert fp and all(fp.values()), f"Gated DeltaNet fast path not resolved: {fp}"
assert ops and max(ops.values()) < 0.03, f"kernel parity off: {ops}"
print("Gated DeltaNet fast path: ok", ops)'

echo "OK: record the versions above in docs/runbooks/gb10-notes.md"

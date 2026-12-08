#!/usr/bin/env bash
# Build and verify the ms-swift image on the GB10 (ADR-012, runbook ms-swift-spike.md step 0).
# Usage: scripts/gb10/install-ms-swift.sh            # build + verify
#        SKIP_BUILD=1 scripts/gb10/install-ms-swift.sh   # verify only
set -euo pipefail
cd "$(dirname "$0")/../.."

IMAGE=${IMAGE:-cx-voice-swift:latest}
VLLM_BASE=${VLLM_BASE:-nvcr.io/nvidia/vllm:26.09-py3}

[[ "$(uname -m)" == "aarch64" ]] || { echo "expected aarch64 (GB10), got $(uname -m)"; exit 1; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if [[ -z "${SKIP_BUILD:-}" ]]; then
  docker pull "$VLLM_BASE"
  echo "base digest: $(docker inspect --format '{{index .RepoDigests 0}}' "$VLLM_BASE")"
  docker build -f docker/swift.Dockerfile --build-arg VLLM_BASE="$VLLM_BASE" -t "$IMAGE" .
fi

# Free page cache first: vLLM on unified memory can OOM at startup otherwise (NGC vLLM notes).
sync && (echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null || true)

docker run --rm --gpus all --ipc=host "$IMAGE" python - <<'PY'
import importlib.metadata as md, torch
cap = torch.cuda.get_device_capability()
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0), "cap", cap)
for pkg in ("ms-swift", "vllm", "transformers", "peft", "accelerate", "deepspeed", "flash-attn", "mlflow-skinny"):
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
docker run --rm --gpus all --ipc=host -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
  "$IMAGE" python - <<'PY'
from vllm import LLM, SamplingParams
llm = LLM("Qwen/Qwen3.5-0.8B", gpu_memory_utilization=0.3, max_model_len=2048, enforce_eager=True)
out = llm.generate(["Say hi to a customer in five words."], SamplingParams(max_tokens=16, temperature=0))
print("vLLM ok:", out[0].outputs[0].text.strip())
PY
echo "OK: record the versions above in docs/runbooks/gb10-notes.md"

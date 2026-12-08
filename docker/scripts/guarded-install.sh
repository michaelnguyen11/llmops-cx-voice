#!/usr/bin/env bash
# Run an install command and fail the build if it changes torch or triton. [0.2]
# The NGC torch/triton builds are the only ones known to work on sm_121; a resolver that
# swaps them for PyPI wheels must break the build, not the first training run.
# Usage: cxv-guarded-install <command> [args...]
set -euo pipefail

BASELINE=/opt/cxv/torch-triton.baseline

probe() {
    python -c 'import torch,triton;print(torch.__version__, triton.__version__)'
}

before="$(probe)"
echo "[cxv-guard] before: ${before}"
"$@"
after="$(probe)"
echo "[cxv-guard] after:  ${after}"

if [[ "${before}" != "${after}" ]]; then
    echo "[cxv-guard] FAIL: torch/triton changed: '${before}' -> '${after}'" >&2
    exit 1
fi
if [[ -f "${BASELINE}" ]] && [[ "$(cat "${BASELINE}")" != "${after}" ]]; then
    echo "[cxv-guard] FAIL: torch/triton differ from the NGC baseline '$(cat "${BASELINE}")'" >&2
    exit 1
fi

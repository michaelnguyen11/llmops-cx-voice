#!/usr/bin/env bash
# Build cx-voice-swift:eval FROM the pinned cx-voice-swift image id (task 4.1, IFEval via swift eval).
# Usage: scripts/gb10/build-eval-image.sh
#   SWIFT_IMAGE_ID=sha256:... to pin another training image (default: the one checked below).
# The training image is never rebuilt or retagged: training stays bit-identical.
set -euo pipefail
cd "$(dirname "$0")/../.."

# cx-voice-swift:latest at ms-swift 93e0f54, built 2026-12-11 (docs/runbooks/gb10-notes.md).
EXPECTED=${SWIFT_IMAGE_ID:-sha256:ddd1e19bc68b60de0b3c5bdeb5a981f039319ab2e605dce50a8dc62cbdad4332}
DOCKER=${CXV_DOCKER_CMD:-}
# With CXV_DOCKER_CMD="sg docker -c" the docker command goes as ONE shell-quoted string.
d() { if [[ -n "$DOCKER" ]]; then $DOCKER "docker $(printf '%q ' "$@")"; else docker "$@"; fi; }

actual=$(d image inspect --format '{{.Id}}' cx-voice-swift:latest)
if [[ "$actual" != "$EXPECTED" ]]; then
  echo "cx-voice-swift:latest is $actual, expected $EXPECTED: refusing (set SWIFT_IMAGE_ID to pin another)" >&2
  exit 1
fi
pin="cx-voice-swift:pin-${EXPECTED#sha256:}"; pin=${pin:0:31}
d tag "$EXPECTED" "$pin"
# Empty build context (the Dockerfile on stdin): nothing of the repo, .env included, is sent.
d build --build-arg SWIFT_PIN="$pin" --build-arg SWIFT_IMAGE_ID="$EXPECTED" \
  -t cx-voice-swift:eval - < docker/swift-eval.Dockerfile
d image inspect --format 'eval image {{.Id}} base {{index .Config.Labels "org.cx-voice.base-image-id"}}' cx-voice-swift:eval
# Verify: evalscope + IFEval deps import, ms-swift's eval pipeline imports, no GPU needed.
d run -i --rm --entrypoint python cx-voice-swift:eval - <<'PY'
import importlib.metadata as md
import evalscope, langdetect, immutabledict, nltk
from evalscope.api.registry import BENCHMARK_REGISTRY
import swift.pipelines.eval.eval  # noqa: F401
nltk.data.find('tokenizers/punkt_tab')
assert 'ifeval' in BENCHMARK_REGISTRY
for p in ('ms-swift', 'vllm', 'torch', 'transformers', 'evalscope'):
    print(f'{p:13s}', md.version(p))
print('OK: eval image ready')
PY

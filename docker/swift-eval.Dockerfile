# Eval image (task 4.1): the pinned training image plus evalscope for `swift eval` (IFEval).
# Built FROM the exact local image id of cx-voice-swift:latest (tagged cx-voice-swift:pin-<id12>
# by scripts/gb10/build-eval-image.sh), so training keeps running on the unchanged image and
# eval differs only by the layers below. Never used for training, export or serving.
ARG SWIFT_PIN=cx-voice-swift:pin-unset
FROM ${SWIFT_PIN}
ARG SWIFT_IMAGE_ID=unset
LABEL org.cx-voice.base-image-id="${SWIFT_IMAGE_ID}"

# evalscope: ms-swift 93e0f54 requires evalscope>=1.0.0 (requirements/eval.txt); 1.15.1 checked
# 2026-12-14 with the swift pipeline import (swift/pipelines/eval/eval.py). IFEval needs langdetect
# and immutabledict (evalscope/benchmarks/ifeval/requirements.txt, instructions_registry.py).
# The base image's constraints (torch, vllm, transformers, triton, nvidia-*) stay pinned.
RUN pip freeze | sort > /opt/freeze-eval-before.txt \
 && pip install --no-cache-dir -c /opt/keep-constraints.txt \
      "evalscope==1.15.1" "langdetect==1.0.9" "immutabledict==4.3.1" \
 && pip freeze | sort > /opt/freeze-eval-after.txt
# IFEval counts sentences with nltk's punkt_tab; without it evalscope downloads it at run time.
RUN python -c "import nltk; nltk.download('punkt_tab', download_dir='/usr/local/share/nltk_data', quiet=True)" \
 && test -d /usr/local/share/nltk_data/tokenizers/punkt_tab
# Fail the build if any protected package changed (same rule as swift.Dockerfile).
RUN python - <<'PY'
import re
def parse(path):
    out = {}
    for line in open(path):
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:==|@)\s*(.+)$", line.strip())
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out
keep = {l.split("==")[0].lower().replace("_", "-") for l in open("/opt/keep-constraints.txt") if l.strip()}
assert keep and {"torch", "vllm", "transformers"} <= keep, f"keep list incomplete: {sorted(keep)}"
before, after = parse("/opt/freeze-eval-before.txt"), parse("/opt/freeze-eval-after.txt")
changed = sorted(k for k in keep | {"ms-swift", "peft", "trl", "accelerate", "datasets"} if before.get(k) != after.get(k))
assert not changed, f"protected packages changed: {changed}"
print("protected packages unchanged:", len(keep), "added:", sorted(after.keys() - before.keys()))
PY

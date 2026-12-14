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
# Additions only: fail the build if ANY package of the training image changed version or went
# away (tokenizers, jinja2, numpy, pydantic... shape vLLM inference and the chat template), or if
# a new package has a protected name (same rule as swift.Dockerfile).
RUN python - <<'PY'
import re
def parse(path):
    out = {}
    for line in open(path):
        m = re.match(r"^([A-Za-z0-9_.\-]+)\s*(?:==|@)\s*(.+)$", line.strip())
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out
before, after = parse("/opt/freeze-eval-before.txt"), parse("/opt/freeze-eval-after.txt")
assert len(before) > 100, f"freeze of the training image looks wrong: {len(before)} packages"
changed = sorted(k for k in before if before[k] != after.get(k))
assert not changed, f"training-image packages changed: {changed}"
protected = re.compile(r"^(torch|torchvision|torchaudio|vllm|flash[-_]attn|triton|xformers|transformers|nvidia-.*)$")
new_pkgs = sorted(after.keys() - before.keys())
bad = [k for k in new_pkgs if protected.match(k)]
assert not bad, f"new protected-named packages installed: {bad}"
print(f"training-image packages unchanged: {len(before)}; added: {new_pkgs}")
PY

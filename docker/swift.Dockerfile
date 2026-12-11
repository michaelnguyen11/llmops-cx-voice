# ms-swift image (ADR-012/013): SFT, OPSD, export and serving on the GB10 (arm64, sm_121).
# Base: NVIDIA's vLLM container, which ships torch + vLLM built for DGX Spark / GB10.
# Pinned by digest (26.09-py3, checked 2026-12-08); bump only with the owner's OK.
ARG VLLM_BASE=nvcr.io/nvidia/vllm:26.09-py3@sha256:557747337846eecf34486866f3d992383c6f8af869fdb0e365b5093fcaee02c2
FROM ${VLLM_BASE}

# ms-swift main with Qwen4 (qwen4_moe template); no release contains it yet. Bump deliberately.
# qwen_vl_utils: required by ms-swift's Qwen3.5/Qwen4 loaders (swift/model/models/qwen.py:1159;
# docs/source_en/BestPractices/Qwen3_8-Best-Practice.md:17).
ARG MS_SWIFT_REF=93e0f54f4866bc09569d69e2901989f675ffce25

WORKDIR /workspace
# Never let pip replace NVIDIA's builds. NGC records them as `pkg @ file:///...whl` and those
# wheels are gone from the image, so constraints are written as name==version from metadata.
# transformers is frozen too: vLLM was validated against NGC's version (ms-swift allows it).
RUN python - <<'PY' > /opt/keep-constraints.txt
import importlib.metadata as md, re
keep = re.compile(r"^(torch|torchvision|torchaudio|vllm|flash[-_]attn|triton|xformers|transformers|nvidia-.*)$", re.I)
for d in md.distributions():
    name = d.metadata["Name"]
    if name and keep.match(name):
        print(f"{name}=={d.version}")
PY
RUN pip freeze | sort > /opt/freeze-before.txt \
 && pip install --no-cache-dir -c /opt/keep-constraints.txt \
      "ms-swift @ git+https://github.com/modelscope/ms-swift.git@${MS_SWIFT_REF}" \
      "mlflow-skinny==3.18.0" \
      "qwen_vl_utils==0.0.14" \
      "flash-linear-attention==0.6.1" "fla-core==0.6.1"
# Qwen3.5 Gated DeltaNet fast path (R.8). Without these, transformers runs its torch fallbacks
# (modeling_qwen3_5.py, integrations/hub_kernels.py:822): ~1.8x slower SFT steps on the GB10.
# fla is pure Python + Triton. causal-conv1d has no aarch64 wheel, so it is built from source
# against the image's torch (no build isolation, so pip cannot pull another torch). Its setup.py
# hard-codes the -gencode list (sm_121 included with CUDA >= 13), so TORCH_CUDA_ARCH_LIST is unused.
# The compile uses ~8 cores and a lot of unified memory for ~7.5 min: build when the queue is idle.
# Parity and speed: scripts/gb10/kernel_parity.py, docs/runbooks/gb10-notes.md.
RUN MAX_JOBS=8 CAUSAL_CONV1D_FORCE_BUILD=TRUE \
    pip install --no-cache-dir --no-build-isolation -c /opt/keep-constraints.txt "causal-conv1d==1.7.0" \
 && pip freeze | sort > /opt/freeze-after.txt
# Fail the build if any protected package changed.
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
before, after = parse("/opt/freeze-before.txt"), parse("/opt/freeze-after.txt")
changed = sorted(k for k in keep if before.get(k) != after.get(k))
assert not changed, f"protected packages changed: {changed}"
protected = re.compile(r"^(torch|torchvision|torchaudio|vllm|flash[-_]attn|triton|xformers|transformers|nvidia-.*)$")
new_pkgs = sorted(k for k in after.keys() - before.keys() if protected.match(k.replace("_", "-")))
assert not new_pkgs, f"new protected-named packages installed: {new_pkgs}"
print("protected packages unchanged:", len(keep))
PY
RUN pip check || echo "pip check reported conflicts (see above); install-ms-swift.sh verifies what matters"

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

ENV CXV_IMAGE=swift \
    USE_HF=1 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

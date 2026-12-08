# ms-swift image (ADR-012): SFT + OPSD + vLLM rollouts on the GB10 (arm64, sm_121).
# Base: NVIDIA's vLLM container, which ships torch + vLLM built for DGX Spark / GB10.
# Same release (26.09, CUDA 13.4.1) as cx-voice-base. Pin the digest after the first pull:
#   docker buildx imagetools inspect nvcr.io/nvidia/vllm:26.09-py3
ARG VLLM_BASE=nvcr.io/nvidia/vllm:26.09-py3
FROM ${VLLM_BASE}

# ms-swift main with Qwen4 (qwen4_moe template); no release contains it yet. Bump deliberately.
ARG MS_SWIFT_REF=93e0f54f4866bc09569d69e2901989f675ffce25

WORKDIR /workspace
# Never let pip replace NVIDIA's torch / vLLM / flash-attn builds: freeze them as constraints.
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio|vllm|flash[-_]attn|triton|xformers|nvidia-)' \
      > /opt/keep-constraints.txt \
 && pip install --no-cache-dir -c /opt/keep-constraints.txt \
      "ms-swift @ git+https://github.com/modelscope/ms-swift.git@${MS_SWIFT_REF}" \
      "mlflow-skinny==3.18.0"
# Report (do not fail on) dependency conflicts; install-ms-swift.sh verifies what matters.
RUN pip check || true

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .

ENV CXV_IMAGE=swift \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

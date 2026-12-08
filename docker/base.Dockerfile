# NGC PyTorch 26.09 (torch 2.14.0a0+b2c75dd, CUDA 13.4.1), pinned by digest. [0.2]
# Multi-arch index digest; the arm64 manifest is
# sha256:307c449df7dabed6b36e017a2b2f2e45bdec9dc203b81507111315f1e971de6e.
# Do not move to 26.10+: they ship torch 2.15.0a0, which fails unsloth's torch<2.15.0.
# Build from the repo root: docker build -f docker/base.Dockerfile -t cx-voice-base:latest .
FROM nvcr.io/nvidia/pytorch:26.09-py3@sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

LABEL org.opencontainers.image.base.name="nvcr.io/nvidia/pytorch:26.09-py3" \
      org.opencontainers.image.base.digest="sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6" \
      org.opencontainers.image.title="cx-voice-base"

# CXV_CONTAINER_DIGEST is read by cx_voice.common.lineage. It records the NGC base digest;
# the digest of the derived image is not known at build time.
# UV_CONSTRAINT: uv ignores PIP_CONSTRAINT, so point it at the NGC constraint file explicitly.
ENV CXV_CONTAINER_DIGEST="nvcr.io/nvidia/pytorch:26.09-py3@sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6" \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_CONSTRAINT=/etc/pip/constraint.txt

# Record the NGC torch/triton versions; every later install is checked against them.
RUN mkdir -p /opt/cxv \
    && python -c 'import torch,triton;print(torch.__version__, triton.__version__)' \
       | tee /opt/cxv/torch-triton.baseline
COPY docker/scripts/guarded-install.sh /usr/local/bin/cxv-guarded-install

RUN cxv-guarded-install pip install uv==0.13.13

# flash-linear-attention: pure-Python Triton kernels (no aarch64 build) for Qwen3.5 gated
# DeltaNet. No [cuda] extra: it would pull torch/triton from PyPI. transformers is pinned
# here because FLA depends on it; sft and opd pin the same version.
RUN cxv-guarded-install uv pip install \
    flash-linear-attention==0.6.1 fla-core==0.6.1 transformers==5.17.0

# Test runner for `pytest -m smoke` inside the images (same versions as uv.lock).
RUN cxv-guarded-install uv pip install pytest==9.2.0 psutil==7.2.2

WORKDIR /workspace
COPY pyproject.toml README.md ./
COPY src ./src

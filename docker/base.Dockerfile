# NGC PyTorch ARM64 base for the GB10. Pin the exact tag and digest in task 0.2.
FROM nvcr.io/nvidia/pytorch:REPLACE_WITH_TAG
ENV PIP_NO_CACHE_DIR=1 UV_SYSTEM_PYTHON=1
RUN pip install uv
# flash-linear-attention: needed for Qwen3.5/Qwen4 hybrid attention speed
RUN pip install flash-linear-attention
WORKDIR /workspace
COPY pyproject.toml README.md ./
COPY src ./src

# SFT image: Unsloth voice LoRA. Never install the `opd` extra here. [0.2]
FROM cx-voice-base:latest

# GGUF converter sources come from this unslothai/llama.cpp release (Gemma 4 needs >= b8637).
# Unsloth still downloads them at export time; baking them into the image is an M5 TODO.
ENV UNSLOTH_LLAMA_CPP_CONVERTER_TAG=b13042-mix-589382b

# Versions are pinned in pyproject.toml (extra `sft`). xformers is not a dependency on aarch64.
RUN cxv-guarded-install uv pip install -e ".[data,eval,sft]"

RUN python -c "import importlib.util, sys; \
sys.exit('xformers must not be installed in the sft image') if importlib.util.find_spec('xformers') else None"

# Tells tests/smoke which image they run in.
ENV CXV_IMAGE=sft

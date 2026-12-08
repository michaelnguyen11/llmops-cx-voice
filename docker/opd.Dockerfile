# OPD image: TRL DistillationTrainer. No Unsloth here: importing it patches TRL classes. [0.2]
FROM cx-voice-base:latest

# Versions are pinned in pyproject.toml (extra `opd`).
RUN cxv-guarded-install uv pip install -e ".[data,eval,opd]"

# Fail if unsloth is importable. A spec check is used rather than `import unsloth`, because
# an installed unsloth can fail to import without a GPU at build time and hide itself.
RUN python -c "import importlib.util, sys; \
found = [m for m in ('unsloth', 'unsloth_zoo') if importlib.util.find_spec(m)]; \
sys.exit(f'unsloth must not be installed in the opd image: {found}') if found else None"

# Tells tests/smoke which image they run in.
ENV CXV_IMAGE=opd

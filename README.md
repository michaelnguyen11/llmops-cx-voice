# llmops-cx-voice

**CX Voice** is the AI Platform team's LLMOps loop that fine-tunes an open-weight model so Ozzy replies like a skilled human CX agent, not a generic assistant. It runs on one Dell Pro Max GB10.

**Loop:** dataset pipeline → Unsloth SFT voice teacher → TRL on-policy distillation → L1/L2/L3 evaluation gates → Hugging Face Hub + MLflow aliases → Ollama → UAT feedback → next dataset version.

**Stack:** Hugging Face Hub (datasets, models) · Unsloth + TRL/PEFT (fine-tuning) · Self-hosted MLflow 3 (runs, registry, traces) · Ollama (local serving).

**Status:** Phase −1 — proving the full loop on public datasets.

## Documentation

- [Product vision](docs/product/product-vision.md)
- [Product requirements](docs/product/prd.md)
- [Architecture design](docs/architecture/architecture.md)
- [Technical specification](docs/specs/specification.md)
- [Implementation plan](docs/plans/implementation-plan.md)
- [Workstreams and Claude Code handoff](docs/plans/workstreams.md)

## Getting started (GB10)

Everything runs as your own user. The only root steps are joining the `docker` group and
disabling the system Ollama service; both are one-time.

### How the pieces run

| What | Where | Why |
|---|---|---|
| `cxv` CLI, queue worker, lint/tests, CPU data steps | local conda env `cx-voice` + `uv` | light and fast; the worker must see host memory and start containers |
| SFT and OPD training (GPU) | Docker images `cx-voice-sft`, `cx-voice-opd`, launched by `cxv queue` | NGC PyTorch tested on ARM64/sm_121; Unsloth and the OPD stack never share an image |
| MLflow + PostgreSQL, Ollama | Docker Compose (`deploy/mlflow`, `deploy/ollama`) | always-on services, data under `~/.local/share/cx-voice`, no sudo |

### 1. One-time host setup

```bash
sudo usermod -aG docker "$USER"          # then log out and back in
sudo systemctl disable --now ollama       # only if Ollama was installed as a system service
loginctl enable-linger "$USER"            # keep the user-level queue worker running after logout
```

Why disable the system Ollama: the queue stops Ollama before every GPU job (one GPU, one
job). It controls the Compose Ollama without sudo, but cannot stop a root service, so it
refuses jobs while anything answers on port 11434.

### 2. Python environment

```bash
conda create -n cx-voice -c conda-forge --override-channels python=3.12 -y
conda activate cx-voice
pip install uv
make setup        # uv sync --extra dev
make lint test    # ruff + mypy strict + unit/contract tests (no GPU)
```

### 3. Secrets and settings

```bash
cp .env.example .env && chmod 600 .env    # loading refuses a group/other-readable .env
```

Fill `HF_TOKEN` and `HF_ORG` (an organization or your username). Generate random values
for `POSTGRES_PASSWORD`, `MLFLOW_AUTH_ADMIN_PASSWORD`, `MLFLOW_FLASK_SERVER_SECRET_KEY`,
`MLFLOW_TRACKING_PASSWORD` and `CXV_PSEUDONYM_SALT`, for example
`python -c "import secrets; print(secrets.token_urlsafe(32))"`. Never commit `.env` or
paste its values anywhere. Details: [secrets and tracking](docs/runbooks/secrets-and-tracking.md).

### 4. Services

```bash
make mlflow-up      # PostgreSQL + MLflow on http://127.0.0.1:5000
make ollama-up      # Ollama on http://127.0.0.1:11434 (GPU)
```

Then create the `cx-voice` MLflow user and grant it the `cx-voice` experiment, and add the
nightly backup to your crontab: see [MLflow runbook](docs/runbooks/mlflow.md). From a
laptop, open the UI through a tunnel: `ssh -L 5000:127.0.0.1:5000 <gb10>`.

### 5. Training images

```bash
docker build -f docker/base.Dockerfile -t cx-voice-base:latest .
docker build -f docker/sft.Dockerfile  -t cx-voice-sft:latest .
docker build -f docker/opd.Dockerfile  -t cx-voice-opd:latest .
```

The base image is NGC PyTorch 26.09 pinned by digest; the build fails if a later install
changes torch or triton. Notes: [GB10 notes](docs/runbooks/gb10-notes.md).

### 6. GPU work goes through the queue

```bash
bash deploy/systemd/install.sh            # user-level cxv-queue worker (systemctl --user)
uv run cxv queue submit --image sft -- python -m pytest -m smoke -s -p no:cacheprovider tests/smoke
uv run cxv queue submit --image opd -- python -m pytest -m smoke -s -p no:cacheprovider tests/smoke
uv run cxv queue list
```

`--image` builds the `docker run` for you: job label, your uid, memory cap, allowlisted env
only, image id and git commit recorded for lineage. The memory watchdog kills a job before
free memory falls below `CXV_MEM_FLOOR_GB` (default 18 GiB); an out-of-memory hangs the
whole GB10, so never start GPU work outside the queue. Details:
[queue and watchdog](docs/runbooks/queue-and-watchdog.md).

### 7. The loop

`make data` → `make sft` → `make opd` → `make gate` → `make publish` → `make serve VK=vN` → `make uat`
(see `uv run cxv --help`). Most of these are still being built (M1 onward).

Each step and its acceptance criteria are in the [specification](docs/specs/specification.md);
work is tracked by task ID in the [implementation plan](docs/plans/implementation-plan.md).

Claude Code: project rules are in [CLAUDE.md](CLAUDE.md); subagents (Opus / Sonnet / Haiku by task complexity) are in `.claude/agents/`.

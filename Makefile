.PHONY: setup lint test data sft opd gate publish serve uat mlflow-up mlflow-down mlflow-logs mlflow-backup ollama-up ollama-down ollama-logs

setup:            ## Create the dev environment
	uv sync --extra dev

lint:             ## Ruff + mypy
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run mypy src

test:             ## Unit and contract tests (no GPU)
	uv run pytest -m "not gpu and not smoke"

data:             ## Build a dataset version
	uv run cxv data build --config configs/data/phase-minus-1.yaml

# GPU jobs go through the queue; the worker (`cxv queue worker`) builds the docker run (ADR-011).
sft:              ## Queue the voice LoRA job (sft container)
	uv run cxv queue submit --image sft -- cxv train sft --model configs/models/gemma4-e4b.yaml --config configs/train/sft.yaml

opd:              ## Queue the student LoRA job (opd container)
	uv run cxv queue submit --image opd -- cxv train opd --model configs/models/gemma4-e4b.yaml --config configs/train/opd.yaml

gate:             ## L1 + L2 gate on the latest candidate
	uv run cxv gate run --config configs/gates/thresholds.yaml

publish:          ## Merge, GGUF, push
	uv run cxv publish

serve:            ## Point Ollama at the uat model: make serve VK=v3
	@test -n "$(VK)" || { echo "usage: make serve VK=vN (a model version, not 'latest')" >&2; exit 2; }
	uv run cxv serve set-stage uat $(VK)

uat:              ## Run the UAT app
	uv run uvicorn uat.app:app --host 127.0.0.1 --port 8080

# MLflow stack (task 0.7, ADR-009). deploy/mlflow/ctl.sh refuses to run if .env is missing or
# not mode 600, then calls `docker compose --env-file .env -f deploy/mlflow/compose.yaml ...`.
mlflow-up:        ## Create data dirs (0700) and start MLflow + Postgres (127.0.0.1:5000)
	deploy/mlflow/ctl.sh up

mlflow-down:      ## Stop the MLflow stack (data is kept)
	deploy/mlflow/ctl.sh down

mlflow-logs:      ## Follow MLflow + Postgres logs
	deploy/mlflow/ctl.sh logs

mlflow-backup:    ## pg_dump both DBs + artifacts tar into MLFLOW_BACKUP_DEST
	deploy/mlflow/ctl.sh backup

# Ollama (task 0.5): user-level compose service, same .env checks as the MLflow targets.
ollama-up:        ## Start Ollama in Docker (127.0.0.1:11434, GPU)
	deploy/ollama/ctl.sh up

ollama-down:      ## Remove the Ollama container (models are kept)
	deploy/ollama/ctl.sh down

ollama-logs:      ## Follow Ollama logs
	deploy/ollama/ctl.sh logs

.PHONY: setup setup-data lint test swift-image data sft opsd gate publish serve serve-up serve-down serve-logs uat mlflow-up mlflow-down mlflow-logs mlflow-backup

setup:            ## Create the host dev environment (no ms-swift on the host)
	uv sync --extra dev

setup-data:       ## setup + the data extra (Presidio, spaCy model, lingua...) that `cxv data build` needs
	uv sync --extra dev --extra data

lint:             ## Ruff + mypy
	uv run ruff check src tests plugins scripts
	uv run ruff format --check src tests plugins scripts
	uv run mypy src

test:             ## CPU unit + contract tests
	uv run pytest -m "not gpu and not smoke"

swift-image:      ## Build and verify the ms-swift image on the GB10 (docker/swift.Dockerfile)
	scripts/gb10/install-ms-swift.sh

data:             ## Build a dataset version (config lands in R.4)
	uv run cxv data build --config configs/data/phase-minus-1.yaml

# Training is ms-swift (configs/swift/*.yaml); `cxv train run` adds lineage and queues the job.
sft:              ## Voice LoRA: make sft DATA=v1
	@test -n "$(DATA)" || { echo "usage: make sft DATA=vN" >&2; exit 2; }
	uv run cxv train run configs/swift/sft-qwen35-4b.yaml --data $(DATA)

opsd:             ## On-policy self-distillation: make opsd DATA=v1 ADAPTER=<voice adapter>
	@test -n "$(DATA)" -a -n "$(ADAPTER)" || { echo "usage: make opsd DATA=vN ADAPTER=<ref>" >&2; exit 2; }
	uv run cxv train run configs/swift/opsd-qwen35-4b.yaml --data $(DATA) --adapter $(ADAPTER)

gate:             ## L1 + L2 gate: make gate CANDIDATE=<ref>
	@test -n "$(CANDIDATE)" || { echo "usage: make gate CANDIDATE=<ref>" >&2; exit 2; }
	uv run cxv gate run --candidate $(CANDIDATE)

publish:          ## swift export (merge) + Hub push of the candidate at tag vK
	uv run cxv publish

serve:            ## Serve a version as uat: make serve VK=v3
	@test -n "$(VK)" || { echo "usage: make serve VK=vN" >&2; exit 2; }
	uv run cxv serve set-stage uat $(VK)

# deploy/serve/ lands in R.3.
serve-up:         ## Start cx-voice-serve (swift deploy, 127.0.0.1:8000)
	deploy/serve/ctl.sh up

serve-down:       ## Stop cx-voice-serve
	deploy/serve/ctl.sh down

serve-logs:       ## Follow cx-voice-serve logs
	deploy/serve/ctl.sh logs

uat:              ## Run the UAT app (lands in M6)
	uv run uvicorn uat.app:app --host 127.0.0.1 --port 8080

# MLflow stack (ADR-009). deploy/mlflow/ctl.sh refuses to run without a mode-600 .env.
mlflow-up:        ## Start MLflow + Postgres (127.0.0.1:5000)
	deploy/mlflow/ctl.sh up

mlflow-down:      ## Stop the MLflow stack (data is kept)
	deploy/mlflow/ctl.sh down

mlflow-logs:      ## Follow MLflow + Postgres logs
	deploy/mlflow/ctl.sh logs

mlflow-backup:    ## pg_dump both DBs + artifacts tar into MLFLOW_BACKUP_DEST
	deploy/mlflow/ctl.sh backup

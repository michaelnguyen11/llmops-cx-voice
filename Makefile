.PHONY: setup lint test data sft opd gate publish serve uat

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

sft:              ## Voice LoRA (run inside the sft container)
	uv run cxv train sft --model configs/models/gemma4-e4b.yaml --config configs/train/sft.yaml

opd:              ## Student LoRA (run inside the opd container)
	uv run cxv train opd --model configs/models/gemma4-e4b.yaml --config configs/train/opd.yaml

gate:             ## L1 + L2 gate on the latest candidate
	uv run cxv gate run --config configs/gates/thresholds.yaml

publish:          ## Merge, GGUF, push
	uv run cxv publish

serve:            ## Point Ollama at the uat model
	uv run cxv serve set-stage uat latest

uat:              ## Run the UAT app
	uv run uvicorn uat.app:app --host 0.0.0.0 --port 8080

# llmops-cx-voice

**CX Voice** is the AI Platform team's LLMOps loop that fine-tunes an open-weight model so Ozzy replies like a skilled human CX agent, not a generic assistant. It runs on one Dell Pro Max GB10 (ARM64, 128 GB unified memory).

**Loop:** dataset pipeline → ms-swift SFT (voice LoRA) → ms-swift on-policy self-distillation (OPSD) → L1/L2/L3 gates → Hugging Face Hub + MLflow aliases → vLLM serving (`swift deploy`) → UAT feedback → next dataset version.

**Stack:** [ms-swift](https://github.com/modelscope/ms-swift) (training, export, serving) · Hugging Face Hub (datasets, models) · self-hosted MLflow 3 (runs, registry, traces) · NVIDIA NGC vLLM container (GB10 runtime) · Claude (L2 judge and data scorer).

**Models:** Qwen3.5-4B (experiments) → Qwen4-35B-A3B (target).

**Status:** Phase −1, proving the full loop on public datasets.

## What this repo is (and is not)

ms-swift does the training, merging, pushing and serving. This repo adds what ms-swift does not do (ADR-013):

1. **Data:** CX transcripts → redacted, de-macroed, versioned ms-swift JSONL on the Hub.
2. **Gates:** human-likeness checks (L1), a calibrated LLM judge (L2) and blind human review (L3).
3. **LLMOps glue:** lineage, MLflow registry aliases, the GPU queue and watchdog, the UAT app and the feedback loop.

## Documentation

- [Product vision](docs/product/product-vision.md) · [PRD](docs/product/prd.md)
- [Architecture](docs/architecture/architecture.md) · [Specification](docs/specs/specification.md)
- [Implementation plan](docs/plans/implementation-plan.md) · [Workstreams and handoff](docs/plans/workstreams.md)
- [ADRs](docs/adr/README.md) · [Runbooks](docs/runbooks/README.md)

## Quick start

```bash
make setup                          # uv sync --extra dev (host tools: data, eval, gates)
make lint test                      # CPU-only checks
scripts/gb10/install-ms-swift.sh    # build + verify the swift image on the GB10
uv run cxv --help
```

Claude Code: project rules are in [CLAUDE.md](CLAUDE.md). Subagents (Opus / Sonnet / Haiku by task complexity) are in `.claude/agents/`.

# llmops-cx-voice

**CX Voice** is the AI Platform team's LLMOps loop that fine-tunes an open-weight model so Ozzy replies like a skilled human CX agent, not a generic assistant. It runs on one Dell Pro Max GB10.

**Loop:** dataset pipeline → Unsloth SFT voice teacher → TRL on-policy distillation → L1/L2/L3 evaluation gates → Hugging Face Hub + W&B aliases → Ollama → UAT feedback → next dataset version.

**Stack:** Hugging Face Hub (datasets, models) · Unsloth + TRL/PEFT (fine-tuning) · Weights & Biases + Weave (tracking, observability) · Ollama (local serving).

**Status:** Phase −1 — proving the full loop on public datasets.

## Documentation

- [Product vision](docs/product/product-vision.md)
- [Product requirements](docs/product/prd.md)
- [Architecture design](docs/architecture/architecture.md)
- [Technical specification](docs/specs/specification.md)
- [Implementation plan](docs/plans/implementation-plan.md)
- [Workstreams and Claude Code handoff](docs/plans/workstreams.md)

## Quick start

```bash
make setup   # uv sync --extra dev
make test    # unit + contract tests
uv run cxv --help
```

Claude Code: project rules are in [CLAUDE.md](CLAUDE.md); subagents (Opus / Sonnet / Haiku by task complexity) are in `.claude/agents/`.

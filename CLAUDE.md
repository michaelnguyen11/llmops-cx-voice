# CLAUDE.md — llmops-cx-voice (CX Voice)

CX Voice fine-tunes an open-weight 4B model on a Dell Pro Max GB10 so Ozzy replies like a skilled human CX agent. The loop: dataset pipeline → Unsloth SFT voice teacher → TRL on-policy distillation (OPD) → L1/L2/L3 gates → Hugging Face Hub + MLflow aliases → Ollama → UAT feedback. Current phase: **Phase −1, public-data dry run**.

## Read before coding

1. `docs/product/prd.md` — requirements (FR-*, NFR-*)
2. `docs/architecture/architecture.md` — components, flows, decisions
3. `docs/specs/specification.md` — CLI, data contracts, configs, gates, acceptance criteria
4. `docs/plans/implementation-plan.md` — milestones and task IDs
5. `docs/plans/workstreams.md` — who works on what, owned paths, agent routing

Every change references a task ID (for example `1.3`) and the FR it serves.

## Hard rules

- **Contracts are shared.** `src/cx_voice/common/schemas.py` and `common/config.py` are the interface between workstreams. Change them only in their own PR that also updates `docs/specs/specification.md`; announce it in the PR title (`contract:`).
- **Unsloth never shares a process or image with the OPD stack.** SFT (Unsloth, which itself imports its own pinned `trl`) runs only in the `sft` container; OPD (`DistillationTrainer`, `trl` 1.19) runs only in the `opd` container. The `opd` image build fails if `unsloth` is installed.
- **No data or weights in git.** Datasets and models live on the Hugging Face Hub (private repos, git tags `vN`/`vK`); runs, reports, aliases and traces live in the self-hosted MLflow server.
- **One GPU, one job.** GPU work goes through `cxv queue`; never start training while Ollama serves, and keep the memory watchdog on. An out-of-memory hangs the whole GB10.
- **Gates are code.** Thresholds live in `configs/gates/thresholds.yaml`; aliases (`candidate`, `uat`, `champion`) are set only by `cxv gate` / `cxv serve`.
- **Thinking off** for training, eval and serving.
- **Secrets** come from env (`.env.example`); never print or log tokens.
- **The model never claims to be human.** Keep the L1 `claims_human` check a hard limit.

## Commands

```bash
make setup      # uv sync --extra dev
make lint       # ruff + mypy (strict)
make test       # unit + contract tests, no GPU
uv run pytest -m smoke   # tiny-model end-to-end on the GB10
```

## Working style

- Small PRs, one task ID each, tests included. Branch names: `ws/<letter>-<topic>/<task-id>`.
- Commit messages: Conventional Commits (`feat(data): ... [1.3]`).
- Prefer proven libraries (Unsloth, TRL, PEFT, datasets, Presidio, MLflow, Ollama) over custom code.
- When a library does not support something on ARM64/sm_121, record it in `docs/runbooks/gb10-notes.md` and stop to ask rather than hacking around it.

## Model routing for subagents

Do not use one model for everything. The orchestrating session plans and delegates; subagents in `.claude/agents/` carry the model:

| Complexity | Agent | Model | Typical tasks |
|---|---|---|---|
| High: novel ML, statistics, cross-cutting design | `ml-engineer`, `architect` | Opus | OPD with two teachers and KL clipping (3.1–3.4), L2 judge statistics and calibration (4.2–4.3), contract changes, final reviews |
| Medium: well-specified features | `implementer`, `verifier` | Sonnet | Loaders, cleaning, redaction, SFT job, L1 checks, publish/Ollama, UAT app, queue and watchdog, running tests and acceptance checks |
| Low: mechanical work | `test-writer`, `chore` | Haiku | Fixtures and unit tests from a spec, configs, docstrings, runbooks, ADR files, lint fixes |

Escalate a task one level if a cheaper agent fails twice; note it in the PR.

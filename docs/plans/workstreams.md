# CX Voice — Workstreams and Claude Code handoff

How to build Phase −1 with Claude Code: one orchestrating session, or several sessions in parallel, each delegating to subagents whose model matches task complexity (see `CLAUDE.md` → Model routing, and `.claude/agents/`).

## Workstreams

| WS | Scope | Tasks | Owned paths (only this WS edits them) | Depends on | Main agents |
|---|---|---|---|---|---|
| 0 Foundations | Env, containers, config, Hub and MLflow clients, MLflow server, lineage, queue, watchdog, CI | 0.1–0.7 | `pyproject.toml`, `docker/`, `deploy/`, `src/cx_voice/common/` (except contracts), `src/cx_voice/ops/`, `.github/` | — | implementer, chore, architect (review) |
| A Data | Loaders → publish | 1.1–1.7 | `src/cx_voice/data/`, `configs/data/`, `tests/data/` | WS-0 | implementer, test-writer |
| B Training | Unsloth SFT, TRL OPD | 2.1–2.4, 3.1–3.5 | `src/cx_voice/train/`, `configs/train/`, `configs/models/`, `resources/persona.md` | WS-0; A's `v1` for real runs (fixtures before) | ml-engineer (OPD), implementer (SFT) |
| C Evaluation | L1, L2 judge, calibration, gate | 4.1–4.4 | `src/cx_voice/eval/`, `configs/gates/`, `resources/judge_rubric.md`, `resources/slop_phrases.txt` | WS-0 | ml-engineer (4.2–4.3), implementer (4.1, 4.4) |
| D Publish and serve | Merge, GGUF, Modelfile, Ollama, rollback | 5.1–5.3 | `src/cx_voice/publish/`, `configs/serve/` | WS-0; a checkpoint (tiny model first) | implementer |
| E UAT | Review app, feedback export | 6.1–6.3 | `uat/`, `src/cx_voice/cli.py` feedback command | WS-0 | implementer, test-writer |
| I Integration | End-to-end run, acceptance criteria, R0 | spec §7 | — | A–E | architect, verifier |

Shared files: `src/cx_voice/common/schemas.py` and `common/config.py` are contracts (architect only, `contract:` PRs). In `src/cx_voice/cli.py`, each WS edits only its own command function.

## Waves

1. **Wave 1:** WS-0 alone (one session). Exit: `make setup lint test` green, both containers build on the GB10, Hub and MLflow server reachable, queue + watchdog drill passed.
2. **Wave 2 (parallel):** WS-A, WS-B, WS-C, WS-E, each in its own git worktree. B and C use fixtures until A publishes `cx-voice-data:v1`.
3. **Wave 3:** WS-D (as soon as B has any checkpoint), B and C real runs on `v1`.
4. **Wave 4:** WS-I integration and the Phase −1 acceptance criteria.

Worktrees:

```bash
git worktree add ../cxv-ws-a -b ws/a-data
git worktree add ../cxv-ws-b -b ws/b-training
git worktree add ../cxv-ws-c -b ws/c-eval
git worktree add ../cxv-ws-d -b ws/d-publish
git worktree add ../cxv-ws-e -b ws/e-uat
```

GPU rule across sessions: only one session at a time submits GPU jobs, through `cxv queue`. Other sessions use CPU tests and fixtures.

## Handoff prompts

### Option 1 — one orchestrating session

```text
You are the lead engineer for llmops-cx-voice (CX Voice). Read CLAUDE.md, then docs/product/prd.md, docs/architecture/architecture.md, docs/specs/specification.md, docs/plans/implementation-plan.md and docs/plans/workstreams.md.

Goal: deliver Phase −1 (release R0) so every acceptance criterion in docs/specs/specification.md §7 passes on the GB10.

How to work:
- Act as orchestrator. Plan per milestone (M0 → M6), then delegate each task ID to the subagent in .claude/agents/ that matches its complexity: ml-engineer/architect (Opus) for OPD, judge statistics, calibration and contract changes; implementer/verifier (Sonnet) for standard features and verification; test-writer/chore (Haiku) for tests, configs, docs and lint. Never run all tasks on one model.
- Run independent tasks in parallel subagents when they touch different owned paths (see workstreams.md).
- After each task: have the verifier run `make lint test` and check the spec; after each milestone: architect review, then update the Status column in docs/plans/implementation-plan.md.
- Follow the hard rules in CLAUDE.md (contracts, Unsloth never with the OPD stack, no data/weights in git, one GPU job via cxv queue, thinking off).
- Ask me before: changing a contract, pinning library versions that differ from the plan, creating Hugging Face or MLflow resources, or running any GPU job longer than 2 hours.

Start with M0. First show me the M0 plan with the agent assigned to each task, then proceed.
```

### Option 2 — parallel sessions

Run Wave 1 first with this prompt, then start one session per workstream in its worktree.

```text
You are working on llmops-cx-voice (CX Voice), workstream {WS} — {SCOPE}. Read CLAUDE.md, docs/specs/specification.md and docs/plans/workstreams.md first, then the PRD and architecture sections your tasks reference.

Your tasks: {TASK IDS} from docs/plans/implementation-plan.md. You may edit only these paths: {OWNED PATHS}. Shared contracts (src/cx_voice/common/schemas.py, common/config.py) are read-only for you; if you need a change, stop and write the proposal in your PR description for the architect.

Delegate by complexity using .claude/agents/: ml-engineer/architect (Opus) for novel ML, statistics or design; implementer/verifier (Sonnet) for specified features and verification; test-writer/chore (Haiku) for tests, fixtures, configs and docs. Do not use one model for everything.

Until cx-voice-data:v1 exists, use small fixtures under tests/fixtures/. Do not submit GPU jobs unless I confirm this session holds the GPU; then use cxv queue only.

Definition of done per task: code + tests, `make lint test` green, verifier report, runbook note, Status updated in the implementation plan. Open one PR per task on branch ws/{letter}-{topic}/{task-id}.

Start by listing your tasks with the agent you will assign to each, then begin.
```

| Session | {WS} | {SCOPE} | {TASK IDS} | {OWNED PATHS} |
|---|---|---|---|---|
| Wave 1 | 0 | Foundations | 0.1–0.7 | `pyproject.toml`, `docker/`, `deploy/`, `src/cx_voice/common/` (not contracts), `src/cx_voice/ops/`, `.github/` |
| Wave 2 | A | Data pipeline | 1.1–1.7 | `src/cx_voice/data/`, `configs/data/`, `tests/data/` |
| Wave 2 | B | Training (SFT + OPD) | 2.1–2.4, 3.1–3.5 | `src/cx_voice/train/`, `configs/train/`, `configs/models/`, `resources/persona.md` |
| Wave 2 | C | Evaluation and gates | 4.1–4.4 | `src/cx_voice/eval/`, `configs/gates/`, `resources/judge_rubric.md`, `resources/slop_phrases.txt` |
| Wave 2 | E | UAT app and feedback | 6.1–6.3 | `uat/`, feedback command in `src/cx_voice/cli.py` |
| Wave 3 | D | Publishing and serving | 5.1–5.3 | `src/cx_voice/publish/`, `configs/serve/` |
| Wave 4 | I | Integration and R0 acceptance | spec §7 | none (fixes go back to the owning WS) |

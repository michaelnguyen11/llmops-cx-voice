# CX Voice — Workstreams and Claude Code handoff

How to build Phase −1 with Claude Code: one orchestrating session, or several in parallel, each delegating to subagents whose model matches task complexity (`CLAUDE.md` → Model routing, `.claude/agents/`).

## Workstreams

| WS | Scope | Tasks | Owned paths | Depends on | Main agents |
|---|---|---|---|---|---|
| R Rebuild | Cleanup + ms-swift foundation | R.1–R.9 | everything outside `src/cx_voice/{data,eval}/`, `uat/` | — | architect, implementer, chore, verifier |
| A Data | Loaders → ms-swift JSONL → publish | 1.1–1.7 | `src/cx_voice/data/`, `configs/data/`, `tests/data/` | MR | implementer, test-writer |
| B Training | `cxv train run`, swift configs, OPSD recipe, Qwen4 readiness | 2.x, 3.x, 7.x | `src/cx_voice/train/`, `configs/swift/`, `resources/persona.md` | MR; A's `v1` for real runs | ml-engineer (3.x, 7.x), implementer (2.x) |
| C Evaluation | L1, L2 judge, calibration, gate | 4.1–4.4 | `src/cx_voice/eval/`, `configs/gates/`, `resources/{judge_rubric,slop_phrases}.*` | MR | ml-engineer (4.2–4.3), implementer |
| D Publish + serve | `cxv publish`, `cxv serve`, `deploy/serve/` | 5.1–5.2 | `src/cx_voice/publish/`, `configs/serve/` | MR; a checkpoint | implementer |
| E UAT | Review app, feedback export | 6.1–6.3 | `uat/`, feedback command in `cli.py` | MR | implementer, test-writer |
| I Integration | End-to-end, acceptance, R0 | spec §7 | — | A–E | architect, verifier |

Contracts (`common/schemas.py`, `common/config.py`) belong to the architect, changed only through `contract:` PRs. In `cli.py`, each WS edits only its own command group.

## Waves

1. **Wave 0 — MR (one session).** Cleanup and rebuild. Exit: the MR gate in the implementation plan.
2. **Wave 1 (parallel worktrees):** A, B (2.1 with fixtures), C, E.
3. **Wave 2:** B real runs on `v1`, D, then B 7.x (Qwen4).
4. **Wave 3:** I integration and acceptance.

GPU rule: only one session at a time submits GPU jobs, through `cxv queue`. Other sessions use CPU tests and fixtures.

## Handoff prompt for later waves (per workstream)

```text
You are working on llmops-cx-voice (CX Voice), workstream {WS} — {SCOPE}. Read CLAUDE.md, docs/specs/specification.md, docs/plans/workstreams.md and ADR-012/013 first.

Training, export and serving are ms-swift commands (configs/swift/*.yaml) run in the swift image through cxv queue. Never write trainer, loss, export or serving code; if ms-swift lacks something, use --external_plugins or stop and ask.

Your tasks: {TASK IDS}. Edit only: {OWNED PATHS}. Contracts are read-only for you; propose changes in your PR for the architect.

Delegate by complexity (.claude/agents/): ml-engineer/architect (Opus) for novel ML, statistics, design; implementer/verifier (Sonnet) for specified features and verification; test-writer/chore (Haiku) for tests, configs, docs. Never one model for everything.

No GPU jobs unless I confirm this session holds the GPU; then only via cxv queue. Done per task: code + tests, make lint test green, verifier report, runbook note, Status updated in the implementation plan, one PR per task on ws/{letter}-{topic}/{task-id}.

Start by listing your tasks with the agent for each, then begin.
```

| {WS} | {SCOPE} | {TASK IDS} | {OWNED PATHS} |
|---|---|---|---|
| A | Data pipeline | 1.1–1.7 | `src/cx_voice/data/`, `configs/data/`, `tests/data/` |
| B | Training with ms-swift | 2.1–2.3, 3.1–3.4, 7.1–7.3 | `src/cx_voice/train/`, `configs/swift/`, `resources/persona.md` |
| C | Evaluation and gates | 4.1–4.4 | `src/cx_voice/eval/`, `configs/gates/`, `resources/judge_rubric.md`, `resources/slop_phrases.txt` |
| D | Publish and serve | 5.1–5.2 | `src/cx_voice/publish/`, `configs/serve/`, `deploy/serve/` |
| E | UAT and feedback | 6.1–6.3 | `uat/`, feedback command in `src/cx_voice/cli.py` |
| I | Integration | spec §7 | none (fixes go to the owning WS) |

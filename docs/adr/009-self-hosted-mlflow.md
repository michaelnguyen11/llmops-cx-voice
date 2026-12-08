# ADR-009: Self-hosted MLflow 3 for runs, registry, traces and feedback

- **Status:** Accepted
- **Date:** 2026-12-08
- **Supersedes:** ADR-004 (W&B for runs, artifacts, aliases and Weave traces; summarised in `docs/architecture/architecture.md` section 9)
- **Task:** 0.7 (server, clients, version pin); touches 0.4 (tracking client)
- **Serves:** NFR-2 (lineage), NFR-6 (secrets), FR-T3, FR-E2, FR-P3, FR-P4

## Context

ADR-004 chose Weights & Biases for runs, dataset and model artifacts, stage aliases and Weave traces, on the grounds that one hosted tool was simpler than running MLflow. Two things changed:

1. We want tracking, lineage and traces on our own hardware. Run metadata, judge traces and UAT decisions will soon carry real CX content, and section 8 of the architecture leaves open whether that data may leave the GB10. Self-hosting closes that question for the tracking side.
2. MLflow 3 now covers everything ADR-004 needed from W&B and Weave in one server: experiments and nested runs, dataset inputs, a model registry with aliases, GenAI tracing, and human feedback (assessments) on traces.

The Hugging Face Hub stays the store for datasets and weights (ADR-003). Only tracking, stages and traces move.

## Decision

Replace W&B and Weave with a self-hosted MLflow 3 server on the GB10. MLflow is the single tool for runs, the model registry and stage aliases, traces, and human feedback.

### Mapping from W&B to MLflow

| W&B / Weave concept | MLflow 3 equivalent |
|---|---|
| W&B run | MLflow run. SFT and OPD are **child runs** of one parent run per training cycle. Experiment name: `cx-voice`. |
| W&B dataset artifact `cx-voice-data:vN` | `mlflow.log_input` with the HF dataset repo + tag `vN` as source. The `approved` state is an MLflow tag on the dataset-build run **plus** the existing Hub tag. |
| W&B model artifacts and aliases | MLflow Model Registry: one registered model per track, `cx-voice-<base>`. Each version stores a small lineage manifest + model card pointing at the candidate checkpoint's HF repo + commit SHA; `cxv publish` later adds the version tag `hub_tag=vK`. Weights stay on the Hub and never go in MLflow. Aliases are set via `set_registered_model_alias`: `cxv gate` sets only `candidate`, `cxv serve` only `uat` / `champion` (client-enforced). |
| Weave traces | MLflow Tracing: one trace per L2 judged pair and per UAT decision. Reviewer decisions are attached as human feedback (assessments) on the trace. `FeedbackRecord.trace_id` is now the MLflow trace ID (docstring change only, no schema change). |
| Weave evaluations (L2 judge) | The L2 judge may use `mlflow.genai.evaluate` with custom scorers, as long as both-order pairing and bootstrap intervals from the spec stay. |

### Server

- **MLflow 3** tracking server with a **PostgreSQL** backend store and a **local artifact store** served through the tracking server (`--serve-artifacts`), so clients need no direct filesystem access.
- **Auth:** the built-in basic-auth app (`--app-name basic-auth`). The server binds to 127.0.0.1 only: every client (jobs, containers with host networking, the UAT app) runs on the GB10, and people reach the UI through an SSH tunnel. Binding a LAN address is a later, explicit choice (change the published port in the compose file) that must come with TLS.
- **Deployment:** a user-level **Docker Compose stack** (`deploy/mlflow/compose.yaml`, project `cx-voice-mlflow`) with two long-running containers: `postgres` (official `postgres:19`, pinned by digest, two databases `mlflow` and `mlflow_auth`) and `mlflow` (built from `deploy/mlflow/Dockerfile`, non-root, pinned `mlflow[auth]==3.18.0`). Started with `make mlflow-up`; no sudo, no root-owned files, no files in `/etc`: configuration is the repo plus the gitignored `.env`, data is bind-mounted under `~/.local/share/cx-voice/mlflow` (mode 0700). PostgreSQL stays (not SQLite) for concurrent writers and safe dumps; it has no host port and sits on an internal Docker network. MLflow is published on `127.0.0.1:5000` only. Every container has a memory limit and no GPU (an out-of-memory hangs the GB10); `restart: unless-stopped` brings it back after a reboot. Database passwords are built into URIs inside the container from env, so they never show in `ps`.
- **Replaced design.** The first design used systemd units, a PostgreSQL install from apt with peer auth, a venv in `/srv/mlflow` and config in `/etc/mlflow`, all set up by a sudo script (`host-setup.sh`). It was replaced because it needed root for install and every change, spread configuration over the host outside git, and was hard to rebuild or move. The Compose stack is reproducible from the repo and runs as the normal user (who is already in the `docker` group).
- **Resources:** CPU only. It is not a GPU job, does not go through `cxv queue`, and may run alongside training and Ollama. Its memory use counts against the watchdog floor and must stay small.
- **Backups:** `make mlflow-backup` runs a `backup` container (profile, on demand) that writes timestamped `pg_dump` files of both databases and a tar of the artifacts into `MLFLOW_BACKUP_DEST` (a local directory, ideally a mount that is off the box), keeping the newest 14. A user crontab entry runs it nightly.
- **Version:** pinned after a GB10 (ARM64) smoke test in task 0.7. Upgrades follow the same smoke test and a pre-upgrade backup, because MLflow upgrades can run database migrations.

## Alternatives considered

| Alternative | Why rejected |
|---|---|
| Keep W&B (ADR-004) | Hosted SaaS; run data, judge traces and UAT decisions leave our hardware, which conflicts with the open real-data question, and it needs two products (W&B + Weave). |
| Managed MLflow (Databricks) | Same API, but hosted off our hardware and adds a platform account and cost for a single-box project. |
| Self-hosted MLflow + a separate trace tool (e.g. Langfuse, Phoenix) | Two servers to run, back up and secure, and trace IDs would need cross-linking to runs and registry versions; MLflow 3 tracing and assessments cover our needs. |

## Consequences

### All workstreams

- **New env vars** in `.env.example` and the gitignored repo `.env`: `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, `MLFLOW_EXPERIMENT_NAME=cx-voice`. W&B variables are removed. The password is a secret: never printed or logged (NFR-6).
- **Server-down risk.** If the tracking server is unreachable during a run, the run must either **fail clearly** (non-zero exit with a clear message) or **buffer** tracking data locally and flush it later with an explicit warning. It must **never silently skip lineage**. Default for Phase −1: check the server before a job starts (exit `3`, refused, if unreachable) and fail clearly on mid-run errors; buffering is optional and must be visible in the run result.
- **Lineage record** (NFR-2) is unchanged in content; it is written to the model card, the MLflow run, and the registered model version manifest instead of W&B.
- `docs/specs/specification.md` and `docs/architecture/architecture.md` replace W&B / Weave terms with the mapping above (done in parallel by WS-0 doc work).

### WS-0 Foundations

- Replace the W&B tracking client in `src/cx_voice/common/tracking.py` with an MLflow client: experiment setup, parent/child runs, `log_input`, registry and alias helpers, tracing helpers, and a reachability check.
- Swap the `wandb`/`weave` dependencies for a pinned `mlflow` in `pyproject.toml`, in both the `sft` and `opd` containers. MLflow imports neither `unsloth` nor `trl`, so the two-container rule is unaffected; confirm in the smoke test.
- **New ops burden (task 0.7):** the Compose stack, basic-auth user management (one service user per role; admin password rotated), a nightly backup cron entry and a tested restore, and upgrades (image rebuild, `mlflow db upgrade` on start) gated by the GB10 smoke test and a pre-upgrade backup. Record ARM64 issues in `docs/runbooks/gb10-notes.md`; add a runbook for start/stop, backup, restore and upgrade.
- Unit tests mock the tracking client; no test needs a live server. The smoke test runs against a local MLflow server.

### WS-A Data

- `cxv data build` logs the dataset with `mlflow.log_input` (source: HF repo + `vN`) on a dataset-build run.
- `cxv data approve vN` sets the `approved` tag on the dataset-build run and keeps the Hub tag. Training refuses unapproved data by checking both.

### WS-B Training

- One parent run per training cycle with SFT and OPD as child runs. Because SFT and OPD run in different containers, the parent run ID is created first and passed to both jobs (by `cxv queue` or CLI argument); each container opens its child run with that parent.
- Metrics, samples and the resolved config are logged to the child runs; the OPD child run records the SFT child run as its parent lineage.
- Candidate checkpoints stay on the Hub; training does not register models or set aliases.

### WS-C Evaluation

- L2 logs one MLflow trace per judged pair (inputs, both-order verdicts, rationale). Using `mlflow.genai.evaluate` with custom scorers is allowed, but the both-order pairing, tie rule and 95% bootstrap interval are computed as the spec defines, not replaced by MLflow aggregates.
- `cxv gate` registers a model version (lineage manifest + model card → the candidate checkpoint's HF repo + commit SHA, idempotent per SHA) and sets the `candidate` alias on pass. It may set only `candidate`; `cxv publish` tags that same version `hub_tag=vK` after creating the Hub tag.
- Gate reports are logged as run artifacts (small JSON/Markdown only).

### WS-D Publish and serve

- `cxv serve set-stage` moves `uat` / `champion` with `set_registered_model_alias` and recreates the Ollama model from the `vK` artifacts (GGUF, Modelfile) found through the version's `hub_tag`. Rollback is moving the alias back.
- No GGUF or merged weights are logged to MLflow; only references.

### WS-E UAT

- The UAT app writes one MLflow trace per reviewer decision and attaches the decision as human feedback (an assessment) on the trace.
- `FeedbackRecord.trace_id` holds the MLflow trace ID. The schema is unchanged; only the docstring and the spec description change.
- The UAT app needs its own MLflow credentials with the least permissions that allow writing traces and feedback.

## Known limits and follow-ups

- **Alias guard is client-side only.** Server-side enforcement comes from a separate release login that alone has EDIT on registered models, loaded only by `cxv gate` and `cxv serve`. This is a follow-up in tasks 0.7 and 4.4.
- **Tracking API helpers come with their tasks:**
  - Dataset build-run lookup by `vN` and `is_approved` (1.7).
  - `MLflowCallback` with `HF_MLFLOW_LOG_ARTIFACTS` off and an explicit `report_to` (2.2, 3.5).
  - Judged-pair trace carrying both orders, item ID, rubric scores and versions, linked to the gate run via `link_traces_to_run` (4.2).
  - Gate report log with idempotent registration (4.4).
  - `version_for_tag` and `resolve_alias` (5.3).
  - UAT traces taking a `FeedbackRecord`, with the pseudonymize salt read from settings (6.2).
- **Basic auth over HTTP is cleartext.** Before any real data is logged, TLS must be on and the default permission must be `NO_PERMISSIONS` (new users see nothing until granted).

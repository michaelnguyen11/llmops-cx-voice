# Secrets and tracking (task 0.4, ADR-009)

## Env file

- Location: `.env` at the repo root (found from the current directory by walking up to `pyproject.toml`). It is gitignored; `chmod 600`. Template: `.env.example`.
- Override the path with `CXV_ENV_FILE=/path/to/file` (or `load_settings(env_file=...)`).
- Process environment wins over the file; the file only fills gaps. A missing default file is fine, a missing explicit file is an error.
- Required: `HF_TOKEN`, `HF_ORG`, `MLFLOW_TRACKING_URI`. Optional: `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` (basic auth), `MLFLOW_EXPERIMENT_NAME=cx-voice`, `CXV_MEM_FLOOR_GB=18`, `CXV_CACHE_DIR=~/.cache/cx-voice`, `CXV_PSEUDONYM_SALT` (secret; salt for `pseudonymize`).
- A missing variable error names the variable only. Tokens and the MLflow credentials are `SecretStr`; never call `get_secret_value()` into a log line.
- A file readable by group or others is refused (NFR-6): `load_settings` raises with `chmod 600 <path>`; values are never printed.

```bash
cp .env.example .env && chmod 600 .env && $EDITOR .env
```

## Tracking server (MLflow 3, self-hosted)

- `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` (the Compose stack publishes it on localhost only; containers reach it with `--network host`; server-side secrets such as `POSTGRES_PASSWORD` and the admin login also live in `.env`, see `docs/runbooks/mlflow.md`). `Tracker` copies the username/password into the MLflow env vars for the process; they are never logged.
- Run `Tracker.check_server()` first in every job. It raises `TrackingServerError` when the server is unreachable or auth fails (the message names the URI, never credentials); CLI callers map it to exit code 3. A failure in the middle of a run raises `TrackingError`; lineage is never skipped silently.

## Offline / local dev

No server needed: point at a local store.

```bash
MLFLOW_TRACKING_URI=sqlite:///$HOME/.cache/cx-voice/mlflow.db   # supports registry, traces, feedback
```

Use `sqlite:///` rather than a plain `file:` store: the model registry, aliases and traces need a database-backed store in MLflow 3. Artifacts of a local store default to `./mlruns` in the current directory (gitignore it or pass `Tracker(settings, artifact_location=...)`). Tests use a sqlite store and artifact dir in `tmp_path`.

## Runs

- `start_cycle(name)` creates the parent run of a training cycle and returns its run id.
- Child jobs (SFT, OPSD) run as separate GPU jobs in the `swift` image. Pass the cycle id with `CXV_PARENT_RUN_ID=<id>` or `start_run(..., parent_run_id=<id>)`. The child gets tag `mlflow.parentRunId`. An unknown parent id raises.
- Every run logs the resolved config as params, a `resolved_config.yaml` artifact and the `config_hash` tag.
- Datasets: `log_dataset(run_id, repo, tag, revision)` logs a run input whose source is the HF dataset repo at the tag. No data is uploaded. `mark_approved(run_id)` sets the run tag `approved=true`; it is a tag, not a registry alias.

## Registry and aliases

- One registered model per track: `cx-voice-<base>`. A version stores only `manifest/lineage.json` and `manifest/MODEL_CARD.md` (plain run artifacts) plus tags `hub_repo`, `hub_revision`, `config_hash` and, once published, `hub_tag`. Weights stay on the Hub.
- Registration happens at the checkpoint: `cxv gate` calls `register_model_version(track_base, hub_repo, revision, lineage, model_card_md, hub_tag=None)` with the candidate checkpoint's commit SHA and sets `candidate`. It is idempotent on `hub_revision`: a second call with the same SHA returns the existing version.
- `cxv publish` later calls `tag_published(track_base, version, "vK")` on that same version (`vK` must match `v<digits>` and be unused by another version). `version_for_tag(track_base, "vK")` finds it; `set_version_tags` sets arbitrary tags.
- `resolve_alias(track_base, alias)` returns a `ResolvedVersion` (version, Hub repo, revision, tag) read from the version's manifest tags. `serve` uses it to restart `cx-voice-serve` on that version.
- Aliases are set only through `set_alias(track_base, alias, version, caller=...)`: `gate` may set `candidate`; `serve` may set `uat` and `champion`. Any other caller or alias raises. A unit test scans `src/` and fails if `set_registered_model_alias` appears outside `common/tracking.py`, or `set_alias(` outside it, `eval/gate*` and `publish/serve*`. Do not set aliases by hand in the MLflow UI.
- MLflow 3.18 returns model versions as ints; compare with `int(...)`.

## MLflow packages

Core and the `eval`/`uat` extras use `mlflow-skinny==3.18.0` (client only: tracking, tracing, `log_feedback`, entities, `HuggingFaceDatasetSource` and the registry client all work against an HTTP server). Skinny cannot open a `sqlite:///` store (it lacks SQLAlchemy/alembic), so the `dev` extra carries full `mlflow==3.18.0` for the tests and for running a local server.

`check_server` sets `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0` and a short timeout only while it runs and restores the previous values afterwards, so later calls keep MLflow's normal retries. All other MLflow failures (any exception type) are raised as `TrackingError`, chained to the original.

## Traces and feedback

- `trace_judged_pair(...)`: one trace per L2 judged pair (inputs, verdict, rationale).
- `trace_uat_decision(...)`: a trace plus `mlflow.log_feedback` with source type HUMAN. `reviewer_id` must be pseudonymous (`pseudonymize(id, salt)`); email-like ids are rejected.
- Both return the MLflow trace id.

## Hub

- Repo ids: `<org>/cx-voice-data`, `<org>/cx-voice-<base>`. Tags: `vN`, `eval-vE`.
- `HubClient.ensure_repo(..., private=True)` is never called automatically. Creating Hub resources needs user approval.

## Lineage and release runs

`collect_lineage(...)` builds the record (container digest from `CXV_CONTAINER_DIGEST`, else `unknown`). `require_clean_tree()` raises `DirtyTreeError` on a dirty tree, including untracked files, or when git state is unknown. Use it at the start of any release run (NFR-1). `LineageRecord.to_markdown()` goes into the model card.

# Secrets and tracking (task R.10, ADR-009)

Code: `src/cx_voice/common/{env,tracking,hub,lineage}.py`.

## Settings (`env.py`)

- `load_settings()` reads the process env plus the optional repo-root `.env` (found by walking up from the cwd to `pyproject.toml`; override with `CXV_ENV_FILE=/path` or `load_settings(env_file=...)`). The process env wins; the file fills gaps. A missing default file is fine, a missing explicit file is an error.
- The file must be `chmod 600`, otherwise it is refused with `chmod 600 <path>` (NFR-6). Template: `.env.example`.
- Required: `HF_TOKEN`, `HF_ORG`, `MLFLOW_TRACKING_URI`. Optional: `MLFLOW_TRACKING_USERNAME/PASSWORD`, `MLFLOW_EXPERIMENT_NAME` (`cx-voice`), `CXV_MEM_FLOOR_GB` (18), `CXV_JOB_MEM_LIMIT_GB` (100), `CXV_CACHE_DIR`, `CXV_RUNS_DIR`, `CXV_PSEUDONYM_SALT`, `CXV_GPU_MEM_FRACTION` (0.85), `CXV_WATCHDOG_MAX_READ_FAILURES` (5), `CXV_JUDGE_MODEL`, `CXV_TRACE_SAMPLE` (fraction 0-1 of judge calls traced in MLflow; default 1.0 with `--score-limit`, else 0.02).
- Secrets (`hf_token`, MLflow login, salt) are `SecretStr`. Errors name the variable, never a value. Do not call `get_secret_value()` into a log line.

## Tracker (`tracking.py`)

- `Tracker(settings).check_server()` first in every job: raises `TrackingServerError` (CLI exit 3) if MLflow is unreachable or rejects the login. Later failures raise `TrackingError`; lineage is never skipped silently.
- Local dev needs no server: `MLFLOW_TRACKING_URI=sqlite:///$HOME/.cache/cx-voice/mlflow.db` (needs the `dev` extra's full `mlflow`; skinny cannot open sqlite). Registry and aliases need a database store, not `file:`.
- `start_cycle(name)` creates the parent run. `run(name, config, config_hash, lineage, parent_run_id=...)` is a context manager: it logs the config as params and `resolved.yaml`, tags the run with the precomputed `config_hash` (`common.config.run_config_hash`, spec 3.3; never recomputed, must equal `lineage.config_hash`) and logs the lineage, and marks the run FAILED if the body raises.
- Parent selection: `parent_run_id=` argument, else env `CXV_PARENT_RUN_ID` (set by the launcher, not by hand), else top-level. An unknown parent raises.
- Containerised `swift` runs (`report_to mlflow`): the host pre-creates the child with `create_child_run(name, parent)` and starts the container with `container_env(run_id)` (`MLFLOW_RUN_ID`, `MLFLOW_EXPERIMENT_NAME`) plus the values of `FORWARD_ENV` (tracking URI and login) from `credential_env()`, put straight into the container env, never logged. The HF callback ends the run FINISHED only on success, so if the container dies the host must call `fail_run_if_running(run_id)`.
- Credentials are put into `os.environ` only while an MLflow call runs. `MLFLOW_TRACKING_URI` must not contain `user:pass@` (rejected); error messages carry the exception type only, never the URI.

## Registry and aliases

- One registered model per track: `cx-voice-<base>`. `register_version(base, hub_repo, revision, lineage, model_card_md, hub_tag=None, train_tags=None)` stores only `manifest/lineage.json` and `MODEL_CARD.md` plus version tags `hub_repo`, `hub_revision`, `config_hash` (and `hub_tag`). It is idempotent per Hub commit SHA. Weights stay on the Hub. `train_tags` (only `cxv.dataset_approved`, `cxv.experiment_only`, `cxv.dataset_partial`, `cxv.train.run_id`; other keys raise `ValueError`) are set on the register run; derive them from the pushed `runs/<id>/lineage.json` at the registered revision (task 5.1). If registering fails after the run is created, the run is ended FAILED.
- `set_alias(base, alias, version, caller=...)`: `gate` may set `candidate`; `serve` may set `uat` and `champion`; anything else raises. The promotion check fails closed: the version's own register run must carry `cxv.dataset_approved=true` (only `train_tags` sets it; the parent run never gives approval), and neither it nor its parent may carry `cxv.experiment_only=true`, `cxv.dataset_approved=false` or `cxv.dataset_partial=true`, else `PromotionRefused`. A version without a run, or with unreadable tags, is refused; an unreachable server raises `TrackingServerError`. Never set aliases in the MLflow UI.
- `alias_exists(base, alias)` returns False when the alias or model is absent and raises `TrackingServerError` when MLflow is unreachable. `get_alias` returns the version or None. `resolve_alias` returns the Hub repo, revision and tag.

## Hub (`hub.py`)

`HubClient(token)`: `ensure_repo` (private only, `exist_ok`), `upload_folder(..., path_in_repo=)`, `create_tag` (`vN` or `eval-vN`), `resolve_revision` (tag to commit SHA), `download_snapshot(repo, type, revision, local_dir)`. ms-swift cannot pin Hub revisions, so `cxv train run` downloads at the pinned SHA and injects local paths. Creating Hub resources needs user approval.

## Lineage (`lineage.py`)

`LineageRecord` (dataset repo and revision, base model and revision, `config_hash`, ms-swift commit, image digest, seed, git SHA, dirty flag): `to_params()` for MLflow, `to_markdown()` for the model card.

# Self-hosted MLflow server (task 0.7, ADR-009)

MLflow 3.18 tracking server on the GB10 as a **user-level Docker Compose stack**: no sudo, no files in `/etc`, everything in the repo and the gitignored `.env`. Files: `deploy/mlflow/` (`compose.yaml`, `Dockerfile`, `entrypoint.sh`, `backup.sh`, `ctl.sh`, `initdb/`, `requirements.txt`), driven by `make mlflow-up|mlflow-down|mlflow-logs|mlflow-backup`.

| Service | Image | Notes |
|---|---|---|
| `postgres` | `postgres:19` (pinned by digest) | databases `mlflow` and `mlflow_auth`; no host port, internal network only; `mem_limit` 2g |
| `mlflow` | built from `deploy/mlflow/Dockerfile` (python:3.12-slim, `mlflow[auth]==3.18.0`, `psycopg2-binary==2.9.13`) | non-root, published on `127.0.0.1:5000` only, basic auth, CPU only (`CUDA_VISIBLE_DEVICES=""`), `mem_limit` 4g |
| `backup` | same image as `postgres` | profile `backup`, run on demand by `make mlflow-backup` |

The GB10 shares 128 GB between CPU and GPU and an out-of-memory hangs the machine, so every container has a memory limit and none gets a GPU. Containers run as your uid, so bind-mounted data stays yours.

Data (created by `make mlflow-up`, mode 0700), default `~/.local/share/cx-voice/mlflow` (override with `CXV_MLFLOW_DATA_DIR`, absolute path, no `~`):

| Path | Purpose |
|---|---|
| `<data>/pg` | PostgreSQL data directory |
| `<data>/artifacts` | artifact root, served through the server (`--serve-artifacts`) |
| `<data>/backups` | default backup destination (see `MLFLOW_BACKUP_DEST`) |

## Install

1. Copy `.env.example` to `.env` if you have not, `chmod 600 .env`, and fill the server-side variables (they are read only by compose, not by `cxv`):
   - `POSTGRES_PASSWORD`, `MLFLOW_AUTH_ADMIN_PASSWORD`, `MLFLOW_FLASK_SERVER_SECRET_KEY`: generate each with `openssl rand -hex 32` and paste into `.env` (do not echo them into chat or tickets).
   - `MLFLOW_AUTH_ADMIN_USERNAME=admin`, `MLFLOW_DEFAULT_PERMISSION=READ` (or `NO_PERMISSIONS`; use that before real data), optional `CXV_MLFLOW_DATA_DIR`, `MLFLOW_BACKUP_DEST`.
2. `make mlflow-up`. It refuses to run if `.env` is missing or is accessible by group or others (same rule as `src/cx_voice/common/env.py`), creates the data dirs, builds the image and starts the stack. First start takes a few minutes (image build, database init).
3. Check: `make mlflow-logs` (Ctrl-C to leave), then the health checks below.
4. Create the `cx-voice` user (next section) and put its login into `.env` as `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD`, with `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`.

`make mlflow-down` stops the stack and keeps the data. `restart: unless-stopped` brings it back after a reboot or a Docker restart. The admin account is created on first start from `MLFLOW_AUTH_ADMIN_USERNAME` / `MLFLOW_AUTH_ADMIN_PASSWORD`; later changes of those variables do not change an existing admin (rotate through the API).

### Variables MLflow 3.18 reads (checked in the installed package)

From `mlflow/environment_variables.py` and `mlflow/server/auth/config.py` (3.18.0): `MLFLOW_AUTH_ADMIN_USERNAME`, `MLFLOW_AUTH_ADMIN_PASSWORD` (admin bootstrap on first start; no default password exists and the server refuses to start without one), `MLFLOW_FLASK_SERVER_SECRET_KEY`, `MLFLOW_AUTH_CONFIG_PATH` (path of the ini file). The ini holds `default_permission`, `database_uri` and `authorization_function`; `entrypoint.sh` renders it inside the container at `/tmp/basic_auth.ini` (mode 0600) from `MLFLOW_DEFAULT_PERMISSION` and `POSTGRES_PASSWORD`, so no credential is in the repo, the compose file or a command line. The backend store URI is passed through `MLFLOW_BACKEND_STORE_URI` for the same reason. URIs use `postgresql+psycopg2://` explicitly because SQLAlchemy 2.1 would otherwise pick the psycopg v3 driver, which the image does not have. The basic-auth app also needs the `mlflow[auth]` extra (Flask-WTF).

## Creating users

Never paste the admin password into chat, tickets, git or a command line: `curl -u admin` prompts for it (admin password = `MLFLOW_AUTH_ADMIN_PASSWORD` in `.env`), or use a netrc file (`chmod 600`, `curl --netrc-file`). New passwords go on stdin, not in `-d '...'`.

```bash
URL=http://127.0.0.1:5000
read -rsp 'new cx-voice password: ' NEWPW; echo
jq -n --arg p "$NEWPW" '{username: "cx-voice", password: $p}' | \
  curl -u admin -X POST $URL/api/2.0/mlflow/users/create \
       -H 'Content-Type: application/json' -d @-
unset NEWPW
# create the experiment once (prints its id), then give cx-voice MANAGE on it
# (default permission for new users is READ). MLflow 3.18 grants through the v3 API;
# the old /api/2.0/mlflow/experiments/permissions/create path returns 404.
curl -u admin -X POST $URL/api/2.0/mlflow/experiments/create \
     -H 'Content-Type: application/json' -d '{"name":"cx-voice"}'
curl -u admin -X POST $URL/api/3.0/mlflow/users/permissions/grant \
     -H 'Content-Type: application/json' \
     -d '{"username":"cx-voice","resource_type":"experiment","resource_id":"<id>","permission":"MANAGE"}'
```

Rotate the admin password: change it through the API (`PATCH $URL/api/2.0/mlflow/users/update-password`, body on stdin as above), then update `MLFLOW_AUTH_ADMIN_PASSWORD` in `.env` to match and run `make mlflow-up`. Verify these endpoints against the pinned version's auth REST docs.

## Reaching the UI from a laptop

The server listens on `127.0.0.1:5000` of the GB10 only. From the laptop:

```bash
ssh -L 5000:127.0.0.1:5000 <gb10>      # then browse http://localhost:5000
```

## Health checks

```bash
docker compose --env-file .env -f deploy/mlflow/compose.yaml ps      # both services "healthy"
curl -fsS http://127.0.0.1:5000/health                               # prints OK
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:5000/api/2.0/mlflow/experiments/search   # 401 without credentials
ss -ltnp | grep 5000                                                 # must show 127.0.0.1:5000, not 0.0.0.0 or *
docker stats --no-stream                                             # memory under the limits
```

The server is CPU only: `nvidia-smi` must show no `mlflow` or `postgres` process. If clients get 403 for a host name other than localhost, the MLflow security middleware rejects the Host header: add `--allowed-hosts` to `command` in `deploy/mlflow/compose.yaml`.

## Backup

`make mlflow-backup` starts the `backup` container, which writes into `MLFLOW_BACKUP_DEST` (a local directory; default `<data>/backups`; point it at a mounted off-box location for real protection):

- `mlflow-<UTC stamp>.dump` and `mlflow_auth-<UTC stamp>.dump` (`pg_dump --format=custom`, each checked with `pg_restore --list`),
- `artifacts-<UTC stamp>.tar.gz`,
- afterwards the newest `MLFLOW_BACKUP_KEEP` (default 14) of each kind are kept.

Any failure exits non-zero and removes the partial files of that run; old backups are pruned only after a complete success.

Nightly run with a user crontab (no sudo). `crontab -e`, then add (replace `<repo>`):

```cron
0 3 * * * cd <repo> && make mlflow-backup >> $HOME/.local/share/cx-voice/mlflow/backup.log 2>&1
```

Seeing failures: the log holds each run's output; a failed run ends with `backup FAILED (exit N)` and cron mails nothing by default, so check it:

```bash
tail -n 30 ~/.local/share/cx-voice/mlflow/backup.log
grep -c 'backup FAILED' ~/.local/share/cx-voice/mlflow/backup.log      # any count above the last good run needs a look
ls -lt "${MLFLOW_BACKUP_DEST:-$HOME/.local/share/cx-voice/mlflow/backups}" | head   # newest files should be from last night
```

Keep `.env` (it has `MLFLOW_AUTH_ADMIN_PASSWORD`, `POSTGRES_PASSWORD`, the Flask key) in the team password manager: a restored auth database keeps its old admin password.

## Restore (into a fresh data dir)

> Restore tested on the GB10 on 2026-12-08: the live data was moved from PostgreSQL 17 to 19 with exactly this procedure (both dumps and the artifacts tarball), then checked with the `cx-voice` login.

`D` is the data dir, `B` the backup dir, `STAMP` the timestamp of the newest dump pair, for example `20261208T030001Z`.

```bash
D=$HOME/.local/share/cx-voice/mlflow            # or your CXV_MLFLOW_DATA_DIR
B=$D/backups                                    # or your MLFLOW_BACKUP_DEST
STAMP=<STAMP>
make mlflow-down
mv "$D" "$D.old"                                # keep the broken data until the restore is proven
mkdir -p "$D" && mv "$D.old/backups" "$D/backups" 2>/dev/null || true   # only if backups lived in the data dir
deploy/mlflow/ctl.sh compose up -d --wait postgres     # creates fresh pg/ and artifacts/, empty databases
for db in mlflow mlflow_auth; do
  deploy/mlflow/ctl.sh compose exec -T postgres \
    pg_restore --clean --if-exists --no-owner -U mlflow -d "$db" < "$B/$db-$STAMP.dump"
done
tar -C "$D/artifacts" -xzf "$B/artifacts-$STAMP.tar.gz"
make mlflow-up
```

Then run the health checks, open a known run in the UI and download one artifact. If it is wrong, `make mlflow-down` and put `$D.old` back. The admin login is the one stored in the restored auth database (use the old `.env` if you rebuilt the host).

## Upgrading MLflow

1. Back up first: `make mlflow-backup`, and check the log.
2. Edit the pins in `deploy/mlflow/requirements.txt` (`mlflow[auth]==X`, keep the client version in `pyproject.toml` on the same major) and run `make mlflow-up`: it rebuilds the image and recreates the container. The server migrates both databases on start; read `make mlflow-logs` for migration errors.
3. Run the smoke test below. If it fails, `make mlflow-down`, restore (see Restore) and revert the pins.
4. After the smoke test passes on the GB10, PostgreSQL is pinned by digest in `deploy/mlflow/compose.yaml`. To move to a new major version: back up, stop the stack, move `pg/` aside, change the image, `make mlflow-up`, restore the dumps (Restore section), then delete the old `pg/`. The data directory is mounted at `/var/lib/postgresql` (PG 18+ layout); get a new digest with `docker image inspect postgres:<major> --format '{{index .RepoDigests 0}}'`, and re-check the two pins in `requirements.txt` against `pip freeze` inside the image (`docker run --rm --entrypoint pip cx-voice/mlflow:3.18.0 freeze | grep -iE '^(mlflow|psycopg2|sqlalchemy)'`).

A major PostgreSQL upgrade (for example 19 to 20) is not an image bump: dump with a backup, start a new data dir with the new image and restore into it.

## Security notes

- Basic auth over HTTP is cleartext. On `127.0.0.1` (and through the SSH tunnel, which encrypts the laptop leg) that is acceptable. **Put TLS in front (reverse proxy) before changing the published port to a LAN address**, and do not log real data before that.
- Use `MLFLOW_DEFAULT_PERMISSION=NO_PERMISSIONS` before real data, so new users see nothing until granted.
- PostgreSQL is not published to the host. Only the `mlflow` and `backup` containers reach it, over an internal Docker network.
- Docker group membership is root-equivalent on the host; keep it to people who already have root. `.env` stays mode 600 and out of git; do not print its values.
- The containers drop all capabilities and set `no-new-privileges`.

## Smoke test (used to pin the version)

Run from the repo with `.env` set (`MLFLOW_TRACKING_*`), after install or upgrade. All must pass before changing the pins.

```bash
uv run python - <<'PY'
import mlflow, tempfile, pathlib
mlflow.set_experiment("smoke-0.7")
with mlflow.start_run(run_name="smoke") as run:
    mlflow.log_param("k", "v")
    for step in range(3):
        mlflow.log_metric("loss", 1.0 / (step + 1), step=step)
    p = pathlib.Path(tempfile.mkdtemp()) / "hello.txt"
    p.write_text("artifact ok")
    mlflow.log_artifact(str(p))
c = mlflow.MlflowClient()
r = c.get_run(run.info.run_id)
assert r.data.params["k"] == "v" and "loss" in r.data.metrics
local = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="hello.txt")
assert pathlib.Path(local).read_text() == "artifact ok"
print("smoke ok", mlflow.__version__, run.info.run_id)
PY
```

Then check: an unauthenticated request is rejected (401), a user with only default `READ` cannot log a run, `make mlflow-backup` completes, and `make mlflow-down && make mlflow-up` brings the run back.

## GPU jobs in MLflow

Every `cxv queue` job is recorded in MLflow by the worker (FR-O1, FR-O2). The record goes to the job's own run (`MLFLOW_RUN_ID`, so the ms-swift loss curves and the queue record are one run). A job submitted without one gets a lightweight run `queue-<job_id>`, created just before it starts (child of `CXV_PARENT_RUN_ID` if set; tags `cxv.kind=gpu_job`) and ended FINISHED, FAILED or KILLED (cancelled). When a job ends, its run is ended by the final status if still RUNNING (done FINISHED, cancelled KILLED, else FAILED). `cxv queue worker` start-up closes runs left RUNNING by a crashed worker, and the worker loop closes the runs of jobs cancelled while queued (before each claim, no restart needed). A close that fails is noted on the job (`mlflow run <id> not closed`, cleared when a retry succeeds) and retried every 60 s; a timeout or a busy tracking call stops the scan of other jobs; any other tracking error is noted on its job and the scan goes on; each scan is capped by a time budget of one tracking deadline and resumes after the job it stopped at. It also ends the parent run of a failed or cancelled `cxv train run` job.

Tracking never fails a job and is bounded in time: each MLflow step runs with a 10 s HTTP timeout and one retry under a 60 s overall deadline, and the GPU probe runs in its own thread, so a sick MLflow server or a hung `nvidia-smi` cannot delay the watchdog or the job. The serve alias check (`uat`) after a job is bounded the same way. Only one tracking call runs at a time (a call still running after its deadline makes the next one skip and say so in the note), and `nvidia-smi`, docker and git child processes get no `MLFLOW_*` variables. A skipped record is written in the job note (`cxv queue status`).

| Where | Name | Meaning |
|---|---|---|
| params | `queue.submitted_at`, `queue.image_digest`, `queue.cmd_kind` | when queued, image id at launch, `swift sft` / `swift infer` / program name |
| metrics | `queue.wait_s`, `queue.run_s`, `queue.exit_code` | queue wait, run time, exit code (-9 when the process group was SIGKILLed) |
| metrics | `host.mem_peak_used_gb`, `host.mem_min_available_gb`, `host.mem_used_gb_at_start`, `host.mem_peak_delta_gb` | HOST-wide, from `/proc/meminfo` (unified memory, so GPU memory is included). Other work on the machine is included too: read `host.mem_peak_delta_gb` (peak minus the level at start) for the job's own share, and only when nothing else was running |
| series | `host.mem_used_gb` (step = elapsed seconds, one point per 5 s) | from the watchdog's own polling, no second poller; a series over 5000 points is halved, not cut |
| series | `gpu.util_pct` (same steps) | `nvidia-smi` utilisation; absent when the GPU reports `N/A` |
| tags | `cxv.queue.job_id`, `cxv.queue.status` (`done`, `failed`, `cancelled`), `cxv.watchdog=killed` | `cxv.watchdog` exists only if the watchdog killed the job |

Search filters (UI search box or `search_runs`):

```text
tags.`cxv.kind` = 'gpu_job'
tags.`cxv.watchdog` = 'killed'
tags.`cxv.queue.job_id` = '<job_id>'
metrics.`host.mem_peak_used_gb` > 100
params.`queue.cmd_kind` = 'swift sft' and metrics.`queue.run_s` > 3600
```

## Observing CX Voice in MLflow

Tracking is part of `cxv data build` (task 1.7, FR-D9). Browse the `cx-voice` experiment (UI: `http://localhost:5000` through the SSH tunnel). MLflow 3.18 has two views of the same experiment: **Model training** (runs, metrics, artifacts) and **GenAI** (Traces, Prompts, Evaluations).

### Who ran it: session, task and PR tags

Every run `cxv` creates (data build, publish, label and score experiments, eval, train cycles, queue jobs) copies three optional environment variables into tags: `CXV_SESSION` to `cxv.session`, `CXV_TASK` to `cxv.task` (a task ID such as `1.5`) and `CXV_PR` to `cxv.pr`. Set them in the shell that runs the command, not in `.env` (they differ per work stream): `CXV_SESSION=data-followups CXV_TASK=1.5 CXV_PR=60 uv run cxv data build ...`. `cxv queue submit` stores them with the job, so the job's run and the commands inside it carry the submitter's tags (never the queue worker's own). Judge traces carry them too. A `swift` job submitted by hand without a pre-created run (`cxv train run` pre-creates one) gets its run from the HF callback inside the container, without these tags. Runs always go to `MLFLOW_EXPERIMENT_NAME` (default `cx-voice`): `Default` is refused with a tracking error, any other name logs a warning. Filter: `tags.cxv.session = 'data-followups'`.

### What a data build writes

Every build gets a run from its first second, published or not (`--no-publish`, `--limit` and `--score-limit` pilots included). Name `data-build-<UTC stamp>`; after a successful publish the same run is renamed `data-build-vN` (there is one run per build, never two). It ends FINISHED, FAILED, or KILLED (Ctrl-C, or a Claude usage-limit pause: tag `cxv.status=paused_usage_limit`; re-run the same command to resume).

| What | Where in the UI | Notes |
|---|---|---|
| Run, status, tags `cxv.kind`, `cxv.config_hash`, `cxv.git_sha`, `cxv.publish`, `cxv.status` | Model training, Runs table | `cxv.kind` is `data_build` for builds (train, eval, gate and serve runs will use their own kind) |
| Params: resolved data config (`sources.*`, `score.*`, ...), flags `build.*`, `judge.model`, `judge.rubric_sha` | Run page, Overview and Parameters | the config is also the artifact `resolved.yaml` |
| Live metrics: `stage.<name>.in/out/seconds`, `redact.progress` (step = conversations done), `redact.entities.*`, `demacro.*`, `clean.*`, `score.*`, `judge.*` | Run page, Model metrics; chart a metric across runs on the Runs page | `judge.calls`, `judge.latency_p50_s`, `judge.latency_p95_s`, `judge.fallback_items`, `judge.retries`, `judge.thinking_tokens`, `judge.usage_pauses`; the label stage has its own `judge.label.*` and `label.*`. Calls, latency and tokens count **real `claude` calls** (a batch call once, failed and fallback calls included), not items |
| System metrics `system/*` (CPU, memory, disk, network) | Run page, System metrics | sampled every 10 s |
| Artifacts: `manifest.json`, `stage_summary.json`, `score_distribution.json` | Run page, Artifacts | |
| Review table `review_sample.json`: 50 random scored turns (redacted text only) | Run page, Artifacts (table view) | look at it before `cxv data approve` |
| Judge calls | GenAI, Traces (filter by run, or open the run and its Traces tab) | one trace `judge.score_turn` per sampled verdict (`judge.label_turn` for labels): input = the redacted turn text, model, backend, rubric sha; output = the scores or the unscored reason; attributes `latency_s`, `input_tokens`, `output_tokens`, `thinking_tokens`, `attempts`, `batch_size` and (batched) `batch_id`, the same for every item of one batch call; an unscored call has status ERROR. A batch call that failed or answered only some items also gets one `judge.score_batch` trace (status ERROR; ids and content hashes of its items, the reason, `valid_items`), found by the same `batch_id` |
| Prompts | GenAI, Prompts; the run page lists the linked prompt versions | see Prompts below |

Trace sampling: `CXV_TRACE_SAMPLE` (0 to 1). Default `1.0` with `--score-limit` (pilots), `0.02` otherwise; the sample is deterministic per `custom_id` (per `batch_id` for `judge.score_batch`). **Full scoring runs set `CXV_TRACE_SAMPLE=1.0` in `.env`** so every call and every failed batch is traced (`.env.example` says so). Aggregate `judge.*` metrics cover every call whatever the sample. Traces never hold raw (pre-redaction) text, environment values or credentials; a tracing error logs one warning and scoring continues.

If MLflow is unreachable: a publishing build fails fast (exit 3); with `--no-publish` the build warns once and runs without a tracking run. If it goes away mid-build, logging stops after one warning, tracing is switched off, the trace flush is skipped (otherwise bounded to 15 s) and HTTP retries are short, so the build still ends. `--no-publish` does **create the `cx-voice` experiment if it is missing** (it never touches other experiments); a build run needs it.

Signals: SIGTERM and SIGHUP stop a build like Ctrl-C at any stage and the run ends KILLED (`cxv.status=interrupted`).

The final `result.metrics` of the build are logged when the build ends (not only at publish), so a `--no-publish` run has them too. They are logged at a step after every stage step, so the run page shows them as the latest values. `judge.batch_size` is a param (items per `claude` call).

### Usage-limit resumes: one attempt group

A full scoring run (about 15k judge calls) spans several Claude usage-limit windows. **Approach: one MLflow run per attempt, linked by a tag.** A KILLED run is never reopened (a changed param is rejected, publish renames the run); each `cxv data build` that is re-run after a reset opens a new run:

| Tag | Meaning |
|---|---|
| `cxv.attempt_group` | `sha256(build config hash, judge-store name, pilot flags)[:16]`. The same command resumes the same group; a `--score-limit` / `--limit` / `--label-limit` pilot is another group. After an attempt ends `completed`, the next build starts a new cycle `<group>-c2`, so a rebuild does not inherit the counters of a finished run |
| `cxv.attempt` | 1, 2, ... within the group |
| `cxv.stop_reason` | `completed`, `usage_limit`, `error` (or `interrupted` for Ctrl-C / SIGTERM); `lost` when the attempt was killed hard (SIGKILL) and the next attempt ended its run KILLED |
| `cxv.limit_reset` | the reset time from the CLI text, when it had one (`usage_limit` only) |
| `cxv.stop_stage` | `score` or `label`: where the limit hit |
| `cxv.prev_attempt_run` | run id of the last earlier attempt that had a run (a link to walk back; an attempt with MLflow down has none) |
| `cxv.scored_in_group` | on a build whose cycle has called no judge so far (every verdict from the store): the latest earlier cycle of the group that made real calls, kept in the ledger, so a publish retry inside `-c2` and a second rebuild (`-c3`) still name it. The dataset card names this group. A cycle that only labels (score all stored, label calls) names itself. A rebuild in a **new group** (a config change that keeps the judge store, so every verdict is stored) has no earlier cycle to name: its card names its own group, whose runs show `judge.calls = 0` |

Find a whole run: `tags.cxv.attempt_group = '<group>'`, order by `cxv.attempt`. The published dataset names it: `manifest.json` `build.mlflow_run_id` and `build.attempt_group` (also in the dataset card) point from a Hub revision to the final run, which holds the cumulative figures. Publishing after a completed `--no-publish` full run is a rebuild in a new cycle (`<group>-c2`) that calls no judge: the card's `attempt_group` then names the cycle that did the scoring (`<group>`), and the publish run carries `cxv.scored_in_group`.

**Label stage metrics (G.3).** A grounded build logs the label report as `label.*` metrics and as the artifact `label_report.json`: `label.pool`, `label.sent`, `label.labelled`, `label.failed`, `label.failure.<reason>`, `label.chunk.<label>`, `label.gold.<label>`, `label.retrieved_only.<label>`, `label.has_factual_claims`, `label.all_claims_supported`, `label.calls` (real `claude` calls of this run), `label.latency_p50_s`, `label.latency_p95_s`, `label.fallback_items`, `label.fallback_rate`, `label.retries`, `label.tokens_per_call_p50`, `label.tokens_per_call_p95` (these two only when per-call tokens were recorded), `label.failed_items`, `label.cli.calls`, `label.cli.thinking_tokens`, `label.tokens.{input,cache_read,cache_creation,output}`, `label.wall_seconds`, `label.store_hits`, `label.cache_only` and `label.split.<split>.pool|sent|labelled` for each split labelled (`train` by default; `test` and `eval` with `--label-splits`). With `--label-cache-only`, `label.cache_only=1`, `label.store_hits` is the verdict count and `label.calls` is 0. With `--no-label`, `label.skipped=1`, `label.calls=0` and the artifact is `{"skipped": true}`. A plain (non-grounded) build logs none of these.

**Which store holds the ledger.** A scored build: the score store (it covers the label stage too). An unscored grounded build that still calls the label judge (`--no-score --label-all` or `--label-limit N`): the label store, `$CXV_RUNS_DIR/label/judge-<digest>/attempts.json`, so a long label run has its own group and cumulative `judge.label.*`. No ledger with `--stored-only`, `--no-label` or `--label-cache-only` under `--no-score` (no judge call can hit a limit).

On a usage limit the attempt logs, before it ends KILLED: partial `score.*` (or `label.*`) call metrics (`calls`, `latency_p50_s`, `latency_p95_s`, `fallback_items`, `fallback_rate`, `retries`, `tokens_per_call_p50/p95`, `cli.*`, token counters), the store progress `score.items_done`, `score.items_total`, `score.progress`, and `judge.usage_pauses`.

**Cumulative counters.** The judge resets its real-call counters on every run, so they are persisted per attempt in `$CXV_RUNS_DIR/score/judge-<digest>/attempts.json` (counters, run ids, stop reasons and reset text; no prompts or row text). Every run in a group logs `judge.*`, `judge.label.*`, `score.*` and `label.*` call metrics as the **sum over all attempts so far**, and `attempt.<n>.score.*` / `attempt.<n>.label.*` (`calls`, `input_tokens`, `output_tokens`, `thinking_tokens`, `fallback_items`, `retries`) for each attempt on its own. The final run's `judge.calls` is therefore the total number of real calls of the whole scoring run.

- **MLflow down (`--no-publish`).** The ledger does not need MLflow: the attempt is opened and ended with `run_id` null, its counters count in the next attempt's totals and the cycle continues (a publishing build cannot get here: its preflight exits 3).
- **Killed hard (SIGKILL, power loss).** The entry has no stop reason; its verdicts are in the store but its call counters are lost (not estimated). The next attempt continues the cycle and ends the killed run KILLED with `cxv.stop_reason=lost` if it is still RUNNING. Each live attempt holds a `flock` on `attempts.json.<group>.<n>.live` for the life of its process, and an attempt counts as lost only when that lock is free, so the same command started twice never marks the other, live run lost.
- **Rebuild with nothing to call.** When the group made no real call at all, the real-call metrics of the stage are 0 like `judge.calls` (`<stage>.calls`, `<stage>.cli.calls`, `fallback_items`, `fallback_rate`, `retries`, the `cli.*` and token counters, no latency or per-call token percentiles), and the stage report's estimate from the stored verdicts is logged as `score.calls_from_store` / `label.calls_from_store`. Judges without a real-call counter (the `anthropic` backend, stubs) keep the report's own figures.
- **Per attempt, not cumulative:** `judge.retried_calls`, `judge.traces` and `judge.label.retried_calls` / `traces` count this attempt only.
- **Errors before the judge** (a loader error, say) still use up an attempt number with empty counters; harmless. A publishing build whose MLflow run cannot be opened ends its attempt `error`.
- **Finishing on the other backend** (`--judge-backend anthropic`) changes the build config hash, so it is a new group and the earlier counters are not carried over (the verdicts are: the store is shared).
- **Concurrent builds on one store** (a pilot next to the full run) are safe: every ledger update holds a `flock` on `attempts.json.lock` and writes through a per-process temp file. Deleting `attempts.json` only resets the cumulative counters.

### Judge experiment runs

`python -m cx_voice.data.score_experiment` logs one run `judge-exp-<model>-b<size>-n<N>` per cell (`cxv.kind=experiment`), with `cxv.git_sha`, `cxv.git_dirty` and the scoring prompt (`cxv.prompt.cx-voice-judge-turn-score`, linked on the run page). A cell stopped by a usage limit (or a judge error) logs a **KILLED** run with `cxv.stop_reason`, `cxv.limit_reset`, the partial call counters, the verdicts stored so far and `n_planned`.

GPU job runs (`queue-<job id>`) carry `cxv.git_sha` / `cxv.git_dirty` params from `CXV_GIT_COMMIT` / `CXV_GIT_DIRTY`.

### Search filters and comparing runs

Runs page, search box:

```
tags.cxv.kind = 'data_build'
tags.cxv.kind = 'data_build' and tags.cxv.publish = 'true'
tags.cxv.status = 'paused_usage_limit'
tags.cxv.stop_reason = 'usage_limit'
tags.cxv.attempt_group = '<group>'
tags.cxv.config_hash = '<hash>'
tags.cxv.session = '<session>' and tags.cxv.task = '1.5'
params.judge.rubric_sha = '<sha>'
metrics.judge.latency_p95_s > 30
attributes.status = 'FAILED'
```

Select two or more runs and press Compare: parameters and metrics side by side (same `cxv.config_hash` with different `judge.rubric_sha` shows what a rubric change did to `score.*` and the histogram `score.hist.*`). Traces: GenAI, Traces, filter `status = 'ERROR'` for unscored calls, or `metadata.mlflow.sourceRun = '<run id>'` for one build.

### Prompts

`cxv prompts sync` mirrors the prompts the code uses into the MLflow Prompt Registry (GenAI, Prompts) and prints `name -> version`:

| Prompt | Source |
|---|---|
| `cx-voice-student-system` | `resources/student_system.md` (the neutral prompt) as `common/prompts.py` loads it (comments stripped) |
| `cx-voice-student-system-brand` | `resources/student_system_brand.md`, the brand template with `{brand}` and `{channel}` (spec 2.6) |
| `cx-voice-serving-system` | the template rendered with the `serving` entry of `resources/source_context.yaml` (OPSWAT, web chat) |
| `cx-voice-judge-turn-score` | `resources/scorer_rubric.md` as `data/score.py` loads it (data scoring rubric) |
| `cx-voice-teacher-persona` | `resources/persona.md` as `data/format.py` loads it |

A new version is created only when the text's sha256 differs from the latest version. Version tags `sha256`, `git_sha`, `git_dirty`; commit message `sha256 <12 hex>`. The L2 pairwise rubric (`resources/judge_rubric.md`) is not registered until task 4.2 loads it.

Rules (the registry mirrors what the code did, it never drives it):

- `cxv data build` runs the same sync right after opening its run, tags the run `cxv.prompt.<name>=<version>` and links the versions to it (they show on the run page).
- A **dirty-tree `--no-publish` build creates no versions** (a version should name a commit that exists); its run is tagged `cxv.prompt.<name>=unregistered` unless the latest version already has the same text.
- The alias **`in-use`** (not `production`: alias names belong to the model lifecycle) moves only on a **published build from a clean tree**. `cxv prompts sync` registers versions on a clean tree and never moves the alias.
- When publishing, a registry failure fails the build; otherwise it warns once.

MLflow also tries to link a new prompt to the "active" experiment from a background thread; the sync waits for that thread and sets the `cx-voice` link itself, so there is no "Failed to tag prompt" warning and no link to the Default experiment.

**The code is the source of truth.** Nothing loads prompt text from MLflow at runtime; the registry is for visibility and lineage (which prompt text produced which dataset, in a diff view across versions). To change a prompt, edit the file in `resources/`, review it in a PR, and the next build or `cxv prompts sync` registers it. Never edit a prompt in the UI: the next sync would not see it and the code would not use it.

### Credentials and error text

MLflow's background threads (system metrics, async trace export) read the login from the process env at request time, so during `cxv data build` `MLFLOW_TRACKING_*` are in the process env until the build ends (with short HTTP timeouts and retries). The `claude -p` child gets an allowlist only (`judge_cli.KEEP_VARS`: PATH, HOME, locale, TERM, TMPDIR, `XDG_*`, proxies, CA bundles, `CLAUDE_CONFIG_DIR`), so no `HF_TOKEN`, `MLFLOW_*` or API key; redaction workers drop `MLFLOW_*` and `HF_TOKEN` too.

A failed run is tagged with the status and the exception class only (`cxv.status`, `cxv.error_type`). The full error message can contain row text, so it is printed on stdout and never sent to MLflow.

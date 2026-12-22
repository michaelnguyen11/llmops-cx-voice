# One-GPU queue and memory watchdog (ADR-011)

Every GPU job runs through `cxv queue`. One worker runs one job at a time, stops `cx-voice-serve`
before the job, and kills the job if host memory gets too low. Read ADR-011 for the reasons.

Defaults: `CXV_MEM_FLOOR_GB=18`, `CXV_JOB_MEM_LIMIT_GB=100`, `CXV_WATCHDOG_MAX_READ_FAILURES=5`.
State and logs live under `CXV_CACHE_DIR` (default `~/.cache/cx-voice`).

## What the worker does per job

For each queued job, oldest first:

1. Marks the job `running`.
2. Stops the serve project: `deploy/serve/ctl.sh down`. It then checks that no `cx-voice-serve`
   container is left.
3. Checks that `127.0.0.1:<port>` (the `port` in `configs/serve/serve.yaml`, 8000 by default) answers nothing. If serve still answers, the job
   is refused (exit 3, note `refused: ...`).
4. Starts the job.
   - With `--image swift` (or `--image eval`: `cx-voice-swift:eval`, `swift eval` only, built by
     `scripts/gb10/build-eval-image.sh`): resolves the image id of `cx-voice-swift:latest` (refused if missing) and
     runs `docker run --rm --gpus all --ipc=host --network host` with:
     - label `cxv.job=<job_id>`;
     - `--user` of the worker user;
     - `--memory` and `--memory-swap` set to `CXV_JOB_MEM_LIMIT_GB`;
     - the repo at `/workspace`, caches under `/cx-cache`, the Hugging Face cache at `/hf-cache`;
     - the repo `.env` masked inside the container (`/dev/null` over it).
   - Secrets go in by name (`-e NAME`), taken from the worker's environment. Nothing is printed.
   - Without an image: the job runs on the host.
   - Only allowlisted variables reach the job (`src/cx_voice/ops/launcher.py`). Server-side secrets
     such as `POSTGRES_PASSWORD` and `CXV_PSEUDONYM_SALT` are not passed.
5. Watches host `MemAvailable` every 0.5 s. If it drops below `CXV_MEM_FLOOR_GB`, the watchdog
   sends SIGKILL to the job and `docker kill`s its labelled containers. It fails closed: if
   `/proc/meminfo` cannot be read 5 polls in a row, the job is killed and the note says
   `watchdog blind: meminfo unreadable`.
6. After the job ends, for any container job, the worker runs `docker kill` on all containers
   labelled `cxv.job=<job_id>`. A `docker run` client that exits does not prove its container is gone.
7. Restarts serve (`ctl.sh up`) only if the MLflow alias `uat` exists.
   - If MLflow cannot be asked, serve stays stopped and the job note says
     `serve left stopped: cannot check alias uat`. Start it by hand with `make serve-up` once MLflow
     is back.
   - If the job had an MLflow child run and did not succeed, the run is marked FAILED.

Cancel: a queued job is marked `cancelled`. A running job gets SIGTERM, then SIGKILL after a
10 s grace. Stopping the worker (`systemctl --user stop cxv-queue`) also stops the running job and
does not restart serve.

Time limit: `cxv queue submit --max-seconds N` (or `cxv train run --max-seconds N`) makes the
worker stop the job after N s of run time, the same way as a cancel (SIGTERM, SIGKILL after the
grace, containers removed). The limit is enforced inside the worker that runs the job, next to the
watchdog, so no extra process has to stay alive for it (pilot A and B used a host-side sidecar
script for this; one failed `cxv queue status` call stopped it for 59 s during pilot B). The job
ends `failed` with `timed_out: true` and note `time limit reached: stopped after N s`; its MLflow
run gets param `queue.max_seconds` and tag `cxv.queue.timed_out=true` (a watchdog kill or a
cancel in the grace period keeps `timed_out: true`). The limit counts from the start of the job's
process: stopping serve and resolving the image are not included (they are in `queue.run_s`).
Use it for every approved time box (for example a 2.5 h hard stop: `--max-seconds 9000`).

**Before relying on it, make sure the worker runs this code.** A worker started from older code
silently drops `max_seconds` (its `Job` does not know the field) and runs the job with no limit:

1. With no job running (`cxv queue list`), restart the worker on this version:
   `systemctl --user restart cxv-queue`, or stop and start your own `cxv queue worker`.
2. After the job turns `running`, `cxv queue status <job_id>` must still show a non-null
   `max_seconds`. `null` means an old worker took it: cancel it, or enforce the time box another
   way, and fix the worker first.

## Install the worker

The worker runs as the `cxv-queue` systemd user unit from a stable checkout (a detached git
worktree outside `.claude/worktrees/`, with its own `.venv` from `make setup`), never from a
session worktree, which goes away with its session. Config and secrets come only from the
repo-root `.env` (mode 600), which cxv reads through `CXV_ENV_FILE` (the unit sets only that; no
`EnvironmentFile=`, which would turn empty keys into set-but-empty variables). Nothing goes in
`/etc`. The unit runs plain `docker`, so the user needs the docker group.

```bash
deploy/systemd/install.sh [--env-file <repo root>/.env] [--no-start] <stable checkout>
systemctl --user status cxv-queue
journalctl --user -u cxv-queue -n 50
```

The installer refuses a checkout under `.claude/worktrees/`, an env file under `/etc` or readable
by others, and a `CXV_MEM_FLOOR_GB` below 18 or not a number. `--no-start` enables the unit without starting it
(cut-over from a hand-run worker; see `gb10-notes.md`, "Queue worker as a systemd user service",
for the GB10 setup, the cut-over and the reboot drill). The worker filters the environment before
each job. Running after logout or at boot needs linger, once (on the GB10 this worked without
sudo):

```bash
loginctl enable-linger "$USER"
```

## Submit and manage jobs

```bash
uv run cxv queue submit --image swift -- swift sft configs/swift/smoke/sft-qwen35-0.8b.yaml --dataset <file>
uv run cxv queue list
uv run cxv queue status <job_id>
uv run cxv queue cancel <job_id>
```

`submit` prints the job id as JSON. The worker picks the job up on its own when it runs as a
service. To drain the queue in the foreground instead (the smoke test does this):

```bash
uv run cxv queue worker --once
```

`--once` exits 0 when the queue is drained, or 3 if any job was refused. A second worker exits 3
(another worker holds `worker.lock`).

Plain jobs (no `--image`) run on the host. If such a job starts its own container, it must add
`--label cxv.job="$CXV_JOB_ID"` itself.

## Where state and logs live

```text
~/.cache/cx-voice/queue/
  queue.lock          short lock around state changes (`cxv serve set-stage uat` holds it for
                      the whole restart, minutes; see below)
  claims.holder       who holds queue.lock for a serve stage change (pid, start time); removed on exit
  worker.lock         one worker at a time
  jobs/<job_id>/job.json     state, exit code, note, image id, memory peak,
                             worker_git_sha / _dirty / _untracked_code
  jobs/<job_id>/output.log   stdout and stderr of the job
  jobs/<job_id>/cancel       cancel marker (only while running)
```

### Which code did a job run

The container mounts the worker's own checkout as `/workspace`, not the submitter's, so a job runs
whatever that checkout holds. When the worker claims a job it records, from the repo of the running
`cxv` (before serve stops and the container starts):

- `worker_git_sha`: `git rev-parse HEAD`; `unknown` if git fails (the job still runs, with a note).
- `worker_git_dirty`: tracked files modified or staged (`git status --porcelain --untracked-files=no`).
  Untracked files are ignored here because every worktree has scratch files; `null` if git failed.
- `worker_git_untracked_code`: untracked, non-ignored files under `plugins/`, `configs/`,
  `scripts/` or `src/` (the OPSD plugin imports `cx_voice` from the mounted `/workspace/src`). A
  mounted untracked plugin, config or module changes behaviour, so a candidate run should have
  `worker_git_dirty: false` and `worker_git_untracked_code: false`.

The same sha reaches the job as `CXV_WORKER_GIT_SHA` and is tagged `cxv.worker_git_sha` /
`cxv.worker_git_dirty` / `cxv.worker_git_untracked_code` on the job's MLflow run (`MLFLOW_RUN_ID`),
on the train parent run
(`CXV_TRAIN_PARENT_RUN_ID`) and on the `queue-<job_id>` run. Tagging is bounded and best effort: a
down MLflow adds a note ("worker git tags not set") and never fails the job; job.json is the source of
truth. Jobs claimed by a worker from before R.12 have an empty sha.

`worker_git_*` is the lineage of record. It differs from `CXV_GIT_COMMIT` / `CXV_GIT_DIRTY`, which the
launcher computes later, at launch, and whose dirty flag also counts untracked files.

Job ids start with a nanosecond timestamp, so sorting them gives FIFO order.

```bash
tail -f ~/.cache/cx-voice/queue/jobs/<job_id>/output.log
```

## Docker group not active in the session

`docker` may fail with a permission error when your login session was opened before you were
added to the `docker` group (group changes apply at login). Run docker through `sg` instead:

```bash
# in .env (the worker, serve and the smoke script all read it)
CXV_DOCKER_CMD="sg docker -c"
```

or export it for one command: `CXV_DOCKER_CMD="sg docker -c" uv run cxv queue worker --once`.
Log out and back in to remove the need.

Symptom: the worker refuses a job with `cannot stop cx-voice-serve: ctl.sh down failed: permission
denied ... docker.sock`. `ctl.sh` already uses `CXV_DOCKER_CMD`; check that the line in `.env` is
not empty (`CXV_DOCKER_CMD=` means plain `docker`).

## Empty root-owned `.env` in a worktree

Before the fix for this, a job submitted from a git worktree without its own `.env` left an empty,
root-owned, mode-644 `.env` there (docker creates a missing bind-mount target), and every `cxv`
command in that worktree then refused it as "accessible by others". Delete that file
(`rm .env`, the worktree directory is yours) and use `CXV_ENV_FILE`.

## What a job container can see of your secrets

The launcher masks (`--mount type=bind,source=/dev/null,target=<path>,readonly`) every env file
that exists in the repo when the job starts: `.env*` (`.env.local`, `.envrc`, ...), `*.env` and
`*.env.*` (`prod.env.gpg`, `foo.env.bak`), case-insensitive, at any depth, plus an in-repo
`CXV_ENV_FILE` whatever its name. `.env.example` is not masked; `.git`, `.venv`, `node_modules` and tool
caches are not searched. Missing files are never masked (that created root-owned files on the host).

Gaps:
- Secrets under other names (`secrets.yaml`, `token.txt`, a key in a notebook) are visible.
- An env file created in the repo while a job runs is visible (the repo is mounted read-write).
- An env file deleted between the scan and `docker run` (milliseconds) is recreated by docker,
  empty and root-owned, as in the old bug.

A job is refused (`cannot mask env file ...: rename it`) when an env file's name has a control
character (newline, tab, CR) or ends in whitespace: docker's `--mount` parser would misread it.

Keep secrets only in the repo-root `.env`, never in a worktree. If a job ever needs a stronger
guarantee, the alternative is an allow-list: bind-mount only what jobs read (`src`, `plugins`,
`configs`, `scripts`, `pyproject.toml`, `uv.lock`) read-only, plus the runs and cache mounts. It hides
everything else, but each new job input needs a launcher change and a GPU smoke test.

## Stale job files

Job folders from before the re-scaffold (the previous setup) may still be in
`~/.cache/cx-voice/queue/jobs/`. The worker skips files it cannot read and names them in its log.
They are safe to archive. Stop the worker first, then move them out of `jobs/`:

```bash
systemctl --user stop cxv-queue
mkdir -p ~/.cache/cx-voice/queue-archive
mv ~/.cache/cx-voice/queue/jobs/<old_job_id> ~/.cache/cx-voice/queue-archive/
systemctl --user start cxv-queue
```

## Host-heavy commands are memory tenants

Memory is unified, so `cxv data build`, `cxv eval select`, `cxv eval grounded`,
`python -m cx_voice.eval.drift score` and `python -m cx_voice.eval.brand_swap score` share the pool
with the running GPU job. Each preflights against the running queue job: with a job RUNNING and
`MemAvailable` minus the command's budget (data build 16 GiB, the others 3 GiB) below
`CXV_MEM_FLOOR_GB` it refuses (exit 3) and names the job. `--force-mem` overrides.

What this is: a guard that stops a host command from pushing a running job toward the watchdog
floor. It prevents kills, not dips. It would NOT have refused the measured R2b incident (about
50 GiB available - 16 = 34, above the 18 floor): that build was allowed to dip MemAvailable and
the job was never at risk. Workers started from code older than R.11 do not have the check, so the
manual rule (no host data builds during a long GPU run) still applies to commands run from such a
checkout.

Left out on purpose: `cxv train generate --score-only` (its host part is MLflow trace logging).

## Reading a job's memory in MLflow

- `host.mem_used_gb`: whole host, every tenant.
- `job.container_cpu_mem_gb`: the container's cgroup `memory.current`. It EXCLUDES CUDA allocations
  on the GB10 (measured 4.3 GB for a job whose GPU memory was 46 GiB). If the cgroup file cannot be
  found, `docker stats --no-stream` is used at most once a minute; it excludes inactive file cache,
  so that series is defined slightly differently.
- `job.gpu_mem_gb`: `nvidia-smi --query-compute-apps` used memory, summed (one GPU, one job).
- Job total = `job.container_cpu_mem_gb` + `job.gpu_mem_gb`. Only what host used has beyond that
  total and beyond the pre-job baseline (`host.mem_used_gb_at_start`) belongs to other tenants.
- Peaks: `job.container_cpu_mem_peak_gb`, `job.gpu_mem_peak_gb`. The watchdog acts on host
  `MemAvailable` only.

## Checks

- A running job never overlaps serve: `deploy/serve/ctl.sh status` shows no containers during a job.
- `nvidia-smi` and `free -g` during a job show the memory in use. If `MemAvailable` nears the floor,
  the watchdog kills the job; the job record then says `killed by memory watchdog at ... GiB`.
- Memory caps on unified memory are not verified (see `gb10-notes.md`). The watchdog is the real guard.

## Queue lock held by `cxv serve set-stage`

`cxv serve set-stage uat vK` holds `queue.lock` from the RUNNING-job check until the alias is set
or the rollback ends (a restart plus a possible model download: minutes), so serve and a job never
overlap. Meanwhile:

- the worker does not claim: `_claim_next` returns at once and the normal poll retries;
- a serve restart after a job that finds the lock busy is deferred (job note `serve restart
  deferred`) and retried on every worker poll until it gets the lock; `compose up -d` leaves a
  running serve alone, and the `uat` alias check still decides whether serve starts;
- `cxv queue submit` and `cancel` print once to stderr that a serve stage change holds the queue
  lock (with the holder from `claims.holder`), retry, and after `CXV_QUEUE_LOCK_TIMEOUT_S` seconds
  (default 900; process env or `.env`) exit 3 with `queue lock still held by serve set-stage (pid
  ..., since ...)`. A stale marker after a crashed holder is harmless: the lock itself is released
  by the OS, and the marker is only read while the lock is busy.
- `cxv queue list` and `status` never wait.

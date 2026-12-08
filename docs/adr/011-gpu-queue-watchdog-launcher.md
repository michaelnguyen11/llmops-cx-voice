# ADR-011: One-GPU queue, memory watchdog and GPU container launcher

- **Status:** Accepted
- **Date:** 2026-12-08
- **Task:** R.6 (rebuild); runbook in R.9
- **Serves:** FR-O1, FR-O2, NFR-4 (memory), NFR-6 (secrets), NFR-1 (lineage)

## Context

The GB10 has one GPU and 128 GB of unified memory. An out-of-memory does not fail a process; it hangs the whole box. Every GPU step is an ms-swift command in the `swift` image (ADR-012/013), and `swift deploy` (`cx-voice-serve`) holds the served model in the same memory.

Problems a queue alone does not solve:

1. A label by convention is forgotten. Killing a `docker run` client does not stop its container, so an unlabelled container survives a watchdog kill and keeps the memory.
2. The worker user unit loads the whole `.env`, so without a filter every job inherits server-side secrets (`POSTGRES_PASSWORD`, `MLFLOW_AUTH_ADMIN_*`, `MLFLOW_FLASK_SERVER_SECRET_KEY`).
3. SIGTERM plus a 10 s grace is too slow against a memory hog on a unified-memory box.
4. A served model and a training job cannot share the memory.

## Decision

**Queue.** `cxv queue` is a one-GPU FIFO queue. One worker (`systemctl --user` unit, lock file; a second worker exits 3) runs one job at a time. State and logs live under `CXV_CACHE_DIR/queue`. On start, the worker marks any job left `running` by a dead worker as `failed` ("worker died").

**Serve around a job.** Before a GPU job the worker stops the `cx-voice-serve` Compose project (`docker compose down` through `deploy/serve/ctl.sh`; `up` restarts it; user level, no sudo). It then checks that the container is gone and nothing answers on the serve port; otherwise the job is refused (exit 3, note `refused: ...`). After the job, the worker starts `cx-voice-serve` again only if the MLflow alias `uat` exists. If the alias cannot be checked (MLflow unreachable), serve stays stopped and the job record says why.

**Watchdog.** The watchdog polls host `MemAvailable` and kills the job when it drops below `CXV_MEM_FLOOR_GB` (default 18). A breach is an emergency kill: SIGKILL to the job's process group at once, and from the watchdog thread itself `docker kill` of the containers labelled `cxv.job=<job_id>`. It fails closed: if `/proc/meminfo` is unreadable for `CXV_WATCHDOG_MAX_READ_FAILURES` polls in a row (default 5, about 2.5 s), it kills the job and records `watchdog blind: meminfo unreadable`. SIGTERM, a 10 s grace, then SIGKILL is used only for user cancel and worker shutdown. After any cancel, kill or worker crash, the worker runs `docker kill` on all containers labelled `cxv.job=<job_id>`.

**GPU launcher.** `cxv queue submit --image swift -- <cmd...>` stores the image with the job; the worker builds the `docker run` itself:

- `--rm --gpus all --ipc=host --network host` (MLflow listens on 127.0.0.1), `--label cxv.job=<job_id>`, `--user <uid>:<gid>` of the worker user (no root-owned files in the repo);
- `--memory` and `--memory-swap` set to `CXV_JOB_MEM_LIMIT_GB` (default 100), so a runaway job is stopped by the cgroup before it starves the host (GB10 caveat in `docs/runbooks/gb10-notes.md`: on unified memory the cap may not charge GPU allocations);
- mounts: repo at `/workspace` (working directory), `<CXV_CACHE_DIR>/container` at `/cx-cache`, the Hugging Face cache (`$HF_HOME` or `~/.cache/huggingface`) at `/hf-cache`, and `CXV_RUNS_DIR` at the same path, so `output_dir` in `resolved.yaml` is valid on both sides; `HOME`, `XDG_CACHE_HOME`, Triton and Inductor caches point inside `/cx-cache`, so nothing is written into the repo;
- the only image is `swift`: the image id of `cx-voice-swift:latest` is resolved at launch, stored in the job record and passed as `CXV_CONTAINER_DIGEST`; the launch is refused (exit 3) if it cannot be resolved;
- `CXV_GIT_COMMIT` / `CXV_GIT_DIRTY` are computed on the host (a worktree `.git` is not usable in the container).

Plain `submit -- <cmd>` stays for non-container jobs and runs on the host. If such a job starts its own container, it must add `--label cxv.job="$CXV_JOB_ID"` itself.

**Env allowlist for every job**, plain or container (NFR-6): a small host base (`PATH`, `HOME`, `DOCKER_HOST`, ...), `HF_TOKEN`, `HF_ORG`, `MLFLOW_TRACKING_URI/USERNAME/PASSWORD`, `MLFLOW_EXPERIMENT_NAME`, `CXV_RUNS_DIR`, the non-secret `CXV_*` settings, `CXV_PARENT_RUN_ID` and `CXV_JOB_ID`. Secrets reach a container as `-e NAME` (value from the docker client's environment), never in the command line. `CXV_PSEUDONYM_SALT` and all server-side secrets are not passed. The user unit may keep `EnvironmentFile=.env`; the worker filters before `Popen`.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Job authors label their own containers | Forgotten labels leave containers running after a kill; the worker building the `docker run` makes it impossible to forget. |
| Rely on the `--memory` cgroup cap only | The cap bounds one container; the watchdog watches the whole host (serve, MLflow, page cache). Both are needed. |
| Pass the whole `.env` to jobs | Leaks server-side secrets into every job (NFR-6). |
| Keep serve running during jobs | Model and job share unified memory; an OOM hangs the box. |

## Consequences

- Every GPU container is labelled, bounded in memory, runs as the worker user and is killed with its job.
- No root step: the queue is a user unit, `cx-voice-serve` and MLflow are user-level Compose projects.
- UAT is offline while a GPU job runs; serve comes back on its own after the job if `uat` is set.
- Allowlist maintenance: a new setting that a job needs must be added to the allowlist in `src/cx_voice/ops/launcher.py`. Forgetting it fails loudly in the job, not silently by leaking.
- The repo is mounted read-write at `/workspace`; tools must keep their output in `/cx-cache`, `CXV_RUNS_DIR` or another explicit path.
- `--memory` is a cgroup cap, not a replacement for the watchdog: the watchdog still watches host `MemAvailable`.

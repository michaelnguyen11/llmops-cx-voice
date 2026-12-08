# ADR-011: Ollama as a user-level Compose service; queue-built GPU launcher

- **Status:** Accepted. The Ollama parts are superseded by ADR-013: the queue stops/starts `cx-voice-serve` (`swift deploy`) instead, and the launcher runs only the `swift` image. The launcher, labels, memory cap, env allowlist and watchdog stand
- **Date:** 2026-12-08
- **Supersedes:** the Ollama stop/start mechanism (systemd unit + polkit rule) and the "label convention" of ADR-006 (one-GPU FIFO queue + memory watchdog; summarised in `docs/architecture/architecture.md` section 9, no file). The queue, the single GPU job rule and the watchdog floor of ADR-006 stay.
- **Task:** 0.5
- **Serves:** FR-O1, FR-O2, NFR-4 (memory), NFR-6 (secrets), NFR-1 (lineage)

## Context

ADR-006 stopped and started the system `ollama.service` through systemd and a polkit rule, and asked job authors to start GPU containers with `--label cxv.job=$CXV_JOB_ID`. Review found problems:

1. The polkit rule and system unit need sudo and are easy to leave half-installed. The MLflow stack (ADR-009) already runs as a user-level Compose project; Ollama should match.
2. A stopped compose project does not prove port 11434 is free: the old system `ollama.service` may still be installed and running.
3. A label by convention is forgotten. Killing a `docker run` client does not stop its container, so an unlabelled container survives a watchdog kill and keeps the memory.
4. The worker user unit loads the whole `.env`, so every job inherited server-side secrets (`POSTGRES_PASSWORD`, `MLFLOW_AUTH_ADMIN_*`, `MLFLOW_FLASK_SERVER_SECRET_KEY`).
5. The watchdog's SIGTERM + 10 s grace is too slow against a memory hog on a unified-memory box.

## Decision

**Ollama** runs as the Compose project `cx-voice-ollama` (`deploy/ollama/compose.yaml`, `restart: unless-stopped`). The worker runs `docker compose stop|start ollama`: no sudo, no polkit. After the stop the worker verifies the container is gone **and** that nothing answers on `OLLAMA_HOST` (`/api/version`, 2 s timeout). If something does (usually the system `ollama.service`: `sudo systemctl disable --now ollama`), the job is refused with exit 3 and a message naming that cause. It restarts Ollama after the job only if the `cx-voice:uat` manifest exists on disk.

**Watchdog breach is an emergency kill.** On a memory breach (or a blind watchdog) the process group gets SIGKILL immediately and the watchdog thread itself calls back into the queue, which runs `docker kill` on containers labelled `cxv.job=<job_id>`. SIGTERM, grace period, then SIGKILL stays only for user cancel and worker shutdown.

**GPU launcher.** `cxv queue submit --image {sft,opd} -- <cmd...>` stores the image with the job; the worker builds the `docker run` itself:

- `--rm --gpus all --ipc=host --network host` (MLflow listens on 127.0.0.1), `--label cxv.job=<job_id>`, `--user <uid>:<gid>` of the worker user (no root-owned files in the repo);
- `--memory` and `--memory-swap` set to `CXV_JOB_MEM_LIMIT_GB` (default 100), so a runaway job is stopped by the cgroup before it starves the host;
- mounts: repo at `/workspace` (working directory), `<CXV_CACHE_DIR>/container` at `/cx-cache`, the Hugging Face cache (`$HF_HOME` or `~/.cache/huggingface`) at `/hf-cache`; `HOME`, `XDG_CACHE_HOME`, `UNSLOTH_COMPILE_LOCATION`, Triton and Inductor caches point inside `/cx-cache`, so nothing is written into the repo;
- the image id of `cx-voice-<image>:latest` is resolved at launch, stored in the job record and passed as `CXV_CONTAINER_DIGEST`; the launch is refused if it cannot be resolved;
- `CXV_GIT_COMMIT` / `CXV_GIT_DIRTY` are computed on the host with `cx_voice.common.lineage.git_state()` (a worktree `.git` is not usable in the container).

Plain `submit -- <cmd>` stays for non-container jobs and runs on the host.

**Env allowlist for every job**, plain or container (NFR-6): a small host base (`PATH`, `HOME`, `DOCKER_HOST`, ...), `HF_TOKEN`, `HF_ORG`, `MLFLOW_TRACKING_URI/USERNAME/PASSWORD`, `MLFLOW_EXPERIMENT_NAME`, `OLLAMA_HOST`, the non-secret `CXV_*` settings, `CXV_PARENT_RUN_ID` and `CXV_JOB_ID`. Secrets reach a container as `-e NAME` (value from the docker client's environment), never in the command line. `CXV_PSEUDONYM_SALT` and all server-side secrets are not passed. The user unit may keep `EnvironmentFile=.env`; the worker filters before `Popen`.

## Consequences

- One mechanism (Docker Compose, user level) for MLflow and Ollama; no root step except the one-time disabling of the old system service.
- Every GPU container is labelled, bounded in memory, runs as the worker user and is killed with its job.
- Allowlist maintenance: a new setting that a job needs must be added to the allowlist in `src/cx_voice/ops/launcher.py`. Forgetting it fails loudly in the job, not silently by leaking.
- The repo is mounted read-write at `/workspace`; tools must keep their output in `/cx-cache` (or an explicit path), which the cache env vars already ensure for Unsloth, Triton and Inductor.
- `--memory` is a cgroup cap, not a replacement for the watchdog: the watchdog still watches host `MemAvailable`.

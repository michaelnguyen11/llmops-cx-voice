# Runbook: one-GPU queue and memory watchdog (task 0.5, FR-O1, FR-O2, NFR-4)

Jobs run one at a time. Before each job the worker stops Ollama; after it, Ollama is restarted only if the `cx-voice:uat` manifest exists under the Ollama models dir (checked on disk, so it works while Ollama is stopped). Ollama is a user-level Docker Compose service (`deploy/ollama/compose.yaml`, project `cx-voice-ollama`); the worker runs `docker compose -p cx-voice-ollama -f deploy/ollama/compose.yaml stop|start ollama`. No sudo, no polkit. The watchdog polls `MemAvailable` and kills the job when it drops below `CXV_MEM_FLOOR_GB` (default 18): SIGKILL to the process group at once, and from the watchdog thread `docker kill` of the containers labelled `cxv.job=<job_id>`. Only user cancel and worker shutdown use SIGTERM, then SIGKILL after 10 s. See ADR-011.

The watchdog fails closed: if `/proc/meminfo` is unreadable for `CXV_WATCHDOG_MAX_READ_FAILURES` polls in a row (default 5, about 2.5 s), it kills the job and records `watchdog blind: meminfo unreadable`.

If Ollama cannot be stopped, the job is not started: status `failed`, exit code 3, note `refused: ...`. "Stopped" means the compose container is gone and nothing answers on `OLLAMA_HOST` (`/api/version`). If something does, the note names the likely cause: the old system `ollama.service` (fix: `sudo systemctl disable --now ollama`, see Migration). Check with `ss -ltn | grep 11434`.

## Install (on the GB10, no sudo)

Secrets and settings live in the gitignored `.env` at the repo root (copy `.env.example`, `chmod 600`). There is no /opt deployment: the unit runs from the repo checkout.

```bash
uv sync                                   # creates .venv with the cxv entry point
make ollama-up                            # Ollama container on 127.0.0.1:11434 (GPU)
deploy/systemd/install.sh                 # optional arg: [REPO_PATH]
```

`install.sh` renders `deploy/systemd/cxv-queue.service` into `~/.config/systemd/user/`, then runs `systemctl --user daemon-reload` and `enable --now`. Check `systemctl --user show cxv-queue -p KillMode` prints `KillMode=mixed`. For the worker to run after logout and at boot, run once `loginctl enable-linger $USER` (this may need sudo on your host).

`make ollama-up|ollama-down|ollama-logs` refuse to run if `.env` is missing or not mode 600 and honour `CXV_ENV_FILE`. Models live in `CXV_OLLAMA_MODELS_DIR` (default `~/.local/share/cx-voice/ollama`, absolute path). The container has `restart: unless-stopped`, so a stop by the queue survives a reboot. The worker reads `CXV_OLLAMA_MODELS_DIR` from its environment (the user unit loads `.env`) to find the manifest. Do not use `make ollama-down` while the queue runs: it removes the container and the worker could not start it again (run `make ollama-up`).

The queue state lives in `~/.cache/cx-voice` (override with `CXV_CACHE_DIR`; `~` is expanded by the code). The worker user only needs to be in the `docker` group.

## Migration from the system Ollama service (one time, needs sudo)

```bash
sudo systemctl disable --now ollama
sudo rm -f /etc/polkit-1/rules.d/50-cxv-ollama.rules
sudo rm -rf /etc/systemd/system/ollama.service.d /etc/systemd/system/cxv-queue.service   # if installed earlier
sudo systemctl daemon-reload
make ollama-up
```

Models pulled by the system service are in `/usr/share/ollama/.ollama/models`; copy or re-create them into `CXV_OLLAMA_MODELS_DIR` (or `ollama pull` again through the container) before relying on `cx-voice:uat`.

## Jobs that run containers (the launcher)

Use `--image` and the worker builds the `docker run` for you (ADR-011):

```bash
uv run cxv queue submit --image sft -- cxv train sft --model ... --config ...
uv run cxv queue submit --image opd -- python -m pytest -m smoke -s -p no:cacheprovider tests/smoke
```

`make sft` and `make opd` do this. The worker adds `--rm --gpus all --ipc=host --network host --label cxv.job=<job_id> --user <uid>:<gid>`, a `--memory`/`--memory-swap` cap of `CXV_JOB_MEM_LIMIT_GB` GiB (default 100), the repo at `/workspace` (working dir), `<CXV_CACHE_DIR>/container` at `/cx-cache` and the Hugging Face cache (`$HF_HOME` or `~/.cache/huggingface`) at `/hf-cache`. `HOME`, `XDG_CACHE_HOME`, `UNSLOTH_COMPILE_LOCATION`, Triton and Inductor caches point into `/cx-cache`, so nothing lands in the repo. The image id of `cx-voice-<image>:latest` is resolved at launch, stored in the job record (`cxv queue status` shows it) and passed as `CXV_CONTAINER_DIGEST`; `CXV_GIT_COMMIT`/`CXV_GIT_DIRTY` come from the host. If the image cannot be resolved the job is refused (exit 3).

Environment: every job (plain or container) gets an allowlist only: `HF_TOKEN`, `HF_ORG`, `MLFLOW_TRACKING_URI/USERNAME/PASSWORD`, `MLFLOW_EXPERIMENT_NAME`, `OLLAMA_HOST`, `CXV_MEM_FLOOR_GB`, `CXV_GPU_MEM_FRACTION`, `CXV_WATCHDOG_MAX_READ_FAILURES`, `CXV_JOB_MEM_LIMIT_GB`, `CXV_PARENT_RUN_ID`, `CXV_JOB_ID` plus a host base (`PATH`, `HOME`, ...). `POSTGRES_PASSWORD`, `MLFLOW_AUTH_ADMIN_*`, `MLFLOW_FLASK_SERVER_SECRET_KEY` and `CXV_PSEUDONYM_SALT` never reach a job, although the user unit loads the whole `.env`. To expose another setting, add it to `src/cx_voice/ops/launcher.py`.

Plain `submit -- <cmd>` runs on the host. If such a job starts its own container it must add `--label cxv.job="$CXV_JOB_ID"` itself, otherwise the cleanup after cancel or a watchdog kill cannot find it:

```bash
uv run cxv queue submit -- sh -c 'docker run --rm --gpus all --label cxv.job="$CXV_JOB_ID" IMAGE cmd...'
```

Killing a `docker run` client does not stop its container, so after a cancel, kill or worker crash the worker (and, on a memory breach, the watchdog thread immediately) runs `docker kill` on all containers labelled `cxv.job=<job_id>`.

## Submit and inspect a job

```bash
uv run cxv queue submit -- python -m some.module --arg 1   # host job; prints the job id
uv run cxv queue submit --image opd -- python -m some.module   # container job
uv run cxv queue list
uv run cxv queue status <job_id>
uv run cxv queue cancel <job_id>     # queued: cancelled; running: SIGTERM to its group
tail -f ~/.cache/cx-voice/queue/jobs/<job_id>/output.log
```

Always put `--` before the command. Without a systemd worker, run `uv run cxv queue worker --once` to drain the queue in the foreground. A second worker exits with code 3 (lock held). `--once` exits 3 if a job was refused because Ollama could not be stopped. On start the worker marks any job left `running` by a dead worker as `failed` ("worker died"). SIGTERM/SIGINT to the worker stops the current job (SIGTERM, then SIGKILL after the grace period), restores Ollama per the usual rule and exits.

Inside a GPU job, call `cx_voice.ops.watchdog.cap_gpu_memory()` once at start. It sets `torch.cuda.set_per_process_memory_fraction` from `CXV_GPU_MEM_FRACTION` (default 0.85).

## OOM-watchdog drill (run only with the user's approval)

Goal: show the watchdog kills a job before free memory reaches the floor, and the GB10 stays responsive. Do not run while anyone depends on Ollama; the drill stops it.

1. Record state: `free -g`, `docker ps --filter name=ollama`, `systemctl --user is-active cxv-queue`.
2. Lower the floor so a harmless job trips it: set `CXV_MEM_FLOOR_GB` to a value just above the current MemAvailable (for example `free -g` available + 5) in the repo `.env`, then `systemctl --user restart cxv-queue`. This avoids allocating real memory.
3. Submit a sleeper: `uv run cxv queue submit -- python -c "import time; time.sleep(300)"`.
4. Expected within about a second of start: the job is killed. `uv run cxv queue status <job_id>` shows `failed`, a exit code -9, and a note `killed by memory watchdog at N GiB available`. `journalctl --user -u cxv-queue` has the line `watchdog: MemAvailable ... below floor ...`.
5. Check Ollama: stopped before the job; restarted after only if `cx-voice:uat` exists.
6. Check no stray processes: `pgrep -af "time.sleep(300)"` returns nothing.
7. Restore `CXV_MEM_FLOOR_GB=18` and `systemctl --user restart cxv-queue`.
8. Optional KillMode check: submit a sleeper, then `systemctl --user restart cxv-queue`; the sleeper must be gone afterwards.

Recovery if the floor was left too high: jobs will be killed immediately; restore the value and restart the service.

### Drill results (GB10, 2026-12-08)

Run with `cxv queue worker --once` and `CXV_MEM_FLOOR_GB` set only in the worker's environment
(the repo `.env` was not changed). Ollama was stopped; the opd image was `sha256:421a66f2eb36`.

| Drill | Floor | Result |
|---|---|---|
| Native sleeper, floor above MemAvailable | 116 GiB (111 available) | killed in 0.6 s, exit -9, note `killed by memory watchdog at 110.97 GiB available` |
| Container sleeper (`--image opd`), same floor | 116 GiB | killed in 0.3 s, exit -9; no labelled container left |
| Real allocation in a container: 1 GiB every 0.2 s | 70 GiB (110 available) | killed at 41 GiB allocated, 69.83 GiB available; MemAvailable never went below 70.1 (0.5 s samples) and started recovering within 0.5 s, back to 110 GiB in about 7 s; no container or process left |

The host stayed responsive throughout. Repeat the drill after any change to `ops/watchdog.py`,
`ops/queue.py` or `ops/launcher.py`.

# Runbook: one-GPU queue and memory watchdog (task 0.5, FR-O1, FR-O2, NFR-4)

Jobs run one at a time. Before each job the worker stops Ollama; after it, Ollama is restarted only if `cx-voice:uat` exists in `ollama list`. The watchdog polls `MemAvailable` and kills the job's process group (SIGTERM, then SIGKILL after 10 s) when it drops below `CXV_MEM_FLOOR_GB` (default 18).

The watchdog fails closed: if `/proc/meminfo` is unreadable for `CXV_WATCHDOG_MAX_READ_FAILURES` polls in a row (default 5, about 2.5 s), it kills the job and records `watchdog blind: meminfo unreadable`.

If Ollama cannot be stopped, the job is not started: status `failed`, exit code 3, note `refused: ...`.

## Install (on the GB10, needs sudo; the script never runs sudo)

Secrets and settings live in the gitignored `.env` at the repo root (copy `.env.example`, `chmod 600`). There is no /opt deployment: the unit runs from the repo checkout.

```bash
uv sync                                   # creates .venv with the cxv entry point
deploy/systemd/install.sh                 # optional args: [REPO_PATH] [USER]
```

`install.sh` renders `deploy/systemd/cxv-queue.service` (substituting `@REPO@`, default the checkout path, and `@USER@`, default the current user) to a fresh `mktemp` file (or the optional third argument, an output path), prints it, then prints the `sudo` commands. Review and run them yourself. They copy the unit, install the Ollama `KillMode=mixed` drop-in, reload systemd, restart Ollama and enable the queue. Afterwards `systemctl show ollama cxv-queue -p KillMode` must print `KillMode=mixed` twice.

The queue state lives in `~/.cache/cx-voice` (override with `CXV_CACHE_DIR`; `~` is expanded by the code), so no root-owned paths are needed. The only privilege the worker user needs is to run `systemctl stop/start ollama`; `deploy/host-setup.sh` (step f) installs the polkit rule for `ollama.service`, so run it once per host instead of adding a sudoers entry. `install.sh` only installs the queue unit.

## Submit and inspect a job

```bash
uv run cxv queue submit -- python -m some.module --arg 1   # prints the job id
uv run cxv queue list
uv run cxv queue status <job_id>
uv run cxv queue cancel <job_id>     # queued: cancelled; running: SIGTERM to its group
tail -f ~/.cache/cx-voice/queue/jobs/<job_id>/output.log
```

Always put `--` before the command. Without a systemd worker, run `uv run cxv queue worker --once` to drain the queue in the foreground. A second worker exits with code 3 (lock held). `--once` exits 3 if a job was refused because Ollama could not be stopped. On start the worker marks any job left `running` by a dead worker as `failed` ("worker died"). SIGTERM/SIGINT to the worker stops the current job (SIGTERM, then SIGKILL after the grace period), restores Ollama per the usual rule and exits.

Inside a GPU job, call `cx_voice.ops.watchdog.cap_gpu_memory()` once at start. It sets `torch.cuda.set_per_process_memory_fraction` from `CXV_GPU_MEM_FRACTION` (default 0.85).

## OOM-watchdog drill (run only with the user's approval)

Goal: show the watchdog kills a job before free memory reaches the floor, and the GB10 stays responsive. Do not run while anyone depends on Ollama; the drill stops it.

1. Record state: `free -g`, `systemctl is-active ollama cxv-queue`.
2. Lower the floor so a harmless job trips it: set `CXV_MEM_FLOOR_GB` to a value just above the current MemAvailable (for example `free -g` available + 5) in the repo `.env`, then `sudo systemctl restart cxv-queue`. This avoids allocating real memory.
3. Submit a sleeper: `uv run cxv queue submit -- python -c "import time; time.sleep(300)"`.
4. Expected within about a second of start: the job is killed. `uv run cxv queue status <job_id>` shows `failed`, a negative-signal exit code (-15 or -9), and a note `killed by memory watchdog at N GiB available`. `journalctl -u cxv-queue` has the line `watchdog: MemAvailable ... below floor ...`.
5. Check Ollama: stopped before the job; restarted after only if `cx-voice:uat` exists.
6. Check no stray processes: `pgrep -af "time.sleep(300)"` returns nothing.
7. Restore `CXV_MEM_FLOOR_GB=18` and `sudo systemctl restart cxv-queue`.
8. Optional KillMode check: submit a sleeper, then `sudo systemctl restart cxv-queue`; the sleeper must be gone afterwards.

Recovery if the floor was left too high: jobs will be killed immediately; restore the value and restart the service.

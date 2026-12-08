# Runbook: one-GPU queue and memory watchdog (task 0.5, FR-O1, FR-O2, NFR-4)

Jobs run one at a time. Before each job the worker stops Ollama; after it, Ollama is restarted only if `cx-voice:uat` exists in `ollama list`. The watchdog polls `MemAvailable` and kills the job's process group (SIGTERM, then SIGKILL after 10 s) when it drops below `CXV_MEM_FLOOR_GB` (default 18).

If Ollama cannot be stopped, the job is not started: status `failed`, exit code 3, note `refused: ...`.

## Install (on the GB10, needs sudo; not done by the repo)

```bash
sudo install -d /etc/cx-voice /opt/cx-voice /var/cache/cx-voice
sudo cp .env /etc/cx-voice/.env          # CXV_MEM_FLOOR_GB, CXV_CACHE_DIR, tokens; chmod 600
sudo cp deploy/systemd/cxv-queue.service /etc/systemd/system/
sudo install -d /etc/systemd/system/ollama.service.d
sudo cp deploy/systemd/ollama.service.d/override.conf /etc/systemd/system/ollama.service.d/
sudo systemctl daemon-reload
sudo systemctl restart ollama            # picks up KillMode=mixed
sudo systemctl enable --now cxv-queue
systemctl show ollama -p KillMode        # expect KillMode=mixed
```

The unit assumes the repo is deployed at `/opt/cx-voice` with a `.venv`; adjust `WorkingDirectory` and `ExecStart` if not. The worker needs rights to run `systemctl stop/start ollama` (run it as root, or add a polkit/sudoers rule).

## Submit and inspect a job

```bash
uv run cxv queue submit -- python -m some.module --arg 1   # prints the job id
uv run cxv queue list
uv run cxv queue status <job_id>
uv run cxv queue cancel <job_id>     # queued: cancelled; running: SIGTERM to its group
tail -f /var/cache/cx-voice/queue/jobs/<job_id>/output.log
```

Always put `--` before the command. Without a systemd worker, run `uv run cxv queue worker --once` to drain the queue in the foreground. A second worker exits with code 3 (lock held).

Inside a GPU job, call `cx_voice.ops.watchdog.cap_gpu_memory()` once at start. It sets `torch.cuda.set_per_process_memory_fraction` from `CXV_GPU_MEM_FRACTION` (default 0.85).

## OOM-watchdog drill (run only with the user's approval)

Goal: show the watchdog kills a job before free memory reaches the floor, and the GB10 stays responsive. Do not run while anyone depends on Ollama; the drill stops it.

1. Record state: `free -g`, `systemctl is-active ollama cxv-queue`.
2. Lower the floor so a harmless job trips it: set `CXV_MEM_FLOOR_GB` to a value just above the current MemAvailable (for example `free -g` available + 5) in `/etc/cx-voice/.env`, then `sudo systemctl restart cxv-queue`. This avoids allocating real memory.
3. Submit a sleeper: `uv run cxv queue submit -- python -c "import time; time.sleep(300)"`.
4. Expected within about a second of start: the job is killed. `uv run cxv queue status <job_id>` shows `failed`, a negative-signal exit code (-15 or -9), and a note `killed by memory watchdog at N GiB available`. `journalctl -u cxv-queue` has the line `watchdog: MemAvailable ... below floor ...`.
5. Check Ollama: stopped before the job; restarted after only if `cx-voice:uat` exists.
6. Check no stray processes: `pgrep -af "time.sleep(300)"` returns nothing.
7. Restore `CXV_MEM_FLOOR_GB=18` and `sudo systemctl restart cxv-queue`.
8. Optional KillMode check: submit a sleeper, then `sudo systemctl restart cxv-queue`; the sleeper must be gone afterwards.

Recovery if the floor was left too high: jobs will be killed immediately; restore the value and restart the service.

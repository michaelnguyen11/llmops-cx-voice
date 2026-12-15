"""Host-memory preflight for host-heavy commands (task R.11, FR-O1).

Memory is unified on the GB10: a host-side command is a tenant of the same pool as the GPU job
the queue is running, and the watchdog kills that job when MemAvailable falls below
``CXV_MEM_FLOOR_GB``. A command that would push the box under the floor must not start while a
queue job is RUNNING. With no job running there is nothing to protect: the numbers are logged only.

The running job is found by reading ``<root>/queue/jobs/*/job.json`` directly: no queue lock is
taken and nothing is created, so the worker is never blocked. A RUNNING record whose pid is dead
(a crashed worker) is ignored. Everything outside the host (psutil, clock, queue) is injectable.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psutil

from cx_voice.common.env import Settings
from cx_voice.ops.queue import RUNNING, Job

# Budgets: host memory a command adds on top of what is in use when it starts (GiB).
# data build: measured 2026-12-15, retrieve + format stages added 13-15 GiB transiently next to a
# 2-epoch SFT job (host plateau 62-75 of 121.6 GiB) and pushed MemAvailable to 36.8 GiB.
BUDGET_DATA_BUILD_GB = 16.0
# eval select: the infer jobs go through the queue; the host part is L1 checks, the pairwise judge
# (claude CLI calls) and MLflow logging over ~600 items: estimated, not measured.
BUDGET_EVAL_SELECT_GB = 3.0
# drift score: reads the eval set and the reply JSONLs and runs a bootstrap: estimated.
BUDGET_DRIFT_SCORE_GB = 3.0
# There is no probe score step on the host (``eval/probe.py`` only selects probe rows).

GIB = 1024**3


class HostMemRefused(RuntimeError):
    """The command would take the box below the memory floor while a queue job runs."""


def available_gb() -> float:
    return float(psutil.virtual_memory().available) / GIB


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def running_job(root: Path, alive: Callable[[int], bool] = _pid_alive) -> Job | None:
    """The RUNNING queue job under ``root`` (``CXV_CACHE_DIR``), read-only; ``None`` if none.

    Unreadable job files are skipped. A job without a recorded pid is trusted (it is just starting).
    """
    jobs_dir = root / "queue" / "jobs"
    try:
        paths = sorted(jobs_dir.glob("*/job.json"))
    except OSError:
        return None
    for path in reversed(paths):
        try:
            job = Job.from_json(path.read_text())
        except (OSError, ValueError, TypeError):
            continue
        if job.status == RUNNING and (job.pid is None or alive(job.pid)):
            return job
    return None


@dataclass(frozen=True)
class PreflightResult:
    available_gb: float
    running_job_id: str | None
    forced: bool = False


def _refusal(name: str, job_id: str, avail: float, budget: float, floor: float) -> str:
    return (
        f"{name}: refused, queue job {job_id} is running and {avail:.1f} GiB available minus a "
        f"{budget:g} GiB budget is below the {floor:g} GiB memory floor (CXV_MEM_FLOOR_GB); "
        "starting it could make the watchdog kill the job. Wait for the job, or pass --force-mem."
    )


def preflight(
    command_name: str,
    budget_gb: float,
    settings: Settings,
    *,
    force: bool,
    queue_root: Path,
    wait_s: float = 0.0,
    log: Callable[[str], None] = lambda _m: None,
    read_available: Callable[[], float] | None = None,
    find_job: Callable[[Path], Job | None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    poll_s: float = 10.0,
) -> PreflightResult:
    """Refuse (``HostMemRefused``) when a queue job runs and available - budget < the floor.

    ``wait_s`` > 0 polls every ``poll_s`` until it fits or the time is up. ``force`` skips the
    refusal and says so. With no running job the numbers are only logged.
    """
    floor = settings.cxv_mem_floor_gb
    read = read_available or available_gb  # looked up now: tests patch the module
    find = find_job or running_job
    deadline = clock() + wait_s
    while True:
        avail = read()
        job = find(queue_root)
        tag = f"{command_name}: {avail:.1f} GiB available, budget {budget_gb:g}, floor {floor:g}"
        if job is None:
            log(f"{tag}; no queue job running")
            return PreflightResult(avail, None)
        if avail - budget_gb >= floor:
            log(f"{tag}; queue job {job.job_id} running, fits")
            return PreflightResult(avail, job.job_id)
        if force:
            log(f"{tag}; queue job {job.job_id} running, below the floor: --force-mem given")
            return PreflightResult(avail, job.job_id, forced=True)
        if clock() >= deadline:
            raise HostMemRefused(_refusal(command_name, job.job_id, avail, budget_gb, floor))
        log(f"{tag}; waiting for queue job {job.job_id}")
        sleep(poll_s)

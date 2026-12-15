"""Host-memory preflight for host-heavy commands (task R.11, FR-O1).

Memory is unified on the GB10: a host-side command is a tenant of the same pool as the GPU job
the queue is running, and the watchdog kills that job when MemAvailable falls below
``CXV_MEM_FLOOR_GB``. A command that would push the box under the floor must not start while a
queue job is RUNNING. With no job running there is nothing to protect: the numbers are logged only.

The running job is found by reading ``<root>/queue/jobs/*/job.json`` directly: no queue lock is
taken and nothing is created, so the worker is never blocked. A RUNNING record whose job process
(``job.pid``, the job's own process, not the worker's) is gone is ignored: with a recorded
``proc_start`` the pid must still have that start time (pid reuse, as ``reconcile`` checks), else
it must merely be alive. A RUNNING record with no pid yet is trusted for ``NO_PID_GRACE_S`` after it
started, then ignored. Everything outside the host (psutil, clock, queue) is injectable.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psutil

from cx_voice.common.env import Settings
from cx_voice.ops.queue import RUNNING, Job, proc_start_ticks

# Budgets: host memory a command adds on top of what is in use when it starts (GiB).
# data build: measured 2026-12-15, retrieve + format stages added 13-15 GiB transiently next to a
# 2-epoch SFT job (host plateau 62-75 of 121.6 GiB) and pushed MemAvailable to 36.8 GiB.
BUDGET_DATA_BUILD_GB = 16.0
# eval select: the infer jobs go through the queue; the host part is L1 checks, the pairwise judge
# (claude CLI calls) and MLflow logging over ~600 items: estimated, not measured.
BUDGET_EVAL_SELECT_GB = 3.0
# drift score: reads the eval set and the reply JSONLs and runs a bootstrap: estimated.
BUDGET_DRIFT_SCORE_GB = 3.0
# brand-swap score: same shape as drift score (JSONL scoring): estimated.
BUDGET_BRAND_SWAP_SCORE_GB = 3.0
# eval grounded: L1 over an eval JSONL plus optional judge calls (claude CLI): same as eval select.
BUDGET_EVAL_GROUNDED_GB = BUDGET_EVAL_SELECT_GB
# There is no probe score step on the host (``eval/probe.py`` only selects probe rows).

GIB = 1024**3
NO_PID_GRACE_S = 120.0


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


def _is_live(job: Job, now: float, start_ticks: Callable[[int], str | None]) -> bool:
    if job.pid is None:  # still starting: trust it only for a short while
        began = job.started_at if job.started_at is not None else job.submitted_at
        return now - began < NO_PID_GRACE_S
    if job.proc_start is not None:
        return start_ticks(job.pid) == job.proc_start
    return _pid_alive(job.pid)


def running_job(
    root: Path,
    start_ticks: Callable[[int], str | None] = proc_start_ticks,
    now: Callable[[], float] = time.time,
) -> Job | None:
    """The live RUNNING queue job under ``root`` (``CXV_CACHE_DIR``), read-only; ``None`` if none.

    Unreadable job files are skipped; stale RUNNING records are ignored (see the module docstring).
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
        if job.status == RUNNING and _is_live(job, now(), start_ticks):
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
    log: Callable[[str], None] = lambda _m: None,
    read_available: Callable[[], float] | None = None,
    find_job: Callable[[Path], Job | None] | None = None,
) -> PreflightResult:
    """Refuse (``HostMemRefused``) when a queue job runs and available - budget < the floor.

    ``force`` skips the refusal and says so. With no running job the numbers are only logged.
    This keeps a host command from pushing a running job toward the watchdog floor; it prevents
    kills, not dips (a command that leaves MemAvailable above the floor is allowed).
    """
    floor = settings.cxv_mem_floor_gb
    avail = (read_available or available_gb)()  # looked up now: tests patch the module
    job = (find_job or running_job)(queue_root)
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
    raise HostMemRefused(_refusal(command_name, job.job_id, avail, budget_gb, floor))


def script_gate(command_name: str, budget_gb: float, *, force: bool, quiet: bool = False) -> None:
    """Preflight for ``python -m`` scripts (no typer): loads settings itself.

    Settings that cannot be loaded skip the check with one stderr line unless ``quiet``
    (these commands must keep working without a ``.env``). ``quiet`` only silences that
    line: the preflight's own lines, ``--force-mem given`` included, always go to stderr.
    Raises ``HostMemRefused``.
    """
    import sys

    from cx_voice.common.env import SettingsError, load_settings

    try:
        settings = load_settings()
    except SettingsError:
        if not quiet:
            print(
                f"{command_name}: memory preflight skipped (settings not loadable)", file=sys.stderr
            )
        return
    preflight(
        command_name, budget_gb, settings, force=force, queue_root=settings.cxv_cache_dir,
        log=lambda m: print(m, file=sys.stderr),
    )  # fmt: skip

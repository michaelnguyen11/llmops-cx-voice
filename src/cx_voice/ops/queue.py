"""One-GPU FIFO job queue with a file spool (FR-O1, ADR-011).

Layout under ``CXV_CACHE_DIR/queue``: ``queue.lock`` (short flock around state changes),
``worker.lock`` (one worker at a time) and ``jobs/<job_id>/{job.json,output.log,cancel}``.
``job.json`` is written atomically. Job ids start with a zero-padded nanosecond timestamp, so
sorting ids gives FIFO order. A running job is cancelled with the ``cancel`` marker; only the
worker that owns the process sends signals.

Around every job the worker stops the ``cx-voice-serve`` project, checks that its port is free
(else the job is refused, exit 3), runs the job under the memory watchdog, and starts serve again
only if the MLflow alias ``uat`` exists. If MLflow cannot be asked, serve stays stopped and the
job note says so.
"""

from __future__ import annotations

import builtins
import fcntl
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from cx_voice.common.env import Settings, context_tags, get_env_value
from cx_voice.ops.jobtrack import (
    SAMPLE_INTERVAL_S,
    TRACK_DEADLINE_S,
    ContainerMemProbe,
    GpuPoller,
    GpuProbe,
    JobSampler,
    JobTracker,
    SeriesPoint,
    TrackingBusy,
    cmd_kind,
    run_bounded,
)
from cx_voice.ops.launcher import (
    IMAGES,
    JOB_LABEL,
    WORKER_SHA_ENV,
    LaunchError,
    Runner,
    check_image_command,
    clean_env,
    docker_argv,
    docker_prefix,
    launch_spec,
    worker_git_state,
)
from cx_voice.ops.serve import COMPOSE_PROJECT, ServeControl
from cx_voice.ops.watchdog import MEMINFO, MemoryWatchdog

log = logging.getLogger("cx_voice.ops.queue")

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
EXIT_REFUSED = 3
REFUSED_PREFIX = "refused:"
POLL_S = 0.2
GRACE_S = 10.0
TRAIN_PARENT_ENV = "CXV_TRAIN_PARENT_RUN_ID"
"""Job env key (not in the launcher's passthrough, so it never reaches the container): the train
parent run that ``cxv train run`` leaves open for ``cxv train finish``. The queue ends it only when
the job FAILED or was CANCELLED. ``CXV_PARENT_RUN_ID`` alone (generate, drift) is never closed."""
CLOSED, CLOSE_FAILED, MLFLOW_DOWN = "closed", "failed", "down"  # outcome of closing runs
NOT_CLOSED = re.compile(r"(?:; )?mlflow run \S+ not closed \(\w+\)")
CLOSE_RETRY_S = 60.0  # after a failed close, wait this long before the worker loop tries again


class QueueLockTimeout(RuntimeError):
    """The queue lock stayed busy for ``CXV_QUEUE_LOCK_TIMEOUT_S`` (a serve stage change)."""


LOCK_TIMEOUT_ENV = "CXV_QUEUE_LOCK_TIMEOUT_S"
LOCK_TIMEOUT_S = 900.0
LOCK_POLL_S = 0.2
HOLDER_FILE = "claims.holder"


def lock_timeout_s() -> float:
    """``CXV_QUEUE_LOCK_TIMEOUT_S`` (process env over ``.env``); default 900 s."""
    raw = get_env_value(LOCK_TIMEOUT_ENV)
    if raw is None:
        return LOCK_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not value > 0:
        raise ValueError(f"{LOCK_TIMEOUT_ENV} must be a positive number of seconds, got {raw!r}")
    return value


class WorkerBusy(RuntimeError):
    """Another queue worker holds the lock."""


def proc_start_ticks(pid: int) -> str | None:
    """Start time of ``pid`` from /proc/<pid>/stat (field 22); detects pid reuse."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


@dataclass
class Job:
    job_id: str
    command: list[str]
    image: str | None = None  # "swift": the launcher builds the docker run
    env: dict[str, str] = field(default_factory=dict)  # non-secret per-job vars (run ids)
    status: str = QUEUED
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    image_id: str | None = None  # image id resolved at launch
    note: str = ""
    peak_used_gb: float | None = None  # MemTotal minus the lowest MemAvailable seen
    min_available_gb: float | None = None
    killed_by_watchdog: bool = False
    peak_container_cpu_gb: float | None = None  # container cgroup peak; excludes GPU allocations
    peak_gpu_gb: float | None = None  # peak GPU memory of compute processes (nvidia-smi)
    start_used_gb: float | None = None  # host memory in use when the watchdog first read it
    track_run_id: str | None = None  # the lightweight ``queue-<job_id>`` MLflow run, if we made it
    run_closed: bool = False  # its MLflow run was ended; reconcile retries when False
    pid: int | None = None
    proc_start: str | None = None
    max_seconds: float | None = None  # run-time limit; the worker stops the job when it is reached
    timed_out: bool = False
    # Code lineage of the worker checkout the container mounts, stamped when the worker claims the
    # job. "" = never stamped (old record); "unknown" = git failed; None flags = not known.
    worker_git_sha: str = ""
    worker_git_dirty: bool | None = None  # tracked files modified (untracked files ignored)
    worker_git_untracked_code: bool | None = None  # untracked code (plugins, configs, scripts, src)

    @classmethod
    def from_json(cls, raw: str) -> Job:
        data = json.loads(raw)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


END_STATUS = {DONE: "FINISHED", CANCELLED: "KILLED"}


def fmt_seconds(value: float) -> str:
    """``9000`` for whole seconds, else the plain decimal (never exponent notation)."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def job_params(job: Job) -> dict[str, str]:
    """Queue params of a job's run; ``cxv.git_sha`` / ``cxv.git_dirty`` from the job env
    (``CXV_GIT_COMMIT`` / ``CXV_GIT_DIRTY``, set by the launcher) when it carries them."""
    params = {
        "queue.submitted_at": datetime.fromtimestamp(job.submitted_at, UTC).isoformat(),
        "queue.image_digest": job.image_id or "",
        "queue.cmd_kind": cmd_kind(job.command),
    }
    if job.max_seconds is not None:
        params["queue.max_seconds"] = fmt_seconds(job.max_seconds)
    if job.env.get("CXV_GIT_COMMIT"):
        params["cxv.git_sha"] = job.env["CXV_GIT_COMMIT"]
    if job.env.get("CXV_GIT_DIRTY") in ("0", "1"):
        params["cxv.git_dirty"] = "true" if job.env["CXV_GIT_DIRTY"] == "1" else "false"
    return params


def job_metrics(job: Job) -> dict[str, float]:
    """Queue timing and HOST-wide memory (unified memory: other work on the machine counts)."""
    out: dict[str, float] = {}
    if job.started_at is not None:
        out["queue.wait_s"] = round(job.started_at - job.submitted_at, 3)
        if job.finished_at is not None:
            out["queue.run_s"] = round(job.finished_at - job.started_at, 3)
    if job.exit_code is not None:
        out["queue.exit_code"] = float(job.exit_code)
    if job.peak_used_gb is not None:
        out["host.mem_peak_used_gb"] = job.peak_used_gb
    if job.min_available_gb is not None:
        out["host.mem_min_available_gb"] = round(job.min_available_gb, 2)
    if job.peak_container_cpu_gb is not None:
        out["job.container_cpu_mem_peak_gb"] = round(job.peak_container_cpu_gb, 3)
    if job.peak_gpu_gb is not None:
        out["job.gpu_mem_peak_gb"] = round(job.peak_gpu_gb, 3)
    if job.start_used_gb is not None:
        out["host.mem_used_gb_at_start"] = job.start_used_gb
        if job.peak_used_gb is not None:
            out["host.mem_peak_delta_gb"] = round(job.peak_used_gb - job.start_used_gb, 2)
    return out


def job_tags(job: Job) -> dict[str, str]:
    """Queue tags, plus ``cxv.session`` / ``cxv.task`` / ``cxv.pr`` of the submitting command."""
    tags = {**context_tags(job.env), "cxv.queue.job_id": job.job_id, "cxv.queue.status": job.status}
    if job.killed_by_watchdog:
        tags["cxv.watchdog"] = "killed"
    if job.timed_out:
        tags["cxv.queue.timed_out"] = "true"
    return {**tags, **worker_git_tags(job)}


def worker_git_tags(job: Job) -> dict[str, str]:
    """``cxv.worker_git_sha`` / ``_dirty`` / ``_untracked_code`` (omitted for an unstamped job;
    a flag git could not answer is omitted)."""
    if not job.worker_git_sha:
        return {}
    tags = {"cxv.worker_git_sha": job.worker_git_sha}
    if job.worker_git_dirty is not None:
        tags["cxv.worker_git_dirty"] = str(job.worker_git_dirty).lower()
    if job.worker_git_untracked_code is not None:
        tags["cxv.worker_git_untracked_code"] = str(job.worker_git_untracked_code).lower()
    return tags


def kill_job_containers(prefix: list[str], job_id: str, run: Runner = subprocess.run) -> list[str]:
    """``docker kill`` every container labelled ``cxv.job=<job_id>``; best effort, never raises.

    Killing the ``docker run`` client does not stop its container.
    """
    flt = f"label={JOB_LABEL}={job_id}"
    ids: list[str] = []
    try:
        listed = run(
            docker_argv(prefix, ["ps", "-aq", "--filter", flt]),
            capture_output=True, text=True, check=True, timeout=30, env=clean_env(),
        ).stdout  # fmt: skip
        ids = str(listed).split()
        if ids:
            run(
                docker_argv(prefix, ["kill", *ids]),
                capture_output=True, text=True, check=False, timeout=30, env=clean_env(),
            )  # fmt: skip
    except Exception:  # noqa: BLE001 - the kill path must never raise
        log.warning("could not list or kill containers of job %s", job_id)
        return []
    return ids


def _signal_group(pgid: int, sig: int) -> None:
    with suppress(ProcessLookupError):
        os.killpg(pgid, sig)


@dataclass
class WorkerDeps:
    """Everything the worker needs from the outside (all fakeable in tests)."""

    settings: Settings
    base_env: Mapping[str, str]
    serve: ServeControl
    uat_exists: Callable[[], bool]
    repo: Path
    runner: Runner = subprocess.run
    meminfo: Path = MEMINFO
    poll_ms: int = 500
    grace_s: float = GRACE_S
    # Tracker.fail_run_if_running: ends the job's MLflow child run when the job did not succeed.
    fail_run: Callable[[str], object] | None = None
    # Logs queue wait, run time, memory timeline and watchdog outcome to the job's MLflow run
    # (or a lightweight ``queue-<job_id>`` run). Best effort: errors are warned, never raised.
    tracker: JobTracker | None = None
    kill_run: Callable[[str], object] | None = None  # Tracker.kill_run_if_running (cancelled)
    finish_run: Callable[[str], object] | None = None  # Tracker.finish_run_if_running (done)
    tag_run: Callable[[str, Mapping[str, str]], object] | None = None  # Tracker.set_tags
    track_deadline_s: float = TRACK_DEADLINE_S  # overall bound of each MLflow step
    gpu_probe: GpuProbe | None = None  # nvidia-smi utilisation; None disables the GPU series
    gpu_mem_probe: GpuProbe | None = None  # nvidia-smi compute-apps memory (GiB); None disables
    sample_interval_s: float = SAMPLE_INTERVAL_S


class JobQueue:
    def __init__(self, root: Path) -> None:
        self.root = root / "queue"
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._shutdown = threading.Event()
        self._restore_pending: Job | None = None  # a serve restore skipped on a busy lock
        self._term_sent = False  # we SIGTERMed the job for cancel or shutdown
        self._timed_out = False  # we SIGTERMed the job because it reached max_seconds
        self.unreadable: builtins.list[str] = []
        self._sampler: JobSampler | None = None
        self._clock: Callable[[], float] = time.monotonic  # injectable for tests
        self._sleep: Callable[[float], None] = time.sleep  # injectable for tests
        self._scan_after: str | None = None  # job id a stopped close scan resumes after
        self._close_retry_at = 0.0  # monotonic time before which the loop does not retry a close

    # --- spool ---
    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def log_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "output.log"

    def _cancel_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "cancel"

    def _lock_file(self) -> Path:
        return self.root / "queue.lock"

    def _holder_path(self) -> Path:
        return self.root / HOLDER_FILE

    def holder_text(self) -> str:
        """Who holds the claim lock, from the marker ``hold_claims`` writes (no secrets)."""
        try:
            info = json.loads(self._holder_path().read_text(encoding="utf-8"))
            started = datetime.fromtimestamp(float(info["started_at"]), UTC)
            when = started.isoformat(timespec="seconds")
            return f"{info['holder']} (pid {info['pid']}, since {when})"
        except (OSError, ValueError, KeyError, TypeError):
            return "unknown holder"

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """The queue lock, waiting at most ``CXV_QUEUE_LOCK_TIMEOUT_S`` (default 900 s) and saying
        once on stderr who holds it. Raises ``QueueLockTimeout``; never waits forever."""
        timeout = lock_timeout_s()
        with self._lock_file().open("w") as fh:
            self._acquire(fh, timeout)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _acquire(self, fh: IO[str], timeout_s: float) -> None:
        if self._flock_nb(fh):
            return
        if self._holder_path().exists():
            why = f"a serve stage change holds the queue lock ({self.holder_text()})"
        else:
            why = "the queue lock is busy"
        sys.stderr.write(f"{why}; waiting up to {timeout_s:g} s\n")
        deadline = self._clock() + timeout_s
        while True:
            self._sleep(LOCK_POLL_S)
            if self._flock_nb(fh):
                return
            if self._clock() >= deadline:
                raise QueueLockTimeout(
                    f"queue lock still held by {self.holder_text()} after {timeout_s:g} s "
                    f"(CXV_QUEUE_LOCK_TIMEOUT_S)"
                )

    @staticmethod
    def _flock_nb(fh: IO[str]) -> bool:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    @contextmanager
    def _try_locked(self) -> Iterator[bool]:
        """The queue lock without waiting; yields False when it is busy (the worker polls again)."""
        with self._lock_file().open("w") as fh:
            if not self._flock_nb(fh):
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    @contextmanager
    def hold_claims(self, holder: str = "serve set-stage") -> Iterator[None]:
        """Hold the claim lock: the worker cannot claim a job (it polls again), and submit/cancel
        wait, bounded by ``CXV_QUEUE_LOCK_TIMEOUT_S``, meanwhile.

        ``cxv serve set-stage uat`` uses it so that serve and a GPU job never overlap (unified
        memory). A marker file ``claims.holder`` (holder, pid, start time) names the holder for
        those who wait; it is removed on exit. ``list()`` and ``status()`` read without the lock.
        """
        with self._locked():
            marker = self._holder_path()
            marker.write_text(
                json.dumps({"holder": holder, "pid": os.getpid(), "started_at": time.time()}),
                encoding="utf-8",
            )
            try:
                yield
            finally:
                with suppress(FileNotFoundError):
                    marker.unlink()

    def _save(self, job: Job) -> None:
        path = self._job_dir(job.job_id) / "job.json"
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as fh:
            fh.write(json.dumps(asdict(job), indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def status(self, job_id: str) -> Job:
        path = self._job_dir(job_id) / "job.json"
        if not path.is_file():
            raise KeyError(f"unknown job {job_id}")
        return Job.from_json(path.read_text())

    def list(self) -> builtins.list[Job]:
        """Jobs oldest first. Unreadable job files are skipped and named in ``unreadable``."""
        ids = sorted(p.name for p in self.jobs_dir.iterdir() if (p / "job.json").is_file())
        jobs: builtins.list[Job] = []
        self.unreadable = []
        for job_id in ids:
            try:
                jobs.append(self.status(job_id))
            except (OSError, ValueError, TypeError, KeyError):
                log.error("unreadable job file for %s; skipped", job_id)
                self.unreadable.append(job_id)
        return jobs

    def submit(
        self,
        command: builtins.list[str],
        image: str | None = None,
        env: Mapping[str, str] | None = None,
        max_seconds: float | None = None,
    ) -> Job:
        if not command:
            raise ValueError("empty command")
        if max_seconds is not None and not max_seconds > 0:
            raise ValueError(f"max_seconds must be > 0, got {max_seconds}")
        if image is not None and image not in IMAGES:
            raise ValueError(f"unknown image {image!r}; choose one of {', '.join(IMAGES)}")
        try:
            check_image_command(image, list(command))
        except LaunchError as exc:
            raise ValueError(str(exc)) from None
        job = Job(
            job_id=f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}",
            command=list(command),
            image=image,
            env=dict(env or {}),
            max_seconds=max_seconds,
        )
        with self._locked():
            self._job_dir(job.job_id).mkdir()
            self._save(job)
        return job

    def cancel(self, job_id: str) -> Job:
        """Queued: mark cancelled. Running: leave the marker; the worker stops the process."""
        with self._locked():
            job = self.status(job_id)
            if job.status == QUEUED:
                job.status, job.finished_at = CANCELLED, time.time()
                job.note = "cancelled while queued"
                self._save(job)
            elif job.status == RUNNING:
                self._cancel_path(job_id).touch()
                job.note = job.note or "cancel requested"
            return job

    def _claim_next(self) -> Job | None:
        """Mark the oldest queued job running (under the lock, so cancel cannot race it). A busy
        lock (a serve stage change) returns None: the worker polls again, it never blocks."""
        with self._try_locked() as got:
            if not got:
                return None
            for job in self.list():
                if job.status == QUEUED:
                    job.status, job.started_at = RUNNING, time.time()
                    self._save(job)
                    return job
        return None

    def _finish(self, job: Job, status: str, note: str = "") -> None:
        job.status, job.finished_at = status, time.time()
        if note:  # keep earlier notes (e.g. the worker git lineage ones); no repeated parts
            parts = [*job.note.split("; "), note]
            job.note = "; ".join(dict.fromkeys(p for p in parts if p))
        job.pid = job.proc_start = None
        self._save(job)

    def _add_note(self, job: Job, note: str) -> None:
        job = self.status(job.job_id)
        if note in job.note:
            return  # a retried close must not grow the note every attempt
        job.note = "; ".join(p for p in (job.note, note) if p)
        self._save(job)

    # --- worker ---
    @contextmanager
    def worker_lock(self) -> Iterator[None]:
        with (self.root / "worker.lock").open("w") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise WorkerBusy("another queue worker holds the lock") from exc
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def reconcile(self, deps: WorkerDeps) -> None:
        """Holding the worker lock: no job can really be running; fail leftovers, then close the
        MLflow runs of finished jobs that were not closed (crash, cancel while queued)."""
        for job in self.list():
            if job.status != RUNNING:
                continue
            if job.pid is not None and proc_start_ticks(job.pid) == job.proc_start:
                _signal_group(job.pid, signal.SIGKILL)
            kill_job_containers(docker_prefix(deps.base_env), job.job_id, deps.runner)
            self._finish(job, FAILED, "worker died")
        self._close_pending(deps)

    def _close_pending(self, deps: WorkerDeps) -> None:
        """Close the runs of every finished job not yet closed. A failure starts the retry
        window. The scan stops on a timeout or a busy tracking call (MLflow hangs: do not pay
        the deadline once per job) and once it has used ``track_deadline_s`` in total; any other
        error, a tracking error included, is noted on its job and the scan goes on, so one job
        MLflow refuses never blocks the others. A stopped scan is resumed after the job it
        stopped at (round-robin), so a call that hangs for one job cannot starve the newer."""
        started = self._clock()
        pending = [
            j for j in self.list() if j.status in (DONE, FAILED, CANCELLED) and not j.run_closed
        ]
        after = self._scan_after
        pending = [j for j in pending if after and j.job_id > after] + [
            j for j in pending if not (after and j.job_id > after)
        ]
        self._scan_after = None
        for job in pending:
            outcome = self._close_runs(job, deps)
            over = self._clock() - started >= deps.track_deadline_s
            if outcome == MLFLOW_DOWN or over:
                self._scan_after = job.job_id
                break

    def _close_runs(self, job: Job, deps: WorkerDeps) -> str:
        """End every MLflow run of ``job`` by its final status. ``CLOSED``, ``MLFLOW_DOWN``
        (timeout or busy: stop trying others) or ``CLOSE_FAILED``. Any failure starts the
        ``CLOSE_RETRY_S`` window of the worker loop."""
        ids = {job.env.get("MLFLOW_RUN_ID"), job.track_run_id} - {None, ""}
        parent = job.env.get(TRAIN_PARENT_ENV)
        if parent and self.status(job.job_id).status in (FAILED, CANCELLED):
            ids.add(parent)  # a successful train parent stays open for `cxv train finish`
        if not ids:
            return CLOSED
        outcomes = []
        for rid in sorted(ids, key=str):
            outcome = self._end_run(job, str(rid), deps)
            outcomes.append(outcome)
            if outcome == MLFLOW_DOWN:
                break
        if all(o == CLOSED for o in outcomes):
            fresh = self.status(job.job_id)
            fresh.run_closed = True
            fresh.note = NOT_CLOSED.sub("", fresh.note).strip("; ")  # a retry succeeded
            self._save(fresh)
            return CLOSED
        self._close_retry_at = self._clock() + CLOSE_RETRY_S
        return MLFLOW_DOWN if MLFLOW_DOWN in outcomes else CLOSE_FAILED

    def run_next(self, deps: WorkerDeps) -> Job | None:
        """Run the oldest queued job. The caller holds the worker lock."""
        claimed = self._claim_next()
        if claimed is None:
            return None
        self._sampler = None
        claimed = self._stamp_worker_git(claimed, deps)
        try:
            deps.serve.stop()
        except Exception as exc:  # noqa: BLE001 - refuse rather than overlap with serve
            return self._refuse(claimed, f"cannot stop {COMPOSE_PROJECT}: {exc}", deps)
        if deps.serve.port_busy():
            return self._refuse(
                claimed, f"serve port still answers after stopping {COMPOSE_PROJECT}", deps
            )
        try:
            self._open_run(claimed, deps)
            self._execute(claimed, deps)
            self._record(claimed, deps)
            self._fail_run(claimed, deps)
        finally:
            self._restore_serve(claimed, deps)
        return self.status(claimed.job_id)

    def _stamp_worker_git(self, job: Job, deps: WorkerDeps) -> Job:
        """Record the worker repo's git state in job.json and tag the job's MLflow runs with it.
        Before serve stops and the container starts. Never raises, never blocks the job: a git
        failure records ``unknown`` and a note; MLflow is bounded and best effort. The MLflow
        run of the queue record (``queue-<job_id>``, or ``MLFLOW_RUN_ID``) gets the same tags
        again when the job record is pushed (``job_tags``)."""
        state = worker_git_state(deps.repo, deps.runner)
        job.worker_git_sha = state.sha
        job.worker_git_dirty = state.dirty
        job.worker_git_untracked_code = state.untracked_code
        if state.error:
            why = f"worker git state unknown ({state.error})"
            job.note = "; ".join(p for p in (job.note, why) if p)
        self._save(job)
        self._tag_runs(job, deps)
        return job

    def _tag_runs(self, job: Job, deps: WorkerDeps) -> None:
        """Tag the job's own run (``MLFLOW_RUN_ID``: eval, train child) and the train parent."""
        tag = deps.tag_run
        tags = worker_git_tags(job)
        found = {job.env.get("MLFLOW_RUN_ID") or "", job.env.get(TRAIN_PARENT_ENV) or ""}
        ids = sorted(found - {""})
        if tag is None or not ids:
            return

        def tag_all(fn: Callable[[str, Mapping[str, str]], object]) -> None:
            for rid in ids:
                fn(rid, tags)

        try:  # one deadline for both runs: a down MLflow costs one wait
            run_bounded(lambda: tag_all(tag), deps.track_deadline_s)
        except Exception as exc:  # noqa: BLE001 - tracking must not touch the job
            log.warning("worker git tags for %s skipped (%s)", job.job_id, type(exc).__name__)
            why = f"worker git tags not set ({type(exc).__name__})"
            job.note = "; ".join(p for p in (job.note, why) if p)  # the worker keeps using `job`
            self._save(job)

    def _refuse(self, job: Job, why: str, deps: WorkerDeps | None = None) -> Job:
        job.exit_code = EXIT_REFUSED
        self._finish(job, FAILED, f"{REFUSED_PREFIX} {why}")
        if deps is not None:
            self._record(job, deps)
            self._fail_run(job, deps)
        return job

    def _open_run(self, job: Job, deps: WorkerDeps) -> None:
        """A job without an MLflow run gets ``queue-<job_id>`` before it starts, so a worker crash
        leaves a run that ``reconcile`` can close. Bounded; a failure is noted, never raised."""
        tracker = deps.tracker
        if tracker is None or job.env.get("MLFLOW_RUN_ID"):
            return
        parent = job.env.get("CXV_PARENT_RUN_ID") or None
        try:
            job.track_run_id = run_bounded(
                lambda: tracker.create_gpu_job_run(job.job_id, parent, context_tags(job.env)),
                deps.track_deadline_s,
            )
        except Exception as exc:  # noqa: BLE001 - tracking must not touch the job
            log.warning("mlflow run for %s not created (%s)", job.job_id, type(exc).__name__)
            why = f"mlflow run not created ({type(exc).__name__})"
            job.note = "; ".join(p for p in (job.note, why) if p)
        self._save(job)

    def _record(self, job: Job, deps: WorkerDeps) -> None:
        """Log the job's queue record to MLflow. Never raises, never fails or stalls the job."""
        tracker = deps.tracker
        if tracker is None:
            return
        try:
            final = self.status(job.job_id)
            samples = self._sampler.flat() if self._sampler else []
            run_bounded(lambda: self._push(final, tracker, samples), deps.track_deadline_s)
            if final.track_run_id and not final.env.get("MLFLOW_RUN_ID"):
                final.run_closed = True
                self._save(final)
        except Exception as exc:  # noqa: BLE001 - tracking must not touch the job outcome
            log.warning("mlflow job record for %s skipped (%s)", job.job_id, type(exc).__name__)
            self._add_note(job, f"mlflow job record skipped ({type(exc).__name__})")

    @staticmethod
    def _push(job: Job, tracker: JobTracker, samples: builtins.list[SeriesPoint]) -> None:
        run_id = job.env.get("MLFLOW_RUN_ID")
        own_run = run_id is None
        if run_id is None:
            run_id = job.track_run_id or tracker.create_gpu_job_run(
                job.job_id, job.env.get("CXV_PARENT_RUN_ID") or None, context_tags(job.env)
            )
        try:
            tracker.log_job_record(
                run_id, job_params(job), job_tags(job), job_metrics(job), samples
            )
        finally:
            if own_run:
                tracker.end_run(run_id, END_STATUS.get(job.status, "FAILED"))

    def _end_run(self, job: Job, run_id: str, deps: WorkerDeps) -> str:
        """End ``run_id`` by the job's final status if it is still RUNNING: done FINISHED,
        cancelled KILLED, otherwise FAILED. Bounded; a failure is noted. Returns ``CLOSED``,
        ``MLFLOW_DOWN`` (deadline passed or another call still running) or
        ``CLOSE_FAILED``."""
        status = self.status(job.job_id).status
        fn = {DONE: deps.finish_run, CANCELLED: deps.kill_run}.get(status, deps.fail_run)
        if fn is None:
            return CLOSED
        try:
            run_bounded(lambda: fn(run_id), deps.track_deadline_s)
        except Exception as exc:  # noqa: BLE001 - MLflow may be down; say so in the record
            self._add_note(job, f"mlflow run {run_id} not closed ({type(exc).__name__})")
            return MLFLOW_DOWN if isinstance(exc, TimeoutError | TrackingBusy) else CLOSE_FAILED
        return CLOSED

    def _fail_run(self, job: Job, deps: WorkerDeps) -> None:
        """Close the job's MLflow child run if it is still RUNNING (the HF callback ends it
        FINISHED only on success): done FINISHED, cancelled KILLED, else FAILED. A marked train
        parent is ended too when the job did not succeed (see ``_close_runs``)."""
        if not job.env.get("MLFLOW_RUN_ID"):
            return
        self._close_runs(job, deps)

    def _close_finished(self, deps: WorkerDeps) -> None:
        """Worker loop: close the runs of finished jobs not yet closed (a queued job cancelled
        while the worker runs). After a failed close, wait ``CLOSE_RETRY_S`` so a down MLflow
        costs one deadline per minute, not one per poll."""
        if self._clock() < self._close_retry_at:
            return
        self._close_pending(deps)

    def _restore_serve(self, job: Job, deps: WorkerDeps) -> None:
        """Start serve again after a job, under the claim lock without waiting: when a serve stage
        change holds it, ``cxv serve set-stage`` owns serve and this restore is skipped."""
        if self._shutdown.is_set():
            return  # worker is stopping: do not start a model on the way out
        with self._try_locked() as got:
            if not got:
                self._restore_pending = job
                self._add_note(job, "serve restart deferred: the queue lock is busy; retried")
                return
            self._restore_pending = None
            self._restart_serve(job, deps)

    def _retry_restore(self, deps: WorkerDeps) -> None:
        """Worker loop: retry a deferred serve restore until it gets the lock. Safe to repeat:
        ``compose up -d`` leaves a running serve alone and the ``uat`` check still decides."""
        if self._restore_pending is not None:
            self._restore_serve(self._restore_pending, deps)

    def _restart_serve(self, job: Job, deps: WorkerDeps) -> None:
        try:
            wanted = run_bounded(deps.uat_exists, deps.track_deadline_s)
        except Exception as exc:  # noqa: BLE001 - MLflow down: stay stopped, say why
            self._add_note(
                job, f"serve left stopped: cannot check alias uat ({type(exc).__name__})"
            )
            return
        if not wanted:
            return
        try:
            deps.serve.start()
        except Exception as exc:  # noqa: BLE001
            log.exception("could not restart %s", COMPOSE_PROJECT)
            self._add_note(job, f"serve restart failed: {exc}")

    def _execute(self, job: Job, deps: WorkerDeps) -> None:
        if self._cancel_path(job.job_id).exists() or self._shutdown.is_set():
            self._finish(job, CANCELLED, "cancelled before start")
            return
        try:
            spec = launch_spec(
                settings=deps.settings, base=deps.base_env, image=job.image,
                command=job.command, job_id=job.job_id, repo=deps.repo,
                extra={**job.env, WORKER_SHA_ENV: job.worker_git_sha or "unknown"},
                run=deps.runner,
            )  # fmt: skip
        except LaunchError as exc:
            self._refuse(job, str(exc))
            return
        job.image_id = spec.image_id
        self._save(job)
        with self.log_path(job.job_id).open("wb") as out:
            try:
                proc = subprocess.Popen(
                    spec.argv, stdout=out, stderr=subprocess.STDOUT,
                    start_new_session=True, env=spec.env,
                )  # fmt: skip
            except OSError as exc:
                job.exit_code = 127
                self._finish(job, FAILED, f"cannot start: {exc}")
                return
            self._supervise(job, proc, deps)

    def _supervise(self, job: Job, proc: subprocess.Popen[bytes], deps: WorkerDeps) -> None:
        job.pid, job.proc_start = proc.pid, proc_start_ticks(proc.pid)
        self._save(job)
        prefix = docker_prefix(deps.base_env)
        gpu = GpuPoller(deps.gpu_probe, deps.sample_interval_s) if deps.gpu_probe else None
        gmem = (
            GpuPoller(deps.gpu_mem_probe, deps.sample_interval_s, name="cxv-gpumem-poll")
            if deps.gpu_mem_probe
            else None
        )
        ctr = None
        if job.image is not None:  # only image jobs run in a container
            ctr = GpuPoller(
                ContainerMemProbe(prefix, job.job_id, deps.runner),
                deps.sample_interval_s, name="cxv-ctr-poll",
            )  # fmt: skip
        sampler = self._sampler = JobSampler(
            interval_s=deps.sample_interval_s, gpu=gpu, container=ctr, gpu_mem=gmem
        )
        dog = MemoryWatchdog(
            proc.pid,
            floor_gb=deps.settings.cxv_mem_floor_gb,
            max_read_failures=deps.settings.cxv_watchdog_max_read_failures,
            poll_ms=deps.poll_ms,
            meminfo=deps.meminfo,
            on_kill=lambda: kill_job_containers(prefix, job.job_id, deps.runner),
            on_sample=sampler,
        )
        if gpu is not None:
            gpu.start()
        if gmem is not None:
            gmem.start()
        if ctr is not None:
            ctr.start()
        dog.start()
        try:
            job.exit_code = self._wait(proc, job.job_id, deps.grace_s, job.max_seconds)
        finally:
            dog.stop()
            if gpu is not None:
                gpu.stop()
            if ctr is not None:
                ctr.stop()
            if gmem is not None:
                gmem.stop()
            _signal_group(proc.pid, signal.SIGKILL)  # nothing may outlive its job
            # A docker client that exits (any reason) does not prove its container is gone.
            stopped = self._stopped(job.job_id) or self._timed_out
            if job.image is not None or dog.triggered or dog.error or stopped:
                kill_job_containers(prefix, job.job_id, deps.runner)
        job.killed_by_watchdog = dog.triggered
        job.peak_container_cpu_gb = ctr.peak if ctr is not None else None
        job.peak_gpu_gb = gmem.peak if gmem is not None else None
        job.peak_used_gb, job.min_available_gb = dog.peak_used_gb, dog.min_available_gb
        if dog.total_gb is not None and dog.first_available_gb is not None:
            job.start_used_gb = round(dog.total_gb - dog.first_available_gb, 2)
        self._finalize(job, dog)

    def _stopped(self, job_id: str) -> bool:
        return self._shutdown.is_set() or self._cancel_path(job_id).exists()

    def _wait(
        self,
        proc: subprocess.Popen[bytes],
        job_id: str,
        grace_s: float,
        max_seconds: float | None = None,
    ) -> int:
        """Wait; on cancel, shutdown or ``max_seconds`` of run time SIGTERM the group, SIGKILL
        after the grace period. The limit is measured in this process (monotonic) from the start
        of the job's process, so stopping serve and resolving the image do not count (they do
        count in ``queue.run_s``); nothing outside the worker has to stay alive to enforce it."""
        term_at: float | None = None
        started = time.monotonic()
        self._term_sent = self._timed_out = False
        while True:
            try:
                return proc.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                pass
            if term_at is None:
                over = max_seconds is not None and time.monotonic() - started >= max_seconds
                if self._stopped(job_id) or over:
                    term_at = time.monotonic()
                    self._term_sent = True
                    self._timed_out = over and not self._stopped(job_id)
                    _signal_group(proc.pid, signal.SIGTERM)
            elif time.monotonic() - term_at > grace_s:
                _signal_group(proc.pid, signal.SIGKILL)

    def _finalize(self, job: Job, dog: MemoryWatchdog) -> None:
        # Recorded whatever ends the job: a watchdog kill in the grace period keeps its status
        # and note, but the record still shows the limit had been reached first.
        job.timed_out = self._timed_out
        if dog.triggered:
            at = f" at {dog.reading_gb:.2f} GiB available" if dog.reading_gb is not None else ""
            self._finish(job, FAILED, "killed by memory watchdog" + at)
        elif dog.error:
            blind = "watchdog blind: meminfo unreadable"
            self._finish(job, FAILED, blind if dog.blind else "watchdog error")
        elif self._timed_out:  # before cancel: a cancel in the grace period does not hide it
            limit = fmt_seconds(job.max_seconds or 0)
            self._finish(job, FAILED, f"time limit reached: stopped after {limit} s")
        elif self._term_sent and self._cancel_path(job.job_id).exists():
            self._finish(job, CANCELLED, "cancelled while running")
        elif self._term_sent and self._shutdown.is_set():
            self._finish(job, FAILED, "interrupted by worker shutdown")
        else:
            self._finish(job, DONE if job.exit_code == 0 else FAILED)

    def request_shutdown(self) -> None:
        self._shutdown.set()

    def worker(self, deps: WorkerDeps, poll_s: float = 2.0, once: bool = False) -> int:
        """Process jobs FIFO. ``once`` drains the queue and returns 3 if a job was refused."""
        self._shutdown.clear()
        previous = {
            sig: signal.signal(sig, lambda *_: self._shutdown.set())
            for sig in (signal.SIGTERM, signal.SIGINT)
        }
        refused = False
        try:
            with self.worker_lock():
                self._close_retry_at = 0.0
                self.reconcile(deps)  # a failed close in it starts the retry window
                while not self._shutdown.is_set():
                    self._close_finished(deps)
                    self._retry_restore(deps)
                    job = self.run_next(deps)
                    if job is None:
                        if once:
                            break
                        self._shutdown.wait(poll_s)
                    elif any(
                        p.startswith(REFUSED_PREFIX) for p in job.note.split("; ")
                    ):  # notes append (_finish)
                        refused = True
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return EXIT_REFUSED if refused and once else 0

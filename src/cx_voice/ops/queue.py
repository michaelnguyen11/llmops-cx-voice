"""Single-host FIFO job queue with a file spool (FR-O1, ADR-006).

Layout under CXV_CACHE_DIR/queue/: worker.lock and jobs/<job_id>/{job.json,output.log}.
Job ids start with a zero-padded nanosecond timestamp, so sorting ids gives FIFO order.
"""

from __future__ import annotations

import builtins
import fcntl
import json
import logging
import os
import signal
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from cx_voice.ops.watchdog import MemoryWatchdog

log = logging.getLogger("cx_voice.ops.queue")

DEFAULT_CACHE_DIR = "/var/cache/cx-voice"
OLLAMA_SERVICE = "ollama"
UAT_MODEL = "cx-voice:uat"

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
EXIT_REFUSED = 3


def cache_dir() -> Path:
    return Path(os.environ.get("CXV_CACHE_DIR", DEFAULT_CACHE_DIR))


class ServiceControl(Protocol):
    def stop(self, name: str) -> None: ...
    def start(self, name: str) -> None: ...


class SystemctlControl:
    """Real service control; raises CalledProcessError on failure."""

    def stop(self, name: str) -> None:
        subprocess.run(["systemctl", "stop", name], check=True)

    def start(self, name: str) -> None:
        subprocess.run(["systemctl", "start", name], check=True)


def ollama_has_uat_model() -> bool:
    """True if `ollama list` shows cx-voice:uat."""
    try:
        out = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    return any(line.split()[:1] == [UAT_MODEL] for line in out.splitlines())


@dataclass
class Job:
    job_id: str
    command: list[str]
    status: str = QUEUED
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    pgid: int | None = None
    killed_by_watchdog: bool = False
    cancel_requested: bool = False
    note: str = ""


class JobQueue:
    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or cache_dir()) / "queue"
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    # --- spool ---
    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def log_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "output.log"

    def _save(self, job: Job) -> None:
        path = self._job_dir(job.job_id) / "job.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(job), indent=2))
        tmp.replace(path)

    def status(self, job_id: str) -> Job:
        path = self._job_dir(job_id) / "job.json"
        if not path.exists():
            raise KeyError(f"unknown job {job_id}")
        return Job(**json.loads(path.read_text()))

    def list(self) -> builtins.list[Job]:
        ids = sorted(p.name for p in self.jobs_dir.iterdir() if (p / "job.json").exists())
        return [self.status(i) for i in ids]

    def submit(self, cmd: builtins.list[str]) -> str:
        if not cmd:
            raise ValueError("empty command")
        job_id = f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}"
        self._job_dir(job_id).mkdir()
        self._save(Job(job_id=job_id, command=list(cmd)))
        return job_id

    def cancel(self, job_id: str) -> Job:
        """Queued: mark cancelled. Running: SIGTERM its process group. Finished: no-op."""
        job = self.status(job_id)
        if job.status == QUEUED:
            job.status, job.finished_at, job.note = CANCELLED, time.time(), "cancelled while queued"
        elif job.status == RUNNING:
            job.cancel_requested = True
            if job.pgid is not None:
                with suppress(ProcessLookupError):
                    os.killpg(job.pgid, signal.SIGTERM)
        else:
            return job
        self._save(job)
        return job

    def _next_queued(self) -> Job | None:
        for job in self.list():
            if job.status == QUEUED:
                return job
        return None

    # --- worker ---
    @contextmanager
    def worker_lock(self) -> Iterator[None]:
        """Exclusive lock: only one worker (hence one GPU job) at a time."""
        with (self.root / "worker.lock").open("w") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("another queue worker holds the lock") from exc
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def run_next(
        self,
        services: ServiceControl,
        uat_exists: Callable[[], bool] = ollama_has_uat_model,
        watchdog_factory: Callable[[int], MemoryWatchdog] = MemoryWatchdog,
    ) -> Job | None:
        """Run the oldest queued job. Caller must hold the worker lock."""
        job = self._next_queued()
        if job is None:
            return None
        try:
            services.stop(OLLAMA_SERVICE)
        except Exception as exc:  # noqa: BLE001 - refuse rather than risk overlap with Ollama
            job.status, job.exit_code, job.finished_at = FAILED, EXIT_REFUSED, time.time()
            job.note = f"refused: cannot stop {OLLAMA_SERVICE}: {exc}"
            self._save(job)
            return job
        try:
            self._execute(job, watchdog_factory)
        finally:
            self._restore_ollama(services, uat_exists)
        return job

    def _execute(self, job: Job, watchdog_factory: Callable[[int], MemoryWatchdog]) -> None:
        job.status, job.started_at = RUNNING, time.time()
        with self.log_path(job.job_id).open("wb") as out:
            try:
                proc = subprocess.Popen(
                    job.command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
                )
            except OSError as exc:
                job.status, job.exit_code, job.finished_at = FAILED, 127, time.time()
                job.note = f"cannot start: {exc}"
                self._save(job)
                return
            job.pgid = proc.pid  # new session: pgid == pid
            self._save(job)
            dog = watchdog_factory(proc.pid)
            dog.start()
            try:
                job.exit_code = proc.wait()
            finally:
                dog.stop()
        job.killed_by_watchdog = dog.triggered
        # Reload: a cancel may have been requested while the job ran.
        job.cancel_requested = self.status(job.job_id).cancel_requested
        job.finished_at = time.time()
        if job.cancel_requested:
            job.status = CANCELLED
        else:
            job.status = DONE if job.exit_code == 0 else FAILED
        if dog.triggered and dog.reading_gb is not None:
            job.note = f"killed by memory watchdog at {dog.reading_gb:.2f} GiB available"
        self._save(job)

    def _restore_ollama(self, services: ServiceControl, uat_exists: Callable[[], bool]) -> None:
        try:
            if uat_exists():
                services.start(OLLAMA_SERVICE)
        except Exception:  # noqa: BLE001
            log.exception("could not restart %s", OLLAMA_SERVICE)

    def worker(
        self,
        services: ServiceControl,
        uat_exists: Callable[[], bool] = ollama_has_uat_model,
        poll_s: float = 2.0,
        once: bool = False,
        watchdog_factory: Callable[[int], MemoryWatchdog] = MemoryWatchdog,
    ) -> None:
        """Process jobs FIFO. With once=True, drain the queue and return."""
        with self.worker_lock():
            while True:
                job = self.run_next(services, uat_exists, watchdog_factory)
                if job is None:
                    if once:
                        return
                    time.sleep(poll_s)

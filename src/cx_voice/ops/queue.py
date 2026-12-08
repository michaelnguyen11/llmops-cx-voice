"""Single-host FIFO job queue with a file spool (FR-O1, ADR-006).

Layout under CXV_CACHE_DIR/queue/: worker.lock and jobs/<job_id>/{job.json,output.log,claim,cancel}.
`claim` (created O_EXCL) decides who owns a queued job: the worker that runs it, or `cancel`.
`cancel` is a marker file, so a cancel never rewrites job.json and cannot race the worker.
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
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Protocol
from urllib import error as urlerror
from urllib import request as urlrequest

from cx_voice.common.env import cache_dir
from cx_voice.ops.launcher import IMAGES, JOB_LABEL, LaunchError, launch_spec
from cx_voice.ops.watchdog import DEFAULT_GRACE_S, MemoryWatchdog

log = logging.getLogger("cx_voice.ops.queue")

OLLAMA_SERVICE = "ollama"
UAT_MODEL = "cx-voice:uat"

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
EXIT_REFUSED = 3
REFUSED_PREFIX = "refused:"
POLL_S = 0.2


class ServiceControl(Protocol):
    def stop(self, name: str) -> None: ...
    def start(self, name: str) -> None: ...


REPO_ROOT = Path(__file__).resolve().parents[3]
COMPOSE_PROJECT = "cx-voice-ollama"
COMPOSE_FILE = REPO_ROOT / "deploy" / "ollama" / "compose.yaml"
DEFAULT_OLLAMA_MODELS_DIR = "~/.local/share/cx-voice/ollama"
UAT_MANIFEST = Path("manifests/registry.ollama.ai/library/cx-voice/uat")
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
PROBE_TIMEOUT_S = 2.0

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def ollama_url(environ: Mapping[str, str] | None = None) -> str:
    """OLLAMA_HOST as an http URL (it may lack the scheme; 0.0.0.0 means loopback)."""
    environ = os.environ if environ is None else environ
    raw = (environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST).strip().rstrip("/")
    if "://" not in raw:
        raw = f"http://{raw}"
    return raw.replace("//0.0.0.0", "//127.0.0.1")


def ollama_answers(url: str | None = None, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """True if anything answers on OLLAMA_HOST /api/version (also if it hangs or errors).

    Only a refused or unreachable connection counts as free.
    """
    target = f"{url or ollama_url()}/api/version"
    try:
        with urlrequest.urlopen(target, timeout=timeout):  # noqa: S310 - fixed http(s) URL
            return True
    except urlerror.HTTPError:
        return True  # something spoke HTTP
    except TimeoutError:
        return True  # a listener that does not answer still holds the port
    except urlerror.URLError as exc:
        return isinstance(exc.reason, TimeoutError)
    except OSError:
        return False


class ComposeControl:
    """Stops/starts the Ollama compose service (user-level Docker, no sudo, no polkit).

    stop() is verified: it raises unless the container is no longer running afterwards AND
    nothing answers on OLLAMA_HOST (a system ollama.service would hold the same port).
    """

    def __init__(
        self,
        run: Runner = subprocess.run,
        compose_file: Path = COMPOSE_FILE,
        port_busy: Callable[[], bool] = ollama_answers,
    ) -> None:
        self._run = run
        self._port_busy = port_busy
        self._base = ["docker", "compose", "-p", COMPOSE_PROJECT, "-f", str(compose_file)]

    def command(self, *args: str) -> list[str]:
        return [*self._base, *args]

    def stop(self, name: str) -> None:
        self._run(self.command("stop", name), check=True, capture_output=True, text=True)
        running = self._run(
            self.command("ps", "--status", "running", "-q", name),
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if running.strip():
            raise RuntimeError(f"{name} container is still running after stop")
        if self._port_busy():
            raise RuntimeError(
                f"something still answers on {ollama_url()} after the {name} container stopped; "
                "likely the system ollama.service: run `sudo systemctl disable --now ollama`"
            )

    def start(self, name: str) -> None:
        self._run(self.command("start", name), check=True, capture_output=True, text=True)


def ollama_models_dir(environ: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if environ is None else environ
    return Path(environ.get("CXV_OLLAMA_MODELS_DIR") or DEFAULT_OLLAMA_MODELS_DIR).expanduser()


def ollama_has_uat_model(models_dir: Path | None = None) -> bool:
    """True if the cx-voice:uat manifest exists on disk (works while Ollama is stopped)."""
    return ((models_dir or ollama_models_dir()) / UAT_MANIFEST).is_file()


def kill_job_containers(job_id: str, run: Runner = subprocess.run) -> list[str]:
    """`docker kill` every container labelled cxv.job=<job_id>; returns the ids killed.

    Killing the `docker run` client does not stop its container, so GPU containers must be
    started with `--label cxv.job=$CXV_JOB_ID`. Best effort: never raises.
    """
    label = f"label={JOB_LABEL}={job_id}"
    try:
        listed = run(
            ["docker", "ps", "-q", "--filter", label],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
        ids = listed.split()
        if ids:
            run(["docker", "kill", *ids], capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.SubprocessError):
        log.warning("could not list or kill containers of job %s", job_id)
        return []
    return ids


def proc_start_ticks(pid: int) -> str | None:
    """Start time of `pid` from /proc/<pid>/stat (field 22), or None if it does not exist."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[1].split()[19]


@dataclass
class Job:
    job_id: str
    command: list[str]
    status: str = QUEUED
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    pid: int | None = None
    pgid: int | None = None
    proc_start: str | None = None  # /proc start ticks of pid, to detect pid reuse
    killed_by_watchdog: bool = False
    cancel_requested: bool = False
    note: str = ""
    image: str | None = None  # sft | opd: run in that container (launcher builds docker run)
    image_id: str | None = None  # image id resolved at launch

    def owns_process(self) -> bool:
        """True if the recorded pid is still the process this job started."""
        return (
            self.pid is not None
            and self.pgid == self.pid
            and self.proc_start is not None
            and proc_start_ticks(self.pid) == self.proc_start
        )


def _signal_group(pgid: int, sig: int) -> None:
    with suppress(ProcessLookupError):
        os.killpg(pgid, sig)


class JobQueue:
    def __init__(
        self,
        root: Path | None = None,
        grace_s: float = DEFAULT_GRACE_S,
        runner: Runner = subprocess.run,
    ) -> None:
        self._runner = runner
        self.root = (root or cache_dir()) / "queue"
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.grace_s = grace_s
        self._shutdown = threading.Event()

    # --- spool ---
    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def log_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "output.log"

    def _claim_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "claim"

    def _cancel_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "cancel"

    def _try_claim(self, job_id: str) -> bool:
        """Atomically take ownership of a queued job. Exactly one caller wins."""
        try:
            os.close(os.open(self._claim_path(job_id), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return False
        return True

    def _save(self, job: Job) -> None:
        path = self._job_dir(job.job_id) / "job.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(job), indent=2))
        tmp.replace(path)

    def status(self, job_id: str) -> Job:
        path = self._job_dir(job_id) / "job.json"
        if not path.exists():
            raise KeyError(f"unknown job {job_id}")
        job = Job(**json.loads(path.read_text()))
        job.cancel_requested = self._cancel_path(job_id).exists()
        return job

    def list(self) -> builtins.list[Job]:
        ids = sorted(p.name for p in self.jobs_dir.iterdir() if (p / "job.json").exists())
        return [self.status(i) for i in ids]

    def submit(self, cmd: builtins.list[str], image: str | None = None) -> str:
        if not cmd:
            raise ValueError("empty command")
        if image is not None and image not in IMAGES:
            raise ValueError(f"unknown image {image!r}; choose one of {', '.join(IMAGES)}")
        job_id = f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}"
        self._job_dir(job_id).mkdir()
        self._save(Job(job_id=job_id, command=list(cmd), image=image))
        return job_id

    def cancel(self, job_id: str) -> Job:
        """Queued: mark cancelled. Running: request cancel and SIGTERM its group if it is ours."""
        job = self.status(job_id)
        if job.status not in (QUEUED, RUNNING):
            return job
        if job.status == QUEUED and self._try_claim(job_id):
            job.status, job.finished_at = CANCELLED, time.time()
            job.note = "cancelled while queued"
            self._save(job)
            return self.status(job_id)
        # Claimed by the worker (starting or running): the marker is checked before launch
        # and on every worker poll; signal directly only if the pgid is verifiably the job's.
        self._cancel_path(job_id).touch()
        job = self.status(job_id)
        if job.status == RUNNING and job.pgid is not None and job.owns_process():
            _signal_group(job.pgid, signal.SIGTERM)
        return job

    def _claim_next(self) -> Job | None:
        """Claim the oldest queued job, re-reading job.json under the claim."""
        for job in self.list():
            if job.status != QUEUED or not self._try_claim(job.job_id):
                continue
            fresh = self.status(job.job_id)
            if fresh.status == QUEUED:
                return fresh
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

    def reconcile(self) -> None:
        """After taking the lock: no job can really be running, so fix up leftovers."""
        for job in self.list():
            if job.status == RUNNING:
                if job.pgid is not None and job.owns_process():
                    _signal_group(job.pgid, signal.SIGKILL)
                kill_job_containers(job.job_id, self._runner)
                job.status, job.finished_at, job.note = FAILED, time.time(), "worker died"
                job.pid = job.pgid = job.proc_start = None
                self._save(job)
            elif job.status == QUEUED and self._claim_path(job.job_id).exists():
                self._claim_path(job.job_id).unlink()  # claimed but never started: requeue

    def run_next(
        self,
        services: ServiceControl,
        uat_exists: Callable[[], bool] = ollama_has_uat_model,
        watchdog_factory: Callable[[int], MemoryWatchdog] = MemoryWatchdog,
    ) -> Job | None:
        """Run the oldest queued job. Caller must hold the worker lock."""
        job = self._claim_next()
        if job is None:
            return None
        try:
            services.stop(OLLAMA_SERVICE)
        except Exception as exc:  # noqa: BLE001 - refuse rather than risk overlap with Ollama
            job.exit_code = EXIT_REFUSED
            self._finish(job, FAILED, f"{REFUSED_PREFIX} cannot stop {OLLAMA_SERVICE}: {exc}")
            return job
        try:
            self._execute(job, watchdog_factory)
        finally:
            self._restore_ollama(services, uat_exists)
        return job

    def _finish(self, job: Job, status: str, note: str = "") -> None:
        job.status, job.finished_at, job.note = status, time.time(), note
        job.pid = job.pgid = job.proc_start = None
        self._save(job)

    def _execute(self, job: Job, watchdog_factory: Callable[[int], MemoryWatchdog]) -> None:
        if self._cancel_path(job.job_id).exists() or self._shutdown.is_set():
            self._finish(job, CANCELLED, "cancelled before start")
            return
        try:
            argv, env, image_id = launch_spec(
                image=job.image,
                command=job.command,
                job_id=job.job_id,
                environ=os.environ,
                repo=REPO_ROOT,
                run=self._runner,
            )
        except LaunchError as exc:
            job.exit_code = EXIT_REFUSED
            self._finish(job, FAILED, f"{REFUSED_PREFIX} {exc}")
            return
        job.image_id = image_id
        job.status, job.started_at = RUNNING, time.time()
        self._save(job)
        with self.log_path(job.job_id).open("wb") as out:
            try:
                proc = subprocess.Popen(
                    argv,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
            except OSError as exc:
                job.exit_code = 127
                self._finish(job, FAILED, f"cannot start: {exc}")
                return
            job.pid = job.pgid = proc.pid  # new session: pgid == pid
            job.proc_start = proc_start_ticks(proc.pid)
            self._save(job)
            dog = watchdog_factory(proc.pid)
            dog.on_kill = partial(kill_job_containers, job.job_id, self._runner)
            dog.start()
            try:
                job.exit_code = self._wait(proc, job.job_id)
            finally:
                dog.stop()
                _signal_group(proc.pid, signal.SIGKILL)  # nothing may outlive its job
                if self._was_killed(job.job_id, dog):
                    kill_job_containers(
                        job.job_id, self._runner
                    )  # the client's death is not enough
        job.killed_by_watchdog = dog.triggered
        self._finalize(job, dog)

    def _was_killed(self, job_id: str, dog: MemoryWatchdog) -> bool:
        return (
            dog.triggered
            or bool(dog.error)
            or self._shutdown.is_set()
            or self._cancel_path(job_id).exists()
        )

    def _wait(self, proc: subprocess.Popen[bytes], job_id: str) -> int:
        """Wait for the job; on cancel or worker shutdown SIGTERM its group, SIGKILL after grace."""
        term_at: float | None = None
        while True:
            try:
                return proc.wait(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                pass
            if term_at is None:
                if self._shutdown.is_set() or self._cancel_path(job_id).exists():
                    term_at = time.monotonic()
                    _signal_group(proc.pid, signal.SIGTERM)
            elif time.monotonic() - term_at > self.grace_s:
                _signal_group(proc.pid, signal.SIGKILL)

    def _finalize(self, job: Job, dog: MemoryWatchdog) -> None:
        if dog.triggered:
            gb = dog.reading_gb
            note = "killed by memory watchdog" + (f" at {gb:.2f} GiB available" if gb else "")
            if dog.error:
                note += "; watchdog error"
            self._finish(job, FAILED, note)
        elif dog.error:
            blind = "watchdog blind: meminfo unreadable"
            self._finish(job, FAILED, blind if dog.blind else "watchdog error")
        elif self._cancel_path(job.job_id).exists():
            self._finish(job, CANCELLED, "cancelled while running")
        elif self._shutdown.is_set():
            self._finish(job, FAILED, "interrupted by worker shutdown")
        else:
            self._finish(job, DONE if job.exit_code == 0 else FAILED)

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
    ) -> int:
        """Process jobs FIFO. With once=True, drain the queue and return.

        Returns 3 if a job was refused (Ollama could not be stopped) during a --once run,
        else 0. SIGTERM/SIGINT stop the current job's group, restore Ollama, release the
        lock and return.
        """
        self._shutdown.clear()
        previous = {
            sig: signal.signal(sig, lambda *_: self._shutdown.set())
            for sig in (signal.SIGTERM, signal.SIGINT)
        }
        refused = False
        try:
            with self.worker_lock():
                self.reconcile()
                while not self._shutdown.is_set():
                    job = self.run_next(services, uat_exists, watchdog_factory)
                    if job is None:
                        if once:
                            break
                        self._shutdown.wait(poll_s)
                    elif job.note.startswith(REFUSED_PREFIX):
                        refused = True
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return EXIT_REFUSED if refused and once else 0

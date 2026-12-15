"""MLflow observability of queue jobs (FR-O1, FR-O2; task R.6 follow-up).

Host side only: no swift, vllm, trl or unsloth. Everything here is best effort and bounded:

* The memory series reuses the watchdog's own polling (``MemoryWatchdog.on_sample``), which only
  appends floats. The GPU probe (``nvidia-smi``, which can hang in the driver) runs in its own
  daemon thread (``GpuPoller``) and is never waited for, so it cannot delay a watchdog kill.
* The queue runs every MLflow call under ``fast_mlflow_env`` and an overall deadline
  (``run_bounded``); a sick server costs the job at most that deadline, never a stall.

Each series point carries the wall-clock time it was sampled, which becomes the MLflow metric
timestamp (otherwise every point would be stamped with the push time and charts collapse).
``job.container_cpu_mem_gb`` is the job container's cgroup memory and EXCLUDES CUDA allocations
on the GB10 (measured: 4.3 GB there while nvidia-smi showed 46 GiB for the same job);
``job.gpu_mem_gb`` is the GPU memory nvidia-smi reports for compute processes. Their sum is the
job's share of the unified memory.

Memory metrics are HOST-wide (unified memory, ``/proc/meminfo``): other work on the machine is
included. They are named ``host.mem_*`` for that reason.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from cx_voice.ops.launcher import JOB_LABEL, Runner, clean_env, docker_argv
from cx_voice.ops.watchdog import MemoryWatchdog

log = logging.getLogger("cx_voice.ops.jobtrack")

SAMPLE_INTERVAL_S = 5.0
MAX_POINTS = 5_000  # per series; past this the series is halved (every 2nd point kept)
TRACK_DEADLINE_S = 60.0
GPU_MEM_QUERY = [
    "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
]  # fmt: skip
GPU_QUERY = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
FAST_ENV = {"MLFLOW_HTTP_REQUEST_MAX_RETRIES": "1", "MLFLOW_HTTP_REQUEST_TIMEOUT": "10"}


class GpuUnavailable(Exception):
    """The GPU does not report utilisation (no nvidia-smi, or ``[N/A]``): stop asking."""


GpuProbe = Callable[[], float | None]  # None: a transient miss; raises GpuUnavailable: never
SeriesPoint = tuple[str, int, float, int]  # metric, step (elapsed s), value, wall time (ms)


class JobTracker(Protocol):
    """What the queue needs from ``Tracker`` (fakeable in tests)."""

    def create_gpu_job_run(
        self,
        job_id: str,
        parent_run_id: str | None = None,
        context: Mapping[str, str] | None = None,
    ) -> str: ...

    def log_job_record(
        self,
        run_id: str,
        params: Mapping[str, str],
        tags: Mapping[str, str],
        metrics: Mapping[str, float],
        series: list[SeriesPoint],
    ) -> None: ...

    def end_run(self, run_id: str, status: str) -> None: ...


@contextmanager
def fast_mlflow_env() -> Iterator[None]:
    """Short HTTP timeout and one retry for MLflow calls made while it is active."""
    saved = {k: os.environ.get(k) for k in FAST_ENV}
    os.environ.update(FAST_ENV)
    try:
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


class TrackingBusy(RuntimeError):
    """A previous tracking call is still running (abandoned after its deadline)."""


_inflight: threading.Thread | None = None


def run_bounded[T](fn: Callable[[], T], deadline_s: float) -> T:
    """Run ``fn`` under the fast MLflow env in a daemon thread; ``TimeoutError`` after the deadline.

    A call that outlives the deadline is abandoned (daemon thread), not waited for. Only one
    tracking call runs at a time: while an abandoned one is alive, ``TrackingBusy`` is raised
    (the fast env and the credentials live in ``os.environ`` and must not overlap).
    """
    global _inflight
    if _inflight is not None and _inflight.is_alive():
        raise TrackingBusy("a previous mlflow call is still running")
    box: dict[str, object] = {}

    def target() -> None:
        try:
            with fast_mlflow_env():
                box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            box["error"] = exc

    thread = threading.Thread(target=target, name="cxv-track", daemon=True)
    _inflight = thread
    thread.start()
    thread.join(deadline_s)
    if thread.is_alive():
        raise TimeoutError(f"mlflow call exceeded {deadline_s:g}s")
    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["value"]  # type: ignore[return-value]


_child: subprocess.Popen[str] | None = None  # the last nvidia-smi child


def nvidia_smi_util(timeout_s: float = 2.0) -> float | None:
    """GPU utilisation in percent. ``None`` on a timeout, error or while the previous child is
    still alive (stuck probes must not pile up); ``GpuUnavailable`` if the GPU does not report it
    (no nvidia-smi, ``[N/A]``). Never waits on a hung child. The child gets no ``MLFLOW_*`` vars.
    """
    global _child
    if _child is not None and _child.poll() is None:
        return None
    try:
        proc = _child = subprocess.Popen(  # noqa: S603 - fixed argv
            GPU_QUERY, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            env=clean_env(),
        )  # fmt: skip
    except OSError as exc:
        raise GpuUnavailable("nvidia-smi not runnable") from exc
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()  # no wait(): a child stuck in the driver (D state) must not block us
        return None
    first = (out or "").strip().splitlines()[:1]
    try:
        return float(first[0])
    except (IndexError, ValueError) as exc:
        raise GpuUnavailable(f"no utilisation reported: {first!r}") from exc


_mem_child: subprocess.Popen[str] | None = None  # the last compute-apps query


def parse_gpu_mem_gb(out: str) -> float | None:
    """GiB from ``pid, used_memory`` CSV lines (MiB, summed over processes; one GPU, one job).

    An empty output is 0.0 (no compute process); ``None`` if any line does not parse
    (``[N/A]``, garbage).
    """
    total = 0.0
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            total += float(parts[1])
        except (IndexError, ValueError):
            return None
    return round(total / 1024, 3)


def nvidia_smi_gpu_mem_gb(timeout_s: float = 2.0) -> float | None:
    """GPU memory of all compute processes in GiB, queried on the host like ``nvidia_smi_util``.

    ``None`` on a timeout, error, parse failure or while the previous child is alive; never
    raises and never waits on a hung child.
    """
    global _mem_child
    if _mem_child is not None and _mem_child.poll() is None:
        return None
    try:
        proc = _mem_child = subprocess.Popen(  # noqa: S603 - fixed argv
            GPU_MEM_QUERY, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            env=clean_env(),
        )  # fmt: skip
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        return None
    except OSError:
        return None
    return parse_gpu_mem_gb(out or "")


class GpuPoller:
    """Daemon thread that keeps the latest GPU utilisation in ``latest`` (a plain float).

    ``stop()`` never blocks for more than ``join_s``: a hung probe is abandoned with its thread.
    """

    def __init__(
        self, probe: GpuProbe, interval_s: float, join_s: float = 0.5, name: str = "cxv-gpu-poll"
    ) -> None:
        self.latest: float | None = None
        self.peak: float | None = None
        self.unavailable = False
        self._probe = probe
        self._interval_s = interval_s
        self._join_s = join_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(self._join_s)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.latest = self._probe()
                if self.latest is not None and (self.peak is None or self.latest > self.peak):
                    self.peak = self.latest
            except GpuUnavailable:
                self.unavailable = True
                return  # [N/A] is permanent: stop asking
            except Exception:  # noqa: BLE001 - a broken probe is a miss, not a crash
                self.latest = None
            self._stop.wait(self._interval_s)


# --- container memory ---------------------------------------------------------------------

GIB = 1024**3
DOCKER_TIMEOUT_S = 5.0
STATS_EVERY_S = 60.0
CGROUP_ROOT = Path("/sys/fs/cgroup")
_UNITS = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": GIB, "tib": 1024**4}


def parse_mem_usage(text: str) -> float | None:
    """GiB from ``docker stats`` ``MemUsage`` (``12.3GiB / 20GiB``); ``None`` if not parseable."""
    m = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", text)
    unit = _UNITS.get(m.group(2).lower()) if m else None
    if m is None or unit is None:
        return None
    try:
        return float(m.group(1)) * unit / GIB
    except ValueError:
        return None


def cgroup_candidates(root: Path, cid: str) -> list[Path]:
    """Where cgroup v2 keeps a container's ``memory.current`` (systemd and cgroupfs drivers)."""
    return [
        root / "system.slice" / f"docker-{cid}.scope" / "memory.current",
        root / "docker" / cid / "memory.current",
    ]


class ContainerMemProbe:
    """CPU-side memory of the job's container in GiB, for ``GpuPoller``; best effort, bounded.

    This EXCLUDES CUDA allocations on the GB10 (``memory.current`` showed 4.3 GB for a job that
    nvidia-smi showed at 46 GiB): it is the container's host-side memory only. The ``docker stats``
    fallback is also cache-adjusted (it excludes inactive file cache), so its series differs
    slightly from ``memory.current``; it runs at most every ``STATS_EVERY_S`` seconds.

    Finds the container once (``docker ps -q --no-trunc`` on the ``cxv.job`` label) and then
    reads cgroup v2 ``memory.current``; if that file is not there, ``docker stats --no-stream``.
    Every call returns ``None`` on a miss (no container yet, docker error, timeout); it never
    raises. Runs only in a poller thread, never in the watchdog or the sampler.
    """

    def __init__(
        self,
        prefix: list[str],
        job_id: str,
        run: Runner = subprocess.run,
        cgroup_root: Path = CGROUP_ROOT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._prefix, self._job_id, self._run = prefix, job_id, run
        self._root = cgroup_root
        self._clock = clock
        self._cid: str | None = None
        self._no_cgroup = False  # the cgroup file is not where we look: use docker stats, slowly
        self._cgroup_ok = False  # a cgroup read has succeeded at least once
        self._stats_at: float | None = None

    def _docker(self, args: list[str]) -> str | None:
        try:
            done = self._run(
                docker_argv(self._prefix, args), capture_output=True, text=True, check=True,
                timeout=DOCKER_TIMEOUT_S, env=clean_env(),
            )  # fmt: skip
        except Exception:  # noqa: BLE001 - best effort: a miss, not a crash
            return None
        return str(done.stdout)

    def _find(self) -> str | None:
        out = self._docker(
            ["ps", "-q", "--no-trunc", "--filter", f"label={JOB_LABEL}={self._job_id}"]
        )
        ids = (out or "").split()
        self._cid = ids[0] if ids else None
        return self._cid

    def _from_cgroup(self, cid: str) -> float | None:
        for path in cgroup_candidates(self._root, cid):
            try:
                value = int(path.read_text().strip()) / GIB
            except (OSError, ValueError):
                continue
            self._cgroup_ok = True
            return value
        if not self._cgroup_ok:  # a miss after a good read is the container exiting, not a layout
            self._no_cgroup = True
        return None

    def _from_stats(self, cid: str) -> float | None:
        self._stats_at = self._clock()
        out = self._docker(["stats", "--no-stream", "--format", "{{.MemUsage}}", cid])
        return parse_mem_usage(out or "")

    def __call__(self) -> float | None:
        cid = self._cid or self._find()
        if cid is None:
            return None
        value = None if self._no_cgroup else self._from_cgroup(cid)
        if value is None:
            now = self._clock()
            if self._stats_at is not None and now - self._stats_at < STATS_EVERY_S:
                return None  # docker stats is slow and heavy: at most once a minute
            value = self._from_stats(cid)
        if value is None:
            self._cid = None  # the container may be gone: look again next time
            return None
        return round(value, 3)


@dataclass
class _Series:
    points: list[tuple[int, float, int]] = field(default_factory=list)
    stride: int = 1
    ticks: int = 0

    def add(self, step: int, value: float, ts_ms: int) -> None:
        self.ticks += 1
        if (self.ticks - 1) % self.stride:
            return
        self.points.append((step, value, ts_ms))
        if len(self.points) >= MAX_POINTS:  # downsample instead of dropping the tail
            self.points = self.points[::2]
            self.stride *= 2


@dataclass
class JobSampler:
    """Watchdog ``on_sample`` callback: a ``(metric, step, value, wall ms)`` point per interval.

    Step is the elapsed seconds since the job started; ``wall`` stamps each point with its real
    sample time. It only reads floats the watchdog and the pollers already hold; it does no I/O.
    A poll with a failed meminfo read is skipped.
    """

    interval_s: float = SAMPLE_INTERVAL_S
    gpu: GpuPoller | None = None
    container: GpuPoller | None = None  # cgroup memory: excludes CUDA allocations
    gpu_mem: GpuPoller | None = None
    clock: Callable[[], float] = time.monotonic
    wall: Callable[[], float] = time.time
    _series: dict[str, _Series] = field(default_factory=dict)
    _t0: float | None = None
    _last: float | None = None
    _errors: int = 0

    def __call__(self, dog: MemoryWatchdog) -> None:
        now = self.clock()
        if self._t0 is None:
            self._t0 = now
        if dog.read_failures > 0 or dog.total_gb is None or dog.last_available_gb is None:
            return
        if self._last is not None and now - self._last < self.interval_s:
            return
        self._last = now
        step, ts_ms = int(now - self._t0), int(self.wall() * 1000)
        used = round(dog.total_gb - dog.last_available_gb, 3)
        self._add("host.mem_used_gb", step, used, ts_ms)
        if self.gpu is not None and self.gpu.latest is not None:
            self._add("gpu.util_pct", step, self.gpu.latest, ts_ms)
        if self.gpu_mem is not None and self.gpu_mem.latest is not None:
            self._add("job.gpu_mem_gb", step, self.gpu_mem.latest, ts_ms)
        if self.container is not None and self.container.latest is not None:
            self._add("job.container_cpu_mem_gb", step, self.container.latest, ts_ms)

    def _add(self, key: str, step: int, value: float, ts_ms: int) -> None:
        self._series.setdefault(key, _Series()).add(step, value, ts_ms)

    def flat(self) -> list[SeriesPoint]:
        return [(k, s, v, t) for k, series in self._series.items() for s, v, t in series.points]


def cmd_kind(command: list[str]) -> str:
    """``swift sft`` for ``swift sft cfg.yaml``; else the program name."""
    if not command:
        return ""
    prog = command[0].rsplit("/", 1)[-1]
    if prog == "swift" and len(command) > 1 and not command[1].startswith("-"):
        return f"swift {command[1]}"
    return prog

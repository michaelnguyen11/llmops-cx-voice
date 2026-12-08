"""Memory watchdog (FR-O2, NFR-4): kill a job's process group before MemAvailable hits the floor.

The GB10 has unified CPU/GPU memory, so `MemAvailable` in /proc/meminfo is the signal.
A breach is an emergency: the group gets SIGKILL at once (no grace period) and the optional
`on_kill` callback runs from the watchdog thread, so the queue can `docker kill` the job's
containers, which are not in the process group. Graceful SIGTERM is for user cancel only.
"""

from __future__ import annotations

import importlib
import logging
import os
import signal
import threading
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("cx_voice.ops.watchdog")

MEMINFO = Path("/proc/meminfo")
DEFAULT_FLOOR_GB = 18.0
DEFAULT_POLL_MS = 500
DEFAULT_GRACE_S = 10.0
DEFAULT_MAX_READ_FAILURES = 5
_GIB = 1024**3


def floor_gb_from_env() -> float:
    """Floor in GiB from CXV_MEM_FLOOR_GB (default 18)."""
    return float(os.environ.get("CXV_MEM_FLOOR_GB", DEFAULT_FLOOR_GB))


def max_read_failures_from_env() -> int:
    """Consecutive unreadable polls before failing closed (CXV_WATCHDOG_MAX_READ_FAILURES)."""
    return int(os.environ.get("CXV_WATCHDOG_MAX_READ_FAILURES", DEFAULT_MAX_READ_FAILURES))


def read_mem_available_gb(meminfo: Path = MEMINFO) -> float:
    """Return MemAvailable in GiB. Raises ValueError if the field is missing."""
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024 / _GIB  # value is in kB
    raise ValueError(f"MemAvailable not found in {meminfo}")


class MemoryWatchdog:
    """Polls MemAvailable in a thread; on breach SIGKILLs the process group `pgid`.

    `on_kill` (set at construction or later, before `start`) is called right after the
    SIGKILL, in the watchdog thread; the queue uses it to kill labelled containers.
    """

    def __init__(
        self,
        pgid: int,
        floor_gb: float | None = None,
        poll_ms: int = DEFAULT_POLL_MS,
        meminfo: Path = MEMINFO,
        max_read_failures: int | None = None,
        on_kill: Callable[[], object] | None = None,
    ) -> None:
        self.pgid = pgid
        self.max_read_failures = (
            max_read_failures_from_env() if max_read_failures is None else max_read_failures
        )
        self.read_failures = 0
        self.floor_gb = floor_gb_from_env() if floor_gb is None else floor_gb
        self.poll_s = poll_ms / 1000
        self.on_kill = on_kill
        self.meminfo = meminfo
        self.triggered = False
        self.error = False  # watchdog itself failed; the queue marks the job failed
        self.blind = False  # error cause: MemAvailable unreadable too often (fail closed)
        self.reading_gb: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cxv-watchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def check_once(self) -> bool:
        """Read memory once; kill the group if below the floor. Returns True if it killed."""
        try:
            avail = read_mem_available_gb(self.meminfo)
        except (OSError, ValueError):
            return self._read_failed()
        self.read_failures = 0
        if avail >= self.floor_gb:
            return False
        self.triggered = True
        self.reading_gb = avail
        log.error(
            "watchdog: MemAvailable %.2f GiB below floor %.2f GiB; killing process group %d",
            avail,
            self.floor_gb,
            self.pgid,
        )
        self._terminate()
        return True

    def _read_failed(self) -> bool:
        """Fail closed: too many unreadable polls in a row kills the job."""
        self.read_failures += 1
        log.exception("watchdog cannot read %s (%d in a row)", self.meminfo, self.read_failures)
        if self.read_failures < self.max_read_failures:
            return False
        self.error = self.blind = True
        log.error(
            "watchdog blind: %s unreadable for %d polls; killing process group %d",
            self.meminfo,
            self.read_failures,
            self.pgid,
        )
        self._terminate()
        return True

    def _terminate(self) -> None:
        """SIGKILL the group now, then run `on_kill`; each step runs even if the other fails."""
        try:
            os.killpg(self.pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:  # noqa: BLE001 - still run on_kill; the queue SIGKILLs again at exit
            self.error = True
            log.exception("watchdog: SIGKILL failed for group %d", self.pgid)
        if self.on_kill is None:
            return
        try:
            self.on_kill()
        except Exception:  # noqa: BLE001
            self.error = True
            log.exception("watchdog: on_kill callback failed")

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if self.check_once():
                    return
                self._stop.wait(self.poll_s)
        except Exception:  # noqa: BLE001 - the thread must never die silently
            log.exception("watchdog: loop crashed; killing process group %d", self.pgid)
            self.error = True
            self._terminate()


def cap_gpu_memory(fraction: float | None = None, device: int = 0) -> float:
    """Call at the start of a GPU job: cap this process's CUDA allocations (NFR-4).

    Fraction defaults to CXV_GPU_MEM_FRACTION, else 0.85. torch is imported lazily.
    """
    frac = float(os.environ.get("CXV_GPU_MEM_FRACTION", 0.85)) if fraction is None else fraction
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"memory fraction must be in (0, 1], got {frac}")
    torch = importlib.import_module("torch")
    torch.cuda.set_per_process_memory_fraction(frac, device)
    return frac

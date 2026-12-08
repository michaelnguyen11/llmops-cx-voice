"""Memory watchdog (FR-O2, NFR-4): kill a job's process group before MemAvailable hits the floor.

The GB10 has unified CPU/GPU memory, so `MemAvailable` in /proc/meminfo is the signal.
"""

from __future__ import annotations

import importlib
import logging
import os
import signal
import threading
import time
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


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_process_group(pgid: int, grace_s: float = DEFAULT_GRACE_S) -> bool:
    """SIGTERM the whole group, then SIGKILL after `grace_s`. Returns True if SIGKILL was needed."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if not _group_alive(pgid):
            return False
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return False
    return True


class MemoryWatchdog:
    """Polls MemAvailable in a thread; on breach kills the process group `pgid`."""

    def __init__(
        self,
        pgid: int,
        floor_gb: float | None = None,
        poll_ms: int = DEFAULT_POLL_MS,
        grace_s: float = DEFAULT_GRACE_S,
        meminfo: Path = MEMINFO,
        max_read_failures: int | None = None,
    ) -> None:
        self.pgid = pgid
        self.max_read_failures = (
            max_read_failures_from_env() if max_read_failures is None else max_read_failures
        )
        self.read_failures = 0
        self.floor_gb = floor_gb_from_env() if floor_gb is None else floor_gb
        self.poll_s = poll_ms / 1000
        self.grace_s = grace_s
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
        """SIGTERM the group, SIGKILL after the grace period; SIGKILL fallback on any error."""
        try:
            if kill_process_group(self.pgid, self.grace_s):
                log.error("watchdog: group %d ignored SIGTERM, sent SIGKILL", self.pgid)
        except Exception:  # noqa: BLE001 - last resort must not be skipped
            log.exception("watchdog: SIGTERM path failed for group %d", self.pgid)
            self._fallback_kill()

    def _fallback_kill(self) -> None:
        """Mark the watchdog as failed and SIGKILL the group, ignoring further errors."""
        self.error = True
        try:
            os.killpg(self.pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:  # noqa: BLE001
            log.exception("watchdog: fallback SIGKILL failed for group %d", self.pgid)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if self.check_once():
                    return
                self._stop.wait(self.poll_s)
        except Exception:  # noqa: BLE001 - the thread must never die silently
            log.exception("watchdog: loop crashed; killing process group %d", self.pgid)
            self._fallback_kill()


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

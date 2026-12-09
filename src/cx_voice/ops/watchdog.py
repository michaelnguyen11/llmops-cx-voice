"""Memory watchdog (FR-O2, NFR-4, ADR-011).

The GB10 has unified CPU/GPU memory, so host ``MemAvailable`` in /proc/meminfo is the signal.
A breach is an emergency: SIGKILL to the job's process group at once (no grace period), then
``on_kill`` runs from the watchdog thread so the queue can ``docker kill`` the labelled
containers, which are not in the process group. The watchdog fails closed: if meminfo is
unreadable ``max_read_failures`` polls in a row it kills the job too. SIGTERM with a grace
period is for user cancel and worker shutdown only (queue.py), never for a breach.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("cx_voice.ops.watchdog")

MEMINFO = Path("/proc/meminfo")
DEFAULT_POLL_MS = 500
_GIB = 1024**3


def read_meminfo_gb(meminfo: Path = MEMINFO) -> tuple[float, float]:
    """``(MemTotal, MemAvailable)`` in GiB. Raises ``ValueError`` if a field is missing."""
    found: dict[str, float] = {}
    for line in meminfo.read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            found[key] = int(rest.split()[0]) * 1024 / _GIB  # kB -> GiB
    if len(found) != 2:
        raise ValueError(f"MemTotal/MemAvailable not found in {meminfo}")
    return found["MemTotal"], found["MemAvailable"]


class MemoryWatchdog:
    """Polls MemAvailable in a thread; on breach SIGKILLs the process group ``pgid``."""

    def __init__(
        self,
        pgid: int,
        floor_gb: float,
        max_read_failures: int = 5,
        poll_ms: int = DEFAULT_POLL_MS,
        meminfo: Path = MEMINFO,
        on_kill: Callable[[], object] | None = None,
        on_sample: Callable[[MemoryWatchdog], object] | None = None,
    ) -> None:
        self.pgid = pgid
        self.floor_gb = floor_gb
        self.max_read_failures = max_read_failures
        self.poll_s = poll_ms / 1000
        self.meminfo = meminfo
        self.on_kill = on_kill
        self.on_sample = on_sample  # called each poll after a good read; errors are ignored
        self.read_failures = 0
        self.triggered = False  # MemAvailable fell below the floor
        self.blind = False  # meminfo unreadable too often (fail closed)
        self.error = False  # the watchdog itself failed; the queue marks the job failed
        self.reading_gb: float | None = None  # MemAvailable at the breach
        self.total_gb: float | None = None
        self.min_available_gb: float | None = None
        self.last_available_gb: float | None = None
        self.first_available_gb: float | None = None
        self._sample_log_at = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cxv-watchdog", daemon=True)

    @property
    def peak_used_gb(self) -> float | None:
        """Highest host memory use seen (MemTotal minus the lowest MemAvailable)."""
        if self.total_gb is None or self.min_available_gb is None:
            return None
        return round(self.total_gb - self.min_available_gb, 2)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            # Bounded: a thread stuck in on_kill must not hold up the worker forever.
            self._thread.join(max(5.0, 10 * self.poll_s))

    def check_once(self) -> bool:
        """Read memory once; kill the job if below the floor or blind. True if it killed."""
        try:
            total, avail = read_meminfo_gb(self.meminfo)
        except (OSError, ValueError):
            return self._read_failed()
        self.read_failures = 0
        self.total_gb = total
        self.last_available_gb = avail
        if self.first_available_gb is None:
            self.first_available_gb = avail
        if self.min_available_gb is None or avail < self.min_available_gb:
            self.min_available_gb = avail
        if avail >= self.floor_gb:
            return False
        self.triggered = True
        self.reading_gb = avail
        log.error(
            "watchdog: MemAvailable %.2f GiB below floor %.2f GiB; killing group %d",
            avail,
            self.floor_gb,
            self.pgid,
        )
        self._terminate()
        return True

    def _read_failed(self) -> bool:
        self.read_failures += 1
        log.error("watchdog cannot read %s (%d in a row)", self.meminfo, self.read_failures)
        if self.read_failures < self.max_read_failures:
            return False
        self.error = self.blind = True
        log.error("watchdog blind: killing group %d", self.pgid)
        self._terminate()
        return True

    def _terminate(self) -> None:
        """SIGKILL the group now, then ``on_kill``; each step runs even if the other fails."""
        try:
            os.killpg(self.pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            self.error = True
            log.exception("watchdog: SIGKILL failed for group %d", self.pgid)
        if self.on_kill is None:
            return
        try:
            self.on_kill()
        except Exception:  # noqa: BLE001 - the kill path must not stop half way
            self.error = True
            log.exception("watchdog: on_kill failed")

    def _sample(self) -> None:
        if self.on_sample is None:
            return
        try:
            self.on_sample(self)
        except Exception:  # noqa: BLE001 - observability must never disturb the guard
            now = time.monotonic()
            if now - self._sample_log_at >= 60.0:  # rate limited: one line a minute
                self._sample_log_at = now
                log.warning("watchdog: on_sample failed", exc_info=True)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if self.check_once():
                    return
                self._sample()
                self._stop.wait(self.poll_s)
        except Exception:  # noqa: BLE001 - the thread must never die silently
            log.exception("watchdog: loop crashed; killing group %d", self.pgid)
            self.error = True
            self._terminate()

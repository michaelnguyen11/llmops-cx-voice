"""MLflow observability of queue jobs (task R.6 follow-up): wait, run time, memory timeline.

Host side only: no swift, vllm, trl or unsloth. Everything here is best effort. The queue calls
``record_job`` inside a try/except, and a tracking failure only logs a warning; it never fails or
stalls a job. The memory series reuses the watchdog's own polling (``MemoryWatchdog.on_sample``):
there is no second poller.
"""

from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from cx_voice.ops.watchdog import MemoryWatchdog

log = logging.getLogger("cx_voice.ops.jobtrack")

SAMPLE_INTERVAL_S = 5.0
MAX_SAMPLES = 20_000  # ~28 h at 5 s; later samples are dropped
GPU_QUERY = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]

GpuProbe = Callable[[], float | None]


class JobTracker(Protocol):
    """What the queue needs from ``Tracker`` (fakeable in tests)."""

    def create_gpu_job_run(self, job_id: str) -> str: ...

    def log_job_record(
        self,
        run_id: str,
        params: Mapping[str, str],
        tags: Mapping[str, str],
        metrics: Mapping[str, float],
        series: list[tuple[str, int, float]],
    ) -> None: ...

    def finish_run(self, run_id: str, ok: bool = True) -> None: ...


def nvidia_smi_util(timeout_s: float = 1.0) -> float | None:
    """GPU utilisation in percent, or ``None`` (no nvidia-smi, timeout, ``[N/A]``)."""
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv
            GPU_QUERY, capture_output=True, text=True, check=True, timeout=timeout_s
        ).stdout.strip()
        return float(out.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


@dataclass
class JobSampler:
    """Collects ``(metric, step, value)`` points from the watchdog, one per ``interval_s``.

    Step is the elapsed seconds since the job started. The GPU probe is dropped after its first
    ``None`` so an unsupported GPU is not queried again.
    """

    interval_s: float = SAMPLE_INTERVAL_S
    gpu_probe: GpuProbe | None = None
    clock: Callable[[], float] = time.monotonic
    series: list[tuple[str, int, float]] = field(default_factory=list)
    _t0: float | None = None
    _last: float | None = None

    def __call__(self, dog: MemoryWatchdog) -> None:
        now = self.clock()
        if self._t0 is None:
            self._t0 = now
        if self._last is not None and now - self._last < self.interval_s:
            return
        if len(self.series) >= MAX_SAMPLES or dog.total_gb is None:
            return
        self._last = now
        step = int(now - self._t0)
        if dog.last_available_gb is not None:
            self.series.append(
                ("mem.used_gb", step, round(dog.total_gb - dog.last_available_gb, 3))
            )
        self._sample_gpu(step)

    def _sample_gpu(self, step: int) -> None:
        if self.gpu_probe is None:
            return
        try:
            util = self.gpu_probe()
        except Exception:  # noqa: BLE001 - a probe must never reach the watchdog thread
            util = None
        if util is None:
            self.gpu_probe = None
            return
        self.series.append(("gpu.util_pct", step, util))


def cmd_kind(command: list[str]) -> str:
    """``swift sft`` for ``swift sft cfg.yaml``; else the program name."""
    if not command:
        return ""
    prog = command[0].rsplit("/", 1)[-1]
    if prog == "swift" and len(command) > 1 and not command[1].startswith("-"):
        return f"swift {command[1]}"
    return prog

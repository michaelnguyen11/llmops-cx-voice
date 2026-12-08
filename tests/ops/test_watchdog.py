"""Memory watchdog: floor kill, fail closed, peak tracking (FR-O2, ADR-011)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from fakes import write_meminfo

from cx_voice.ops.watchdog import MemoryWatchdog, read_meminfo_gb


def spawn() -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )


def test_read_meminfo(meminfo: Path) -> None:
    assert read_meminfo_gb(meminfo) == (128.0, 100.0)


def test_read_meminfo_missing_field(tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    bad.write_text("MemTotal: 1 kB\n")
    with pytest.raises(ValueError):
        read_meminfo_gb(bad)


def test_above_floor_does_not_kill_and_tracks_peak(tmp_path: Path) -> None:
    info = tmp_path / "m"
    dog = MemoryWatchdog(pgid=2**22, floor_gb=18.0, meminfo=info)
    for available in (60.0, 40.0, 90.0):
        write_meminfo(info, available)
        assert dog.check_once() is False
    assert dog.min_available_gb == 40.0
    assert dog.peak_used_gb == 88.0
    assert not dog.triggered


def test_below_floor_sigkills_group_and_calls_on_kill(tmp_path: Path) -> None:
    proc = spawn()
    called: list[bool] = []
    dog = MemoryWatchdog(
        proc.pid,
        floor_gb=18.0,
        meminfo=write_meminfo(tmp_path / "m", 5.0),
        on_kill=lambda: called.append(True),
    )
    try:
        assert dog.check_once() is True
        assert proc.wait(timeout=5) == -9  # SIGKILL, no grace period
    finally:
        proc.kill()
    assert dog.triggered and dog.reading_gb == 5.0 and called == [True]


def test_fail_closed_after_max_read_failures(tmp_path: Path) -> None:
    proc = spawn()
    called: list[bool] = []
    dog = MemoryWatchdog(
        proc.pid,
        floor_gb=18.0,
        max_read_failures=3,
        meminfo=tmp_path / "missing",
        on_kill=lambda: called.append(True),
    )
    try:
        assert dog.check_once() is False
        assert dog.check_once() is False
        assert proc.poll() is None  # not yet
        assert dog.check_once() is True
        assert proc.wait(timeout=5) == -9
    finally:
        proc.kill()
    assert dog.blind and dog.error and not dog.triggered and called == [True]


def test_successful_read_resets_failure_count(tmp_path: Path) -> None:
    info = tmp_path / "m"
    dog = MemoryWatchdog(2**22, floor_gb=18.0, max_read_failures=2, meminfo=info)
    assert dog.check_once() is False  # unreadable, 1
    write_meminfo(info, 90.0)
    assert dog.check_once() is False
    info.unlink()
    assert dog.check_once() is False  # unreadable, 1 again
    assert not dog.blind


def test_on_kill_failure_is_recorded_not_raised(tmp_path: Path) -> None:
    def boom() -> None:
        raise RuntimeError("docker gone")

    dog = MemoryWatchdog(2**22, 18.0, meminfo=write_meminfo(tmp_path / "m", 1.0), on_kill=boom)
    assert dog.check_once() is True
    assert dog.error and dog.triggered


def test_thread_kills_job(tmp_path: Path) -> None:
    proc = spawn()
    dog = MemoryWatchdog(proc.pid, 18.0, poll_ms=10, meminfo=write_meminfo(tmp_path / "m", 2.0))
    dog.start()
    try:
        assert proc.wait(timeout=5) == -9
    finally:
        dog.stop()
        proc.kill()
    assert dog.triggered

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from cx_voice.ops.watchdog import (
    MemoryWatchdog,
    cap_gpu_memory,
    floor_gb_from_env,
    max_read_failures_from_env,
    read_mem_available_gb,
)

GIB_KB = 1024 * 1024


def write_meminfo(path: Path, gib: float) -> None:
    path.write_text(f"MemTotal: 131072000 kB\nMemAvailable: {int(gib * GIB_KB)} kB\n")


def test_read_mem_available(tmp_path: Path) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 40)
    assert read_mem_available_gb(f) == pytest.approx(40)


def test_read_mem_available_missing_field(tmp_path: Path) -> None:
    f = tmp_path / "meminfo"
    f.write_text("MemTotal: 1 kB\n")
    with pytest.raises(ValueError):
        read_mem_available_gb(f)


def test_floor_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CXV_MEM_FLOOR_GB", raising=False)
    assert floor_gb_from_env() == 18.0
    monkeypatch.setenv("CXV_MEM_FLOOR_GB", "25")
    assert floor_gb_from_env() == 25.0


def test_no_kill_above_floor(tmp_path: Path) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 40)
    dog = MemoryWatchdog(pgid=999999, floor_gb=18, meminfo=f)
    assert dog.check_once() is False
    assert dog.triggered is False


def test_watchdog_kills_sleeper_group(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 40)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    dog = MemoryWatchdog(pgid=proc.pid, floor_gb=18, poll_ms=20, meminfo=f)
    dog.start()
    try:
        time.sleep(0.15)
        assert proc.poll() is None  # healthy memory: still running
        write_meminfo(f, 5)
        assert proc.wait(timeout=10) != 0
    finally:
        dog.stop()
        if proc.poll() is None:
            proc.kill()
    assert dog.triggered
    assert dog.reading_gb == pytest.approx(5)
    assert "below floor" in caplog.text and "5.00 GiB" in caplog.text


def test_watchdog_breach_is_sigkill_at_once_and_runs_on_kill(tmp_path: Path) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 1)
    code = (
        "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('r',flush=True); time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], start_new_session=True, stdout=subprocess.PIPE
    )
    assert proc.stdout is not None
    proc.stdout.readline()  # handler installed
    calls: list[str] = []
    dog = MemoryWatchdog(
        pgid=proc.pid, floor_gb=18, meminfo=f, on_kill=lambda: calls.append("kill")
    )
    start = time.monotonic()
    assert dog.check_once() is True
    assert proc.wait(timeout=10) == -9  # SIGTERM is ignored; no grace period
    assert time.monotonic() - start < 2
    assert calls == ["kill"]
    proc.stdout.close()


def test_cap_gpu_memory_validates_fraction() -> None:
    with pytest.raises(ValueError):
        cap_gpu_memory(1.5)


def test_cap_gpu_memory_uses_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[float, int]] = []

    class Cuda:
        @staticmethod
        def set_per_process_memory_fraction(frac: float, device: int) -> None:
            calls.append((frac, device))

    class FakeTorch:
        cuda = Cuda

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)  # type: ignore[arg-type]
    assert cap_gpu_memory(0.5) == 0.5
    assert calls == [(0.5, 0)]


def test_watchdog_survives_kill_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 1)

    def boom(pgid: int, sig: int) -> None:
        raise PermissionError("nope")

    monkeypatch.setattr("cx_voice.ops.watchdog.os.killpg", boom)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    called = threading.Event()
    dog = MemoryWatchdog(pgid=proc.pid, floor_gb=18, poll_ms=20, meminfo=f, on_kill=called.set)
    dog.start()
    try:
        assert called.wait(timeout=10)  # on_kill still runs when killpg fails
    finally:
        dog.stop()
        proc.kill()
        proc.wait()
    assert dog.triggered and dog.error


def test_failing_on_kill_marks_error_but_group_is_killed(tmp_path: Path) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 1)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )

    def broken() -> None:
        raise RuntimeError("docker gone")

    dog = MemoryWatchdog(pgid=proc.pid, floor_gb=18, meminfo=f, on_kill=broken)
    assert dog.check_once() is True
    assert proc.wait(timeout=10) == -9
    assert dog.triggered and dog.error


def test_watchdog_loop_crash_falls_back_to_sigkill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 40)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    dog = MemoryWatchdog(pgid=proc.pid, floor_gb=18, poll_ms=20, meminfo=f)

    def crash() -> bool:
        raise RuntimeError("bug")

    monkeypatch.setattr(dog, "check_once", crash)
    dog.start()
    try:
        assert proc.wait(timeout=10) == -9
    finally:
        dog.stop()
        if proc.poll() is None:
            proc.kill()
    assert dog.error and "loop crashed" in caplog.text


def test_watchdog_fails_closed_when_meminfo_unreadable(tmp_path: Path) -> None:
    f = tmp_path / "meminfo"
    write_meminfo(f, 40)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    dog = MemoryWatchdog(pgid=proc.pid, floor_gb=18, meminfo=f, max_read_failures=3)
    try:
        f.unlink()
        assert dog.check_once() is False and dog.check_once() is False
        assert proc.poll() is None  # below the limit: still running
        write_meminfo(f, 40)
        assert dog.check_once() is False and dog.read_failures == 0  # good read resets
        f.unlink()
        assert [dog.check_once() for _ in range(3)] == [False, False, True]
        assert proc.wait(timeout=10) == -9
    finally:
        if proc.poll() is None:
            proc.kill()
    assert dog.error and dog.blind and not dog.triggered


def test_max_read_failures_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CXV_WATCHDOG_MAX_READ_FAILURES", raising=False)
    assert max_read_failures_from_env() == 5
    monkeypatch.setenv("CXV_WATCHDOG_MAX_READ_FAILURES", "2")
    assert max_read_failures_from_env() == 2

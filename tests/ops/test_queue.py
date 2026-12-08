import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cx_voice.cli import app
from cx_voice.common.env import cache_dir
from cx_voice.ops.queue import CANCELLED, DONE, FAILED, QUEUED, JobQueue
from cx_voice.ops.watchdog import MemoryWatchdog


class FakeServices:
    def __init__(self, fail_stop: bool = False) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail_stop = fail_stop

    def stop(self, name: str) -> None:
        if self.fail_stop:
            raise RuntimeError("denied")
        self.calls.append(("stop", name))

    def start(self, name: str) -> None:
        self.calls.append(("start", name))


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def healthy_meminfo(tmp_path: Path) -> Path:
    f = tmp_path / "meminfo"
    f.write_text("MemAvailable: 83886080 kB\n")  # 80 GiB
    return f


def factory(meminfo: Path) -> Callable[[int], MemoryWatchdog]:
    def make(pgid: int) -> MemoryWatchdog:
        return MemoryWatchdog(pgid, floor_gb=18, poll_ms=20, grace_s=2, meminfo=meminfo)

    return make


def test_fifo_order_and_ollama_lifecycle(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    a = q.submit(py("print('a')"))
    b = q.submit(py("import sys; sys.exit(3)"))
    svc = FakeServices()
    q.worker(
        svc, uat_exists=lambda: True, once=True, watchdog_factory=factory(healthy_meminfo(tmp_path))
    )
    ja, jb = q.status(a), q.status(b)
    assert (ja.status, ja.exit_code) == (DONE, 0)
    assert (jb.status, jb.exit_code) == (FAILED, 3)
    assert ja.finished_at is not None and jb.started_at is not None
    assert ja.finished_at <= jb.started_at
    assert "a" in q.log_path(a).read_text()
    assert svc.calls == [("stop", "ollama"), ("start", "ollama")] * 2


def test_ollama_not_restarted_without_uat(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    q.submit(py("pass"))
    svc = FakeServices()
    q.worker(
        svc,
        uat_exists=lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert svc.calls == [("stop", "ollama")]


def test_job_refused_if_ollama_cannot_stop(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    marker = tmp_path / "ran"
    jid = q.submit(py(f"open({str(marker)!r}, 'w')"))
    q.worker(FakeServices(fail_stop=True), uat_exists=lambda: True, once=True)
    job = q.status(jid)
    assert job.status == FAILED and job.exit_code == 3 and "refused" in job.note
    assert not marker.exists()


def test_watchdog_kill_recorded(tmp_path: Path) -> None:
    low = tmp_path / "meminfo"
    low.write_text("MemAvailable: 1048576 kB\n")  # 1 GiB
    q = JobQueue(tmp_path)
    jid = q.submit(py("import time; time.sleep(60)"))
    q.worker(FakeServices(), uat_exists=lambda: False, once=True, watchdog_factory=factory(low))
    job = q.status(jid)
    assert job.killed_by_watchdog and job.status == FAILED
    assert job.exit_code != 0 and "watchdog" in job.note


def test_second_worker_is_refused(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    with q.worker_lock(), pytest.raises(RuntimeError):
        JobQueue(tmp_path).worker(FakeServices(), once=True)


def test_cancel_queued(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    a, b = q.submit(py("pass")), q.submit(py("pass"))
    assert q.cancel(a).status == CANCELLED
    assert q.status(b).status == QUEUED
    svc = FakeServices()
    q.worker(
        svc,
        uat_exists=lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert q.status(a).status == CANCELLED and q.status(b).status == DONE


def test_unknown_job_and_empty_command(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    with pytest.raises(KeyError):
        q.status("nope")
    with pytest.raises(ValueError):
        q.submit([])


def test_cli_submit_list_status_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CXV_CACHE_DIR", str(tmp_path))
    r = CliRunner()
    res = r.invoke(app, ["queue", "submit", "--", "python", "-c", "print(1)"])
    assert res.exit_code == 0
    job_id = res.output.strip()
    assert job_id in r.invoke(app, ["queue", "list"]).output
    assert "queued" in r.invoke(app, ["queue", "status", job_id]).output
    assert "cancelled" in r.invoke(app, ["queue", "cancel", job_id]).output
    assert r.invoke(app, ["queue", "status", "nope"]).exit_code == 1


def test_cache_dir_default_is_user_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("CXV_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cache_dir() == tmp_path / ".cache" / "cx-voice"
    monkeypatch.setenv("CXV_CACHE_DIR", "~/x")
    assert cache_dir() == tmp_path / "x"

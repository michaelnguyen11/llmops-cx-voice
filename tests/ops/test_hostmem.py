"""Host-memory preflight (R.11): refuse, allow, force, wait; read-only job detection."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cx_voice.common.env import Settings
from cx_voice.ops import hostmem
from cx_voice.ops.hostmem import HostMemRefused, preflight, running_job
from cx_voice.ops.queue import DONE, QUEUED, RUNNING, Job


def _job(status: str = RUNNING, job_id: str = "0001-job", pid: int | None = None) -> Job:
    return Job(job_id=job_id, command=["x"], status=status, pid=pid)


def _call(
    settings: Settings, avail: float, job: Job | None, *, force: bool = False, **kw: object
) -> list[str]:
    lines: list[str] = []
    preflight(
        "data build", 16.0, settings, force=force, queue_root=Path("/nowhere"),
        log=lines.append, read_available=lambda: avail, find_job=lambda _r: job, **kw,  # type: ignore[arg-type]
    )  # fmt: skip
    return lines


def test_allowed_when_it_fits_above_the_floor(settings: Settings) -> None:
    lines = _call(settings, 40.0, _job())  # 40 - 16 = 24 >= 18
    assert "fits" in lines[0]


def test_no_running_job_never_refuses_and_logs_numbers(settings: Settings) -> None:
    lines = _call(settings, 5.0, None)
    assert "5.0 GiB available" in lines[0] and "no queue job running" in lines[0]


def test_refused_names_job_numbers_and_flag(settings: Settings) -> None:
    with pytest.raises(HostMemRefused) as err:
        _call(settings, 30.0, _job(job_id="0042-sft"))  # 30 - 16 = 14 < 18
    msg = str(err.value)
    for part in ("0042-sft", "30.0 GiB", "16 GiB", "18 GiB", "--force-mem"):
        assert part in msg


def test_force_skips_the_refusal_and_says_so(settings: Settings) -> None:
    lines = _call(settings, 30.0, _job(), force=True)
    assert "--force-mem" in lines[0]


def _write(root: Path, job: Job) -> Path:
    d = root / "queue" / "jobs" / job.job_id
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps(job.__dict__))
    return d


def test_running_job_reads_job_files_without_creating_anything(tmp_path: Path) -> None:
    assert running_job(tmp_path) is None
    assert not (tmp_path / "queue").exists()  # read-only
    _write(tmp_path, _job(DONE, "0001-a"))
    _write(tmp_path, _job(QUEUED, "0002-b"))
    run = _write(tmp_path, _job(RUNNING, "0003-c", pid=os.getpid()))
    (run.parent / "0004-bad").mkdir()
    (run.parent / "0004-bad" / "job.json").write_text("{not json")
    found = running_job(tmp_path)
    assert found is not None and found.job_id == "0003-c"
    assert not (tmp_path / "queue" / "queue.lock").exists()  # no lock taken


def test_running_job_checks_proc_start_when_recorded(tmp_path: Path) -> None:
    job = _job(RUNNING, "0001-a", pid=4242)
    job.proc_start = "777"
    _write(tmp_path, job)
    assert running_job(tmp_path, start_ticks=lambda _p: "777") is not None
    assert running_job(tmp_path, start_ticks=lambda _p: "888") is None  # pid reused
    assert running_job(tmp_path, start_ticks=lambda _p: None) is None  # process gone


def test_running_job_without_proc_start_falls_back_to_liveness(tmp_path: Path) -> None:
    _write(tmp_path, _job(RUNNING, "0001-a", pid=os.getpid()))
    assert running_job(tmp_path) is not None
    _write(tmp_path, _job(RUNNING, "0002-b", pid=2**22 + 12345))  # no such process
    found = running_job(tmp_path)
    assert found is not None and found.job_id == "0001-a"


def test_running_job_without_pid_is_trusted_only_briefly(tmp_path: Path) -> None:
    job = _job(RUNNING, "0001-a")
    job.started_at = 1000.0
    _write(tmp_path, job)
    assert running_job(tmp_path, now=lambda: 1100.0) is not None  # 100 s: still starting
    assert running_job(tmp_path, now=lambda: 1121.0) is None  # past 120 s: stale
    old = _job(RUNNING, "0002-b")  # never started: judged by submitted_at
    old.submitted_at = 1000.0
    _write(tmp_path, old)
    assert running_job(tmp_path, now=lambda: 1121.0) is None


def test_budgets_are_positive_constants() -> None:
    assert hostmem.BUDGET_DATA_BUILD_GB == 16.0
    assert 0 < hostmem.BUDGET_EVAL_SELECT_GB <= hostmem.BUDGET_DATA_BUILD_GB
    assert 0 < hostmem.BUDGET_DRIFT_SCORE_GB <= hostmem.BUDGET_DATA_BUILD_GB

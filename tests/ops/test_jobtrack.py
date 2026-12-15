"""MLflow record of queue jobs: metrics, bounded calls, failure isolation, watchdog safety."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from pathlib import Path

import pytest
from fakes import FakeServe, write_meminfo

from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker, TrackingError
from cx_voice.ops import jobtrack, launcher
from cx_voice.ops import queue as queue_mod
from cx_voice.ops.jobtrack import GpuPoller, GpuUnavailable, JobSampler, cmd_kind
from cx_voice.ops.queue import (
    CANCELLED,
    DONE,
    FAILED,
    RUNNING,
    JobQueue,
    WorkerDeps,
    kill_job_containers,
)
from cx_voice.ops.watchdog import MemoryWatchdog

MakeDeps = Callable[..., WorkerDeps]
TIMEOUT_VAR = "MLFLOW_HTTP_REQUEST_TIMEOUT"


class FakeTracker:
    def __init__(self, fail: bool = False, delay_s: float = 0.0) -> None:
        self.fail = fail
        self.delay_s = delay_s
        self.created: list[tuple[str, str | None]] = []
        self.ended: list[tuple[str, str]] = []
        self.records: list[dict[str, object]] = []
        self.env_seen: list[str | None] = []  # the fast-timeout env during each call
        self.contexts: list[dict[str, str] | None] = []  # run context passed per created run

    def _enter(self) -> None:
        self.env_seen.append(os.environ.get(TIMEOUT_VAR))
        time.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("down")

    def create_gpu_job_run(
        self,
        job_id: str,
        parent_run_id: str | None = None,
        context: Mapping[str, str] | None = None,
    ) -> str:
        self._enter()
        self.created.append((job_id, parent_run_id))
        self.contexts.append(None if context is None else dict(context))
        return f"run-of-{job_id}"

    def log_job_record(
        self,
        run_id: str,
        params: Mapping[str, str],
        tags: Mapping[str, str],
        metrics: Mapping[str, float],
        series: list[jobtrack.SeriesPoint],
    ) -> None:
        self._enter()
        self.records.append(
            {"run": run_id, "params": dict(params), "tags": dict(tags),
             "metrics": dict(metrics), "series": list(series)}
        )  # fmt: skip

    def end_run(self, run_id: str, status: str) -> None:
        self._enter()
        self.ended.append((run_id, status))


def sh(script: str) -> list[str]:
    return ["sh", "-c", script]


def test_job_with_run_gets_params_metrics_and_tags(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    job = queue.submit(["true"], env={"MLFLOW_RUN_ID": "child1"})
    queue.worker(make_deps(tracker=tr), once=True)
    (rec,) = tr.records
    assert rec["run"] == "child1" and tr.created == []  # no extra run
    params, metrics, tags = rec["params"], rec["metrics"], rec["tags"]
    assert isinstance(params, dict) and isinstance(metrics, dict) and isinstance(tags, dict)
    assert set(params) == {"queue.submitted_at", "queue.image_digest", "queue.cmd_kind"}
    assert params["queue.cmd_kind"] == "true"
    assert {
        "queue.wait_s", "queue.run_s", "queue.exit_code", "host.mem_peak_used_gb",
        "host.mem_min_available_gb", "host.mem_used_gb_at_start", "host.mem_peak_delta_gb",
    } <= set(metrics)  # fmt: skip
    assert not any(k.startswith("mem.") for k in metrics)
    assert metrics["queue.exit_code"] == 0.0 and metrics["host.mem_min_available_gb"] == 100.0
    assert metrics["host.mem_used_gb_at_start"] == 28.0  # 128 total - 100 available
    assert metrics["host.mem_peak_delta_gb"] == 0.0
    assert tags["cxv.queue.status"] == DONE and tags["cxv.queue.job_id"] == job.job_id
    assert "cxv.watchdog" not in tags


def test_job_run_gets_the_submitters_context_not_the_workers(
    queue: JobQueue, make_deps: MakeDeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    tr = FakeTracker()
    job = queue.submit(sh("true"), env={"CXV_SESSION": "submitter", "CXV_TASK": "1.5"})
    monkeypatch.setenv("CXV_PR", "99")  # the worker's own env must not reach the job's run
    queue.worker(make_deps(tracker=tr), once=True)
    assert tr.created == [(job.job_id, None)]
    assert tr.contexts == [{"cxv.session": "submitter", "cxv.task": "1.5"}]


def test_job_without_run_gets_a_run_before_it_starts(
    queue: JobQueue, make_deps: MakeDeps, tmp_path: Path
) -> None:
    tr = FakeTracker()
    seen = tmp_path / "seen"
    # the run exists before the job runs: the job sees the creation already recorded
    job = queue.submit(sh(f"echo go > {seen}"), env={"CXV_PARENT_RUN_ID": "parent1"})
    queue.worker(make_deps(tracker=tr), once=True)
    assert tr.created == [(job.job_id, "parent1")]
    assert queue.status(job.job_id).track_run_id == f"run-of-{job.job_id}"
    assert tr.records[0]["run"] == f"run-of-{job.job_id}"
    assert tr.ended == [(f"run-of-{job.job_id}", "FINISHED")]


def test_failed_job_without_run_ends_its_run_failed(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    job = queue.submit(sh("exit 2"))
    queue.worker(make_deps(tracker=tr), once=True)
    assert tr.ended == [(f"run-of-{job.job_id}", "FAILED")]


def test_watchdog_kill_sets_tag(queue: JobQueue, make_deps: MakeDeps, meminfo: Path) -> None:
    tr = FakeTracker()
    write_meminfo(meminfo, 2.0)
    queue.submit(sh("sleep 30"), env={"MLFLOW_RUN_ID": "r"})
    queue.worker(make_deps(tracker=tr), once=True)
    tags = tr.records[0]["tags"]
    assert isinstance(tags, dict)
    assert tags["cxv.queue.status"] == FAILED and tags["cxv.watchdog"] == "killed"


def test_cancelled_job_ends_its_own_run_killed(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    killed: list[str] = []

    def cancel_when_running(job_id: str) -> None:
        for _ in range(200):
            if queue.status(job_id).status == RUNNING:
                break
            time.sleep(0.05)
        time.sleep(0.2)
        queue.cancel(job_id)

    def run_and_cancel(env: dict[str, str]) -> str:
        job = queue.submit(sh("sleep 30"), env=env)
        t = threading.Thread(target=cancel_when_running, args=(job.job_id,))
        t.start()
        queue.worker(make_deps(tracker=tr, kill_run=killed.append), once=True)
        t.join()
        assert queue.status(job.job_id).status == CANCELLED
        return job.job_id

    own = run_and_cancel({})
    run_and_cancel({"MLFLOW_RUN_ID": "child"})
    assert tr.ended == [(f"run-of-{own}", "KILLED")]
    assert killed == ["child"]  # a child run is ended KILLED, not FAILED


def test_tracking_error_does_not_fail_the_job(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(["true"], env={"MLFLOW_RUN_ID": "r"})
    assert queue.worker(make_deps(tracker=FakeTracker(fail=True)), once=True) == 0
    done = queue.status(job.job_id)
    assert done.status == DONE and "mlflow job record skipped" in done.note
    job2 = queue.submit(["true"])  # run creation fails too
    queue.worker(make_deps(tracker=FakeTracker(fail=True)), once=True)
    assert queue.status(job2.job_id).status == DONE


def test_every_tracking_call_runs_under_the_fast_env(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    failed: list[str | None] = []

    def fail_run(_: str) -> None:
        failed.append(os.environ.get(TIMEOUT_VAR))

    queue.submit(["true"])  # create + log + end
    queue.submit(sh("exit 1"), env={"MLFLOW_RUN_ID": "c"})  # log + fail_run
    os.environ.pop(TIMEOUT_VAR, None)
    queue.worker(make_deps(tracker=tr, fail_run=fail_run), once=True)
    assert len(tr.env_seen) == 4 and set(tr.env_seen) == {"10"}
    assert failed == ["10"]
    assert os.environ.get(TIMEOUT_VAR) is None  # restored


def test_slow_tracking_server_cannot_stall_the_worker(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(["true"])
    start = time.monotonic()
    queue.worker(make_deps(tracker=FakeTracker(delay_s=5.0), track_deadline_s=0.2), once=True)
    assert time.monotonic() - start < 3.0  # open, record: 0.2 s each, not 5 s
    assert queue.status(job.job_id).status == DONE


def test_memory_series_and_gpu_series_are_sampled(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    queue.submit(sh("sleep 0.6"), env={"MLFLOW_RUN_ID": "r"})
    queue.worker(make_deps(tracker=tr, sample_interval_s=0.1, gpu_probe=lambda: 42.0), once=True)
    series = tr.records[0]["series"]
    assert isinstance(series, list)
    used = [p for p in series if p[0] == "host.mem_used_gb"]
    assert len(used) >= 2
    assert [p[1] for p in used] == sorted(p[1] for p in used)  # step = elapsed seconds
    assert used[0][2] == 28.0
    assert any(p[0] == "gpu.util_pct" and p[2] == 42.0 for p in series)


def test_hung_gpu_probe_does_not_delay_a_breach_kill(meminfo: Path) -> None:
    release = threading.Event()

    def hung() -> float | None:
        release.wait(10)  # nvidia-smi stuck in the driver
        return 1.0

    poller = GpuPoller(hung, interval_s=0.01)
    sampler = JobSampler(interval_s=0.0, gpu=poller)
    dog = MemoryWatchdog(1 << 30, floor_gb=10.0, meminfo=meminfo, poll_ms=20, on_sample=sampler)
    poller.start()
    dog.start()
    time.sleep(0.15)  # sampling is running and the probe is stuck
    t0 = time.monotonic()
    write_meminfo(meminfo, 2.0)
    while not dog.triggered and time.monotonic() - t0 < 3.0:
        time.sleep(0.005)
    delay = time.monotonic() - t0
    t1 = time.monotonic()
    dog.stop()
    poller.stop()
    release.set()
    assert dog.triggered and delay < 0.5
    assert time.monotonic() - t1 < 2.0  # stopping does not wait for the hung probe


def test_hung_gpu_probe_does_not_stall_a_job(queue: JobQueue, make_deps: MakeDeps) -> None:
    release = threading.Event()
    job = queue.submit(sh("sleep 0.3"))
    start = time.monotonic()
    queue.worker(
        make_deps(gpu_probe=lambda: release.wait(10) or None, sample_interval_s=0.05), once=True
    )
    release.set()
    assert time.monotonic() - start < 4.0
    assert queue.status(job.job_id).status == DONE


def test_failing_on_sample_does_not_stop_a_later_breach(meminfo: Path) -> None:
    calls = [0]

    def boom(_: MemoryWatchdog) -> None:
        calls[0] += 1
        if calls[0] == 3:
            write_meminfo(meminfo, 2.0)  # memory collapses after a few failing samples
        raise RuntimeError("x")

    dog = MemoryWatchdog(1 << 30, floor_gb=10.0, meminfo=meminfo, poll_ms=10, on_sample=boom)
    dog.start()
    deadline = time.monotonic() + 3.0
    while not dog.triggered and time.monotonic() < deadline:
        time.sleep(0.01)
    dog.stop()
    assert calls[0] >= 3 and dog.triggered


def test_sampler_skips_failed_reads_and_throttles(meminfo: Path) -> None:
    now = [0.0]
    sampler = JobSampler(interval_s=5.0, clock=lambda: now[0])
    dog = MemoryWatchdog(1, floor_gb=1.0, meminfo=meminfo)
    dog.check_once()
    dog.read_failures = 1  # last read failed: values are stale
    sampler(dog)
    assert sampler.flat() == []
    dog.read_failures = 0
    for t in (0.0, 1.0, 4.9, 5.0, 10.0):
        now[0] = t
        sampler(dog)
    assert [p[1] for p in sampler.flat()] == [0, 5, 10]


def test_series_are_downsampled_not_truncated(
    meminfo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobtrack, "MAX_POINTS", 8)
    now = [0.0]
    sampler = JobSampler(interval_s=0.0, clock=lambda: now[0])
    dog = MemoryWatchdog(1, floor_gb=1.0, meminfo=meminfo)
    dog.check_once()
    for t in range(100):
        now[0] = float(t)
        sampler(dog)
    steps = [p[1] for p in sampler.flat()]
    assert len(steps) < 8 and steps[0] == 0 and steps[-1] >= 90  # the tail is still covered


def test_gpu_poller_stops_only_on_unavailable() -> None:
    answers: list[object] = [None, RuntimeError("x"), 5.0, GpuUnavailable("[N/A]"), 9.0]
    calls = [0]

    def probe() -> float | None:
        item = answers[calls[0]]
        calls[0] += 1
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[return-value]

    poller = GpuPoller(probe, interval_s=0.01)
    poller.start()
    deadline = time.monotonic() + 3.0
    while not poller.unavailable and time.monotonic() < deadline:
        time.sleep(0.01)
    poller.stop()
    assert poller.unavailable and calls[0] == 4  # timeouts and errors did not disable it


def test_reconcile_closes_runs_of_a_dead_worker(queue: JobQueue, make_deps: MakeDeps) -> None:
    ended: list[str] = []
    a = queue.submit(["true"])
    b = queue.submit(["true"], env={"MLFLOW_RUN_ID": "child"})
    for job in (a, b):
        job.status = RUNNING  # as left by a crashed worker
        if job is a:
            job.track_run_id = "queue-run"
        queue._save(job)
    queue.reconcile(make_deps(fail_run=ended.append))
    assert sorted(ended) == ["child", "queue-run"]
    assert queue.status(a.job_id).status == FAILED


def test_cmd_kind() -> None:
    assert cmd_kind(["swift", "sft", "c.yaml"]) == "swift sft"
    assert cmd_kind(["/usr/bin/sh", "-c", "x"]) == "sh"
    assert cmd_kind([]) == ""


@pytest.fixture
def local_tracker(settings: Settings, tmp_path: Path) -> Tracker:
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    return Tracker(settings.model_copy(update={"mlflow_tracking_uri": uri}), str(tmp_path / "a"))


def test_tracker_logs_to_local_store_in_batches(local_tracker: Tracker) -> None:
    tracker = local_tracker
    parent = tracker.create_gpu_job_run("parent")
    run_id = tracker.create_gpu_job_run("job1", parent)
    series = [("host.mem_used_gb", s, float(s), 1_000 + s) for s in range(1500)]  # 2 requests
    tracker.log_job_record(
        run_id, {"queue.cmd_kind": "x"}, {"cxv.watchdog": "killed"}, {"queue.wait_s": 1.5}, series
    )
    run = tracker.client.get_run(run_id)
    assert run.data.params["queue.cmd_kind"] == "x"
    tags = run.data.tags
    assert tags["cxv.kind"] == "gpu_job" and tags["cxv.watchdog"] == "killed"
    assert tags["cxv.queue.job_id"] == "job1" and tags["mlflow.parentRunId"] == parent
    assert run.data.metrics["queue.wait_s"] == 1.5
    hist = tracker.client.get_metric_history(run_id, "host.mem_used_gb")
    assert len(hist) == 1500 and max(m.step for m in hist) == 1499
    assert sorted(m.timestamp for m in hist) == [1_000 + s for s in range(1500)]  # sample times
    tracker.end_run(run_id, "KILLED")
    assert tracker.client.get_run(run_id).info.status == "KILLED"


def test_conflicting_param_on_a_reused_run_keeps_the_metrics(local_tracker: Tracker) -> None:
    tracker = local_tracker
    run_id = tracker.create_gpu_job_run("job2")
    tracker.log_params(run_id, {"queue.cmd_kind": "old"})
    with pytest.raises(Exception):  # noqa: B017, PT011 - MLflow rejects the changed param
        tracker.log_job_record(
            run_id,
            {"queue.cmd_kind": "new"},
            {"cxv.queue.status": "done"},
            {"queue.run_s": 3.0},
            [],
        )
    run = tracker.client.get_run(run_id)
    assert run.data.metrics["queue.run_s"] == 3.0 and run.data.tags["cxv.queue.status"] == "done"


def test_uat_lookup_is_bounded(queue: JobQueue, make_deps: MakeDeps, serve: object) -> None:
    job = queue.submit(["true"])

    def slow_uat() -> bool:
        time.sleep(5)
        return True

    deps = make_deps(track_deadline_s=0.2)
    deps.uat_exists = slow_uat
    start = time.monotonic()
    queue.worker(deps, once=True)
    assert time.monotonic() - start < 3.0
    assert "cannot check alias uat" in queue.status(job.job_id).note


def test_only_one_tracking_call_at_a_time() -> None:
    release = threading.Event()
    with pytest.raises(TimeoutError):
        jobtrack.run_bounded(lambda: release.wait(10), 0.1)  # abandoned, still alive
    with pytest.raises(jobtrack.TrackingBusy):
        jobtrack.run_bounded(lambda: 1, 1.0)
    release.set()
    deadline = time.monotonic() + 3.0
    while jobtrack._inflight is not None and jobtrack._inflight.is_alive():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert jobtrack.run_bounded(lambda: 7, 1.0) == 7


def test_done_job_child_run_is_finished_and_queued_cancel_is_killed(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    finished: list[str] = []
    killed: list[str] = []
    queue.submit(["true"], env={"MLFLOW_RUN_ID": "ok"})
    queued = queue.submit(["true"], env={"MLFLOW_RUN_ID": "never-ran"})
    queue.cancel(queued.job_id)  # cancelled while queued: closed at the next reconcile
    queue.worker(make_deps(finish_run=finished.append, kill_run=killed.append), once=True)
    assert finished == ["ok"] and killed == ["never-ran"]
    assert all(j.run_closed for j in queue.list())


def test_reconcile_closes_a_run_left_open_by_a_crash_once(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    ended: list[str] = []
    job = queue.submit(["true"])
    job.status, job.track_run_id = DONE, "queue-run"  # crashed between finalize and push
    queue._save(job)
    deps = make_deps(finish_run=ended.append)
    queue.reconcile(deps)
    queue.reconcile(deps)
    assert ended == ["queue-run"]  # run_closed stops the repeat


def test_reconcile_stops_after_the_first_failing_close(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    calls: list[str] = []

    def down(run_id: str) -> None:
        calls.append(run_id)
        raise TimeoutError("down")

    for n in range(3):
        job = queue.submit(["true"], env={"MLFLOW_RUN_ID": f"r{n}"})
        job.status = FAILED
        queue._save(job)
    queue.reconcile(make_deps(fail_run=down))
    assert len(calls) == 1


def _fake_smi(tmp_path: Path, body: str) -> Path:
    d = tmp_path / "smibin"
    d.mkdir()
    exe = d / "nvidia-smi"
    exe.write_text(f"#!/bin/sh\n{body}\n")
    exe.chmod(0o755)
    return d


def test_nvidia_smi_reads_utilisation_without_mlflow_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "env.txt"
    d = _fake_smi(tmp_path, f"env > {out}\necho 37")
    monkeypatch.setenv("PATH", f"{d}:{os.environ['PATH']}")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "s3cret")
    assert jobtrack.nvidia_smi_util() == 37.0
    assert "MLFLOW_TRACKING" not in out.read_text() and "s3cret" not in out.read_text()


def test_nvidia_smi_na_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", f"{_fake_smi(tmp_path, 'echo [N/A]')}:{os.environ['PATH']}")
    with pytest.raises(GpuUnavailable):
        jobtrack.nvidia_smi_util()


def test_nvidia_smi_missing_is_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GpuUnavailable):
        jobtrack.nvidia_smi_util()


def test_nvidia_smi_timeout_is_a_miss_and_is_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", f"{_fake_smi(tmp_path, 'exec sleep 30')}:{os.environ['PATH']}")
    start = time.monotonic()
    assert jobtrack.nvidia_smi_util(timeout_s=0.2) is None
    assert time.monotonic() - start < 2.0


def test_no_new_probe_while_the_previous_child_lives(monkeypatch: pytest.MonkeyPatch) -> None:
    class Alive:
        def poll(self) -> None:
            return None

    def no_spawn(*a: object, **k: object) -> None:
        raise AssertionError("spawned while the previous child is alive")

    monkeypatch.setattr(jobtrack, "_child", Alive())
    monkeypatch.setattr(jobtrack.subprocess, "Popen", no_spawn)
    assert jobtrack.nvidia_smi_util() is None


class FlakyEnv(MutableMapping[str, str]):
    """An environ whose iteration raises ``KeyError`` ``fails`` times (a racing writer)."""

    def __init__(self, data: dict[str, str], fails: int) -> None:
        self.data, self.fails = data, fails

    def __iter__(self) -> Iterator[str]:
        if self.fails > 0:
            self.fails -= 1
            raise KeyError("MLFLOW_TRACKING_PASSWORD")
        return iter(dict(self.data))

    def __getitem__(self, key: str) -> str:
        return self.data[key]

    def __setitem__(self, key: str, value: str) -> None:
        self.data[key] = value

    def __delitem__(self, key: str) -> None:
        del self.data[key]

    def __len__(self) -> int:
        return len(self.data)


ENV = {"PATH": "/bin", "HOME": "/h", "MLFLOW_TRACKING_PASSWORD": "s3cret", "OTHER": "x"}


def test_clean_env_retries_a_racing_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "environ", FlakyEnv(dict(ENV), fails=2))
    assert launcher.clean_env() == {"PATH": "/bin", "HOME": "/h", "OTHER": "x"}


def test_clean_env_falls_back_to_the_allowlist_never_the_full_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "environ", FlakyEnv(dict(ENV), fails=99))
    assert launcher.clean_env() == {"PATH": "/bin", "HOME": "/h"}


def _recording_runner(calls: list[tuple[list[str], dict[str, str]]]) -> Callable[..., object]:
    def run(argv: list[str], **kw: dict[str, str]) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kw["env"]))
        return subprocess.CompletedProcess(argv, 0, stdout="abc123\n" if "ps" in argv else "")

    return run


def test_kill_still_happens_when_the_environment_races(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setattr(os, "environ", FlakyEnv(dict(ENV), fails=1))
    ids = kill_job_containers(["docker"], "j1", _recording_runner(calls))
    assert ids == ["abc123"] and any("kill" in argv for argv, _ in calls)
    assert all("MLFLOW_TRACKING_PASSWORD" not in env for _, env in calls)


def test_kill_job_containers_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> dict[str, str]:
        raise KeyError("MLFLOW_X")

    monkeypatch.setattr(queue_mod, "clean_env", boom)
    assert kill_job_containers(["docker"], "j1", _recording_runner([])) == []


def test_deleted_run_counts_as_closed(local_tracker: Tracker) -> None:
    assert local_tracker.kill_run_if_running("does-not-exist") is False
    run_id = local_tracker.create_gpu_job_run("gone")
    local_tracker.client.delete_run(run_id)
    assert local_tracker.fail_run_if_running(run_id) is False


def test_sampler_records_wall_time_per_point_and_container_series(meminfo: Path) -> None:
    now, wall = [0.0], [1_700_000_000.0]
    ctr = GpuPoller(lambda: 3.5, interval_s=60.0, name="t")
    ctr.latest = 3.5
    sampler = JobSampler(interval_s=5.0, container=ctr, clock=lambda: now[0], wall=lambda: wall[0])
    dog = MemoryWatchdog(1, floor_gb=1.0, meminfo=meminfo)
    dog.check_once()
    for t in (0.0, 5.0, 10.0):
        now[0], wall[0] = t, 1_700_000_000.0 + t + 0.25
        sampler(dog)
    pts = sampler.flat()
    used = [p for p in pts if p[0] == "host.mem_used_gb"]
    assert [p[3] for p in used] == [1_700_000_000_250, 1_700_000_005_250, 1_700_000_010_250]
    assert [p[1] for p in used] == [0, 5, 10]
    assert [p[2] for p in pts if p[0] == "job.container_cpu_mem_gb"] == [3.5, 3.5, 3.5]


def test_downsampling_keeps_each_points_own_time(
    meminfo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobtrack, "MAX_POINTS", 8)
    now = [0.0]
    sampler = JobSampler(interval_s=0.0, clock=lambda: now[0], wall=lambda: 1000.0 + now[0])
    dog = MemoryWatchdog(1, floor_gb=1.0, meminfo=meminfo)
    dog.check_once()
    for t in range(100):
        now[0] = float(t)
        sampler(dog)
    pts = sampler.flat()
    assert pts and all(p[3] == (1000 + p[1]) * 1000 for p in pts)


def test_push_passes_sample_times_to_the_tracker(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    queue.submit(sh("sleep 0.4"))
    queue.worker(make_deps(tracker=tr, sample_interval_s=0.05), once=True)
    (rec,) = tr.records
    series = rec["series"]
    assert isinstance(series, list) and len(series) >= 2
    stamps = [p[3] for p in series if p[0] == "host.mem_used_gb"]
    assert len(set(stamps)) == len(stamps) and stamps == sorted(stamps)  # real times, not one
    assert abs(stamps[-1] / 1000 - time.time()) < 60


class FakeRun:
    def __init__(self, *outputs: object) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        out = self.outputs.pop(0) if self.outputs else ""
        if isinstance(out, Exception):
            raise out
        return subprocess.CompletedProcess(argv, 0, stdout=str(out), stderr="")


def _cgroup(root: Path, cid: str, nbytes: int) -> Path:
    path = root / "system.slice" / f"docker-{cid}.scope" / "memory.current"
    path.parent.mkdir(parents=True)
    path.write_text(f"{nbytes}\n")
    return path


def test_container_probe_reads_cgroup_and_resolves_the_container_once(tmp_path: Path) -> None:
    _cgroup(tmp_path, "abc123", 6 * 1024**3)
    run = FakeRun("abc123\n")
    probe = jobtrack.ContainerMemProbe(["docker"], "job1", run, tmp_path)
    assert probe() == 6.0
    assert probe() == 6.0
    assert len(run.calls) == 1 and "label=cxv.job=job1" in run.calls[0]  # ps only once


def test_container_probe_falls_back_to_docker_stats(tmp_path: Path) -> None:
    run = FakeRun("abc123\n", "12.5GiB / 20GiB\n", "13GiB / 20GiB\n")
    now = [0.0]
    probe = jobtrack.ContainerMemProbe(["docker"], "job1", run, tmp_path, clock=lambda: now[0])
    assert probe() == 12.5  # no cgroup file: docker stats
    assert run.calls[1][:3] == ["docker", "stats", "--no-stream"]
    for t in (5.0, 30.0, 59.0):  # polled every 5 s, but stats runs at most once a minute
        now[0] = t
        assert probe() is None
    assert len(run.calls) == 2  # no further docker call, not even ps
    now[0] = 61.0
    assert probe() == 13.0 and len(run.calls) == 3


def test_container_probe_keeps_cgroup_mode_after_a_good_read(tmp_path: Path) -> None:
    path = _cgroup(tmp_path, "abc123", 6 * 1024**3)
    run = FakeRun("abc123\n", OSError(), "abc123\n")
    probe = jobtrack.ContainerMemProbe(["docker"], "job1", run, tmp_path)
    assert probe() == 6.0
    path.unlink()  # the container exits: its scope goes away
    assert probe() is None  # one stats attempt, which fails
    path.write_text(str(3 * 1024**3))
    assert probe() == 3.0  # still reads the cgroup: the miss did not switch to stats mode


def test_container_probe_tolerates_failures(tmp_path: Path) -> None:
    run = FakeRun(
        subprocess.TimeoutExpired("docker", 5), "", "abc\n", "garbage", "abc\n", OSError()
    )
    probe = jobtrack.ContainerMemProbe(["docker"], "job1", run, tmp_path)
    assert probe() is None  # docker timed out
    assert probe() is None  # no container yet
    assert probe() is None  # stats unparseable: container forgotten
    assert probe() is None  # stats failed


def test_container_poller_tracks_latest_and_peak() -> None:
    values = iter([1.0, 4.0, None, 2.0])
    poller = GpuPoller(lambda: next(values, None), interval_s=0.01, name="t")
    poller.start()
    deadline = time.monotonic() + 2.0
    while poller.peak != 4.0 and time.monotonic() < deadline:
        time.sleep(0.01)
    poller.stop()
    assert poller.peak == 4.0


def test_job_container_probe_failure_does_not_break_a_job(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    job = queue.submit(sh("sleep 0.2"))
    queue.worker(make_deps(sample_interval_s=0.05), once=True)  # no image: no container probe
    assert queue.status(job.job_id).status == DONE
    assert queue.status(job.job_id).peak_container_cpu_gb is None


def test_parse_gpu_mem_sums_compute_processes_in_gib() -> None:
    assert jobtrack.parse_gpu_mem_gb("3531863, 40551\n") == round(40551 / 1024, 3)
    assert jobtrack.parse_gpu_mem_gb("1, 1024\n2, 2048\n") == 3.0
    assert jobtrack.parse_gpu_mem_gb("") == 0.0  # no compute process
    assert jobtrack.parse_gpu_mem_gb("1, [N/A]\n") is None
    assert jobtrack.parse_gpu_mem_gb("garbage") is None


def test_gpu_mem_probe_is_best_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_binary(*a: object, **k: object) -> object:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "Popen", no_binary)
    assert jobtrack.nvidia_smi_gpu_mem_gb() is None


def test_sampler_records_gpu_mem_series(meminfo: Path) -> None:
    gmem = GpuPoller(lambda: 40.0, interval_s=60.0, name="t")
    gmem.latest = 40.0
    sampler = JobSampler(interval_s=0.0, gpu_mem=gmem, clock=lambda: 0.0)
    dog = MemoryWatchdog(1, floor_gb=1.0, meminfo=meminfo)
    dog.check_once()
    sampler(dog)
    assert [p[2] for p in sampler.flat() if p[0] == "job.gpu_mem_gb"] == [40.0]


def test_job_records_gpu_mem_peak_and_series(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    queue.submit(sh("sleep 0.4"))
    queue.worker(
        make_deps(tracker=tr, sample_interval_s=0.05, gpu_mem_probe=lambda: 46.0), once=True
    )
    (rec,) = tr.records
    assert isinstance(rec["metrics"], dict) and rec["metrics"]["job.gpu_mem_peak_gb"] == 46.0
    assert isinstance(rec["series"], list)
    assert any(p[0] == "job.gpu_mem_gb" and p[2] == 46.0 for p in rec["series"])


@pytest.mark.parametrize("mode", ["raise", "hang"])
def test_image_job_survives_a_broken_container_probe(
    queue: JobQueue, make_deps: MakeDeps, docker_dir: Path, mode: str
) -> None:
    (docker_dir / "containers").write_text("leftover1\n")
    release = threading.Event()

    def runner(argv: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
        if "--no-trunc" in argv:  # only the container probe asks for full ids
            if mode == "raise":
                raise OSError("docker is sick")
            release.wait(10)
        return subprocess.run(argv, **kw)  # type: ignore[call-overload,no-any-return]

    job = queue.submit(["swift", "sft", "x.yaml"], image="swift")
    start = time.monotonic()
    queue.worker(make_deps(runner=runner, sample_interval_s=0.05), once=True)
    elapsed = time.monotonic() - start
    release.set()
    assert queue.status(job.job_id).status == DONE
    assert "leftover1" in (docker_dir / "kills").read_text()  # the cleanup kill still ran
    assert elapsed < 5.0  # stop() waited at most join_s for the stuck poller thread


# --- R.7: train parent and queued-cancel runs are closed by the worker ---
TRAIN_ENV = {"MLFLOW_RUN_ID": "child", "CXV_PARENT_RUN_ID": "par", "CXV_TRAIN_PARENT_RUN_ID": "par"}


class Ended:
    def __init__(self) -> None:
        self.finished: list[str] = []
        self.failed: list[str] = []
        self.killed: list[str] = []

    def deps(self, make_deps: MakeDeps) -> WorkerDeps:
        return make_deps(
            finish_run=self.finished.append,
            fail_run=self.failed.append,
            kill_run=self.killed.append,
        )


def test_failed_train_job_ends_child_and_marked_parent_failed(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    ended = Ended()
    job = queue.submit(sh("exit 2"), env=TRAIN_ENV)
    queue.run_next(ended.deps(make_deps))
    assert queue.status(job.job_id).status == FAILED
    assert sorted(ended.failed) == ["child", "par"] and not ended.killed and not ended.finished
    assert queue.status(job.job_id).run_closed


def test_cancelled_running_train_job_ends_parent_killed(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    ended = Ended()
    job = queue.submit(sh("sleep 30"), env=TRAIN_ENV)
    thread = threading.Thread(target=lambda: queue.run_next(ended.deps(make_deps)))
    thread.start()
    for _ in range(100):
        if queue.status(job.job_id).pid:
            break
        time.sleep(0.05)
    queue.cancel(job.job_id)
    thread.join(timeout=15)
    assert queue.status(job.job_id).status == CANCELLED
    assert sorted(ended.killed) == ["child", "par"] and not ended.failed


def test_done_train_job_leaves_the_parent_open(queue: JobQueue, make_deps: MakeDeps) -> None:
    ended = Ended()
    job = queue.submit(["true"], env=TRAIN_ENV)
    queue.run_next(ended.deps(make_deps))
    assert queue.status(job.job_id).status == DONE
    assert ended.finished == ["child"] and not ended.failed and not ended.killed
    queue.reconcile(ended.deps(make_deps))
    assert ended.finished == ["child"]  # nor does reconcile end it


def test_unmarked_parent_run_id_is_never_closed(queue: JobQueue, make_deps: MakeDeps) -> None:
    """generate/drift nest under an eval run they own: CXV_PARENT_RUN_ID alone is not closed."""
    ended = Ended()
    job = queue.submit(sh("exit 2"), env={"MLFLOW_RUN_ID": "child", "CXV_PARENT_RUN_ID": "eval"})
    queue.run_next(ended.deps(make_deps))
    assert queue.status(job.job_id).status == FAILED
    assert ended.failed == ["child"]


def test_marker_does_not_reach_the_job_environment(settings: Settings) -> None:
    env = launcher.job_env(settings, {"PATH": "/usr/bin"}, "j1", TRAIN_ENV)
    assert env["CXV_PARENT_RUN_ID"] == "par" and "CXV_TRAIN_PARENT_RUN_ID" not in env


def test_reconcile_closes_the_parent_of_a_dead_worker(queue: JobQueue, make_deps: MakeDeps) -> None:
    ended = Ended()
    job = queue.submit(["true"], env=TRAIN_ENV)
    job.status = RUNNING
    queue._save(job)
    queue.reconcile(ended.deps(make_deps))
    assert sorted(ended.failed) == ["child", "par"]


def test_queued_cancel_is_closed_by_the_running_worker_loop(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    ended = Ended()
    deps = ended.deps(make_deps)
    queue.worker(deps, once=True)  # empty queue: the loop has started and returned
    queued = queue.submit(["true"], env=TRAIN_ENV)
    queue.cancel(queued.job_id)
    queue._close_finished(deps)  # what the next loop iteration does, no worker restart
    assert sorted(ended.killed) == ["child", "par"]
    assert queue.status(queued.job_id).run_closed
    queue._close_finished(deps)
    assert len(ended.killed) == 2  # closed once


def test_mlflow_down_is_noted_once_and_not_retried_every_poll(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    calls: list[str] = []

    def down(run_id: str) -> None:
        calls.append(run_id)
        raise TimeoutError("down")

    for n in range(3):
        queue.cancel(queue.submit(["true"], env={"MLFLOW_RUN_ID": f"r{n}"}).job_id)
    deps = make_deps(kill_run=down)
    for _ in range(5):
        queue._close_finished(deps)
    assert len(calls) == 1  # one deadline, then the retry window
    assert all(not j.run_closed for j in queue.list())
    notes = [j.note for j in queue.list() if "not closed" in j.note]
    assert len(notes) == 1
    queue._close_retry_at = 0.0
    queue._close_finished(deps)
    assert calls == ["r0", "r1"]  # the next scan resumes after r0 (round-robin)
    queue._close_retry_at = 0.0
    queue._close_finished(deps)
    assert calls[2:] == ["r2"]
    queue._close_retry_at = 0.0
    queue._close_finished(deps)
    assert calls[3:] == ["r0"]  # r0 again: still one note per job, no growth
    assert [j.note.count("not closed") for j in queue.list()] == [1, 1, 1]


def test_worker_loop_closes_a_job_cancelled_while_another_runs(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    """reconcile() has already run when the cancel happens: only the loop can close it."""
    ended = Ended()
    first = queue.submit(["true"])
    second = queue.submit(["true"], env=TRAIN_ENV)
    stop = serve.stop

    def stop_and_cancel() -> None:
        stop()
        queue.cancel(second.job_id)

    serve.stop = stop_and_cancel  # type: ignore[method-assign]
    queue.worker(ended.deps(make_deps), once=True)
    assert queue.status(first.job_id).status == DONE
    assert queue.status(second.job_id).status == CANCELLED
    assert sorted(ended.killed) == ["child", "par"]
    assert queue.status(second.job_id).run_closed


def test_failed_reconcile_close_starts_the_retry_window(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    calls: list[str] = []

    def down(run_id: str) -> None:
        calls.append(run_id)
        raise TimeoutError

    queue.cancel(queue.submit(["true"], env={"MLFLOW_RUN_ID": "a"}).job_id)
    deps = make_deps(kill_run=down)
    queue.worker(deps, once=True)  # reconcile fails, then the loop must not retry at once
    assert calls == ["a"]


def test_failed_close_after_a_job_starts_the_retry_window(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    calls: list[str] = []

    def down(run_id: str) -> None:
        calls.append(run_id)
        raise TimeoutError

    queue.submit(sh("exit 1"), env={"MLFLOW_RUN_ID": "a"})
    queue.submit(sh("exit 1"), env={"MLFLOW_RUN_ID": "b"})
    queue.worker(make_deps(fail_run=down), once=True)
    assert calls == ["a", "b"]  # one close per job at its end, never a poll retry


def test_a_job_that_always_fails_to_close_does_not_block_newer_jobs(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    ended = Ended()

    def bad(run_id: str) -> None:
        if run_id == "bad":
            raise ValueError("run deleted")
        ended.killed.append(run_id)

    for rid in ("bad", "good"):
        queue.cancel(queue.submit(["true"], env={"MLFLOW_RUN_ID": rid}).job_id)
    queue._close_finished(make_deps(kill_run=bad))
    jobs = {j.env["MLFLOW_RUN_ID"]: j for j in queue.list()}
    assert ended.killed == ["good"] and jobs["good"].run_closed
    assert not jobs["bad"].run_closed and "not closed (ValueError)" in jobs["bad"].note


def test_busy_tracking_stops_the_scan(queue: JobQueue, make_deps: MakeDeps) -> None:
    calls: list[str] = []

    def busy(run_id: str) -> None:
        calls.append(run_id)
        raise jobtrack.TrackingBusy("busy")

    for n in range(2):
        queue.cancel(queue.submit(["true"], env={"MLFLOW_RUN_ID": f"r{n}"}).job_id)
    queue._close_finished(make_deps(kill_run=busy))
    assert len(calls) == 1


def test_not_closed_note_is_cleared_once_a_retry_succeeds(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    fail = [True]
    killed: list[str] = []

    def kill(run_id: str) -> None:
        if fail[0]:
            raise TimeoutError
        killed.append(run_id)

    job = queue.submit(["true"], env={"MLFLOW_RUN_ID": "a"})
    queue.cancel(job.job_id)
    deps = make_deps(kill_run=kill)
    queue._close_finished(deps)
    assert "not closed" in queue.status(job.job_id).note
    fail[0] = False
    queue._close_retry_at = 0.0
    queue._close_finished(deps)
    done = queue.status(job.job_id)
    assert killed == ["a"] and done.run_closed and "not closed" not in done.note


def test_scan_stops_after_the_time_budget_and_resumes_round_robin(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    """Slow tracking errors (a hung server) end the scan through the budget, not early."""
    now = [1000.0]
    calls: list[str] = []

    def hung(run_id: str) -> None:
        calls.append(run_id)
        now[0] += 4.0  # each failing call "takes" 4 s on the injected clock
        raise TrackingError("timed out")

    queue._clock = lambda: now[0]
    for n in range(5):
        queue.cancel(queue.submit(["true"], env={"MLFLOW_RUN_ID": f"r{n}"}).job_id)
    deps = make_deps(kill_run=hung, track_deadline_s=10.0)
    queue._close_finished(deps)
    assert calls == ["r0", "r1", "r2"]  # 12 s used >= 10 s budget
    now[0] += queue_mod.CLOSE_RETRY_S
    queue._close_finished(deps)
    assert calls[3:] == ["r3", "r4", "r0"]  # resumes after r2, wraps round


def test_fast_tracking_errors_do_not_stop_the_scan(queue: JobQueue, make_deps: MakeDeps) -> None:
    """Connection refused or a server-side refusal fails at once: every job is tried."""
    calls: list[str] = []

    def refused(run_id: str) -> None:
        calls.append(run_id)
        raise TrackingError("refused")

    for n in range(4):
        queue.cancel(queue.submit(["true"], env={"MLFLOW_RUN_ID": f"r{n}"}).job_id)
    queue._close_finished(make_deps(kill_run=refused))
    assert calls == ["r0", "r1", "r2", "r3"]


def test_a_job_mlflow_always_refuses_never_blocks_a_newer_one(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    killed: list[str] = []

    def kill(run_id: str) -> None:
        if run_id == "bad":
            raise TrackingError("403")
        killed.append(run_id)

    for rid in ("bad", "new"):
        queue.cancel(queue.submit(["true"], env={"MLFLOW_RUN_ID": rid}).job_id)
    deps = make_deps(kill_run=kill)
    for _ in range(3):
        queue._close_retry_at = 0.0
        queue._close_finished(deps)
    jobs = {j.env["MLFLOW_RUN_ID"]: j for j in queue.list()}
    assert killed == ["new"] and jobs["new"].run_closed and not jobs["bad"].run_closed

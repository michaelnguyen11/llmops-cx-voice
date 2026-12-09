"""MLflow record of queue jobs: params, metrics, batched memory series, failure isolation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from fakes import write_meminfo

from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker
from cx_voice.ops.jobtrack import JobSampler, cmd_kind
from cx_voice.ops.queue import DONE, FAILED, JobQueue, WorkerDeps
from cx_voice.ops.watchdog import MemoryWatchdog

MakeDeps = Callable[..., WorkerDeps]


class FakeTracker:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.created: list[str] = []
        self.finished: list[tuple[str, bool]] = []
        self.records: list[dict[str, object]] = []

    def create_gpu_job_run(self, job_id: str) -> str:
        if self.fail:
            raise RuntimeError("down")
        self.created.append(job_id)
        return f"run-of-{job_id}"

    def log_job_record(
        self,
        run_id: str,
        params: Mapping[str, str],
        tags: Mapping[str, str],
        metrics: Mapping[str, float],
        series: list[tuple[str, int, float]],
    ) -> None:
        if self.fail:
            raise RuntimeError("down")
        self.records.append(
            {"run": run_id, "params": dict(params), "tags": dict(tags),
             "metrics": dict(metrics), "series": list(series)}
        )  # fmt: skip

    def finish_run(self, run_id: str, ok: bool = True) -> None:
        self.finished.append((run_id, ok))


def sh(script: str) -> list[str]:
    return ["sh", "-c", script]


def test_job_with_run_gets_params_metrics_and_tags(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    queue.submit(["true"], env={"MLFLOW_RUN_ID": "child1"})
    queue.worker(make_deps(tracker=tr), once=True)
    (rec,) = tr.records
    assert rec["run"] == "child1" and tr.created == []  # no extra run
    params, metrics, tags = rec["params"], rec["metrics"], rec["tags"]
    assert isinstance(params, dict) and isinstance(metrics, dict) and isinstance(tags, dict)
    assert set(params) == {
        "queue.job_id", "queue.submitted_at", "queue.image_digest", "queue.cmd_kind",
    }  # fmt: skip
    assert params["queue.cmd_kind"] == "true"
    assert {"queue.wait_s", "queue.run_s", "queue.exit_code", "mem.peak_used_gb"} <= set(metrics)
    assert metrics["queue.exit_code"] == 0.0 and metrics["mem.min_available_gb"] == 100.0
    assert tags == {"cxv.queue.status": DONE}


def test_job_without_run_gets_a_lightweight_run(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    job = queue.submit(sh("exit 2"))
    queue.worker(make_deps(tracker=tr), once=True)
    assert tr.created == [job.job_id]
    assert tr.records[0]["run"] == f"run-of-{job.job_id}"
    assert tr.finished == [(f"run-of-{job.job_id}", False)]


def test_watchdog_kill_sets_tag(queue: JobQueue, make_deps: MakeDeps, meminfo: Path) -> None:
    tr = FakeTracker()
    write_meminfo(meminfo, 2.0)
    queue.submit(sh("sleep 30"), env={"MLFLOW_RUN_ID": "r"})
    queue.worker(make_deps(tracker=tr), once=True)
    tags = tr.records[0]["tags"]
    assert isinstance(tags, dict)
    assert tags == {"cxv.queue.status": FAILED, "cxv.watchdog": "killed"}


def test_tracking_error_does_not_fail_the_job(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(["true"], env={"MLFLOW_RUN_ID": "r"})
    assert queue.worker(make_deps(tracker=FakeTracker(fail=True)), once=True) == 0
    done = queue.status(job.job_id)
    assert done.status == DONE and "mlflow job record skipped" in done.note
    job2 = queue.submit(["true"])  # run creation fails too
    queue.worker(make_deps(tracker=FakeTracker(fail=True)), once=True)
    assert queue.status(job2.job_id).status == DONE


def test_memory_series_is_sampled_by_the_watchdog(queue: JobQueue, make_deps: MakeDeps) -> None:
    tr = FakeTracker()
    queue.submit(sh("sleep 0.6"), env={"MLFLOW_RUN_ID": "r"})
    queue.worker(make_deps(tracker=tr, sample_interval_s=0.1, gpu_probe=lambda: 42.0), once=True)
    series = tr.records[0]["series"]
    assert isinstance(series, list)
    used = [p for p in series if p[0] == "mem.used_gb"]
    assert len(used) >= 2
    assert [p[1] for p in used] == sorted(p[1] for p in used)  # step = elapsed seconds
    assert used[0][2] == 28.0  # 128 total - 100 available
    assert any(p[0] == "gpu.util_pct" and p[2] == 42.0 for p in series)


def test_sampler_throttles_and_drops_dead_gpu_probe(meminfo: Path) -> None:
    now = [0.0]
    calls = [0]

    def probe() -> float | None:
        calls[0] += 1
        return None  # nvidia-smi says N/A

    sampler = JobSampler(interval_s=5.0, gpu_probe=probe, clock=lambda: now[0])
    dog = MemoryWatchdog(1, floor_gb=1.0, meminfo=meminfo)
    dog.check_once()
    for t in (0.0, 1.0, 4.9, 5.0, 10.0):
        now[0] = t
        sampler(dog)
    assert [p[1] for p in sampler.series] == [0, 5, 10]
    assert calls[0] == 1 and sampler.gpu_probe is None


def test_broken_on_sample_does_not_disturb_watchdog(meminfo: Path) -> None:
    def boom(_: MemoryWatchdog) -> None:
        raise RuntimeError("x")

    dog = MemoryWatchdog(1, floor_gb=1.0, meminfo=meminfo, poll_ms=10, on_sample=boom)
    dog.start()
    dog.stop()
    assert not dog.triggered and not dog.error


def test_cmd_kind() -> None:
    assert cmd_kind(["swift", "sft", "c.yaml"]) == "swift sft"
    assert cmd_kind(["/usr/bin/sh", "-c", "x"]) == "sh"
    assert cmd_kind([]) == ""


def test_tracker_logs_to_local_store_in_batches(settings: Settings, tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    tracker = Tracker(settings.model_copy(update={"mlflow_tracking_uri": uri}), str(tmp_path / "a"))
    run_id = tracker.create_gpu_job_run("job1")
    series = [("mem.used_gb", s, float(s)) for s in range(1500)]  # > 1000: two requests
    tracker.log_job_record(
        run_id, {"queue.job_id": "job1"}, {"cxv.watchdog": "killed"}, {"queue.wait_s": 1.5}, series
    )
    run = tracker.client.get_run(run_id)
    assert run.data.params["queue.job_id"] == "job1"
    assert run.data.tags["cxv.kind"] == "gpu_job" and run.data.tags["cxv.watchdog"] == "killed"
    assert run.data.metrics["queue.wait_s"] == 1.5
    hist = tracker.client.get_metric_history(run_id, "mem.used_gb")
    assert len(hist) == 1500 and max(m.step for m in hist) == 1499

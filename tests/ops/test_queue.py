"""Queue and worker with fakes for docker, meminfo, serve control and the MLflow alias lookup."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fakes import FAKE_IMAGE_ID, SECRET_VALUES, FakeServe, write_meminfo

from cx_voice.common.tracking import TrackingServerError
from cx_voice.ops.queue import (
    CANCELLED,
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    Job,
    JobQueue,
    WorkerBusy,
    WorkerDeps,
    job_params,
    job_tags,
)

MakeDeps = Callable[..., WorkerDeps]


def sh(script: str) -> list[str]:
    return ["sh", "-c", script]


def test_submit_status_list_fifo(queue: JobQueue) -> None:
    ids = [queue.submit(["true"]).job_id for _ in range(3)]
    assert ids == sorted(ids)
    assert [j.job_id for j in queue.list()] == ids
    assert queue.status(ids[0]).status == QUEUED
    with pytest.raises(KeyError):
        queue.status("nope")


def test_submit_validates(queue: JobQueue) -> None:
    with pytest.raises(ValueError):
        queue.submit([])
    with pytest.raises(ValueError):
        queue.submit(["x"], image="sft")
    with pytest.raises(ValueError, match="runs only `swift eval`"):
        queue.submit(["swift", "sft", "c.yaml"], image="eval")
    assert queue.submit(["swift", "eval", "--eval_dataset", "ifeval"], image="eval").image == "eval"


def test_jobs_run_fifo_one_at_a_time(queue: JobQueue, make_deps: MakeDeps, tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    for n in (1, 2, 3):
        queue.submit(sh(f"echo start{n} >> {trace}; sleep 0.2; echo end{n} >> {trace}"))
    assert queue.worker(make_deps(), once=True) == 0
    assert trace.read_text().split() == [
        "start1", "end1", "start2", "end2", "start3", "end3",
    ]  # fmt: skip
    assert [j.status for j in queue.list()] == [DONE] * 3


def test_failed_job_records_exit_code(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(sh("exit 7"))
    queue.worker(make_deps(), once=True)
    done = queue.status(job.job_id)
    assert (done.status, done.exit_code) == (FAILED, 7)


def test_second_worker_is_refused(queue: JobQueue, make_deps: MakeDeps) -> None:
    with queue.worker_lock(), pytest.raises(WorkerBusy):
        queue.worker(make_deps(), once=True)


def test_serve_is_stopped_before_the_job(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    job = queue.submit(sh(f"test -f {serve.flag}"))  # fails unless serve was stopped first
    queue.worker(make_deps(uat=True), once=True)
    assert queue.status(job.job_id).status == DONE
    assert serve.events == ["stop", "start"]


def test_port_busy_refuses_job_exit_3(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe, tmp_path: Path
) -> None:
    serve.busy = True
    marker = tmp_path / "ran"
    job = queue.submit(sh(f"touch {marker}"))
    assert queue.worker(make_deps(), once=True) == 3
    refused = queue.status(job.job_id)
    assert refused.status == FAILED and refused.exit_code == 3
    assert refused.note.startswith("refused:") and "port" in refused.note
    assert not marker.exists()
    assert serve.events == ["stop"]  # not restarted over a foreign listener


def test_serve_stop_failure_refuses_job(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    serve.stop_error = "container still present"
    job = queue.submit(["true"])
    assert queue.worker(make_deps(), once=True) == 3
    refused = queue.status(job.job_id)
    assert refused.exit_code == 3 and "container still present" in refused.note


@pytest.mark.parametrize("uat", [True, False])
def test_serve_restarts_only_if_uat_alias_exists(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe, uat: bool
) -> None:
    queue.submit(["true"])
    queue.worker(make_deps(uat=uat), once=True)
    assert serve.events == (["stop", "start"] if uat else ["stop"])


def test_mlflow_unreachable_leaves_serve_stopped_with_reason(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    job = queue.submit(["true"])
    queue.worker(make_deps(uat=TrackingServerError("down")), once=True)
    done = queue.status(job.job_id)
    assert done.status == DONE
    assert serve.events == ["stop"]
    assert "serve left stopped" in done.note and "TrackingServerError" in done.note


def test_serve_restart_failure_is_noted(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    def boom() -> None:
        raise RuntimeError("compose up failed")

    serve.start = boom  # type: ignore[method-assign]
    job = queue.submit(["true"])
    queue.worker(make_deps(uat=True), once=True)
    assert "serve restart failed" in queue.status(job.job_id).note


def test_watchdog_floor_kills_job_and_containers(
    queue: JobQueue, make_deps: MakeDeps, meminfo: Path, docker_dir: Path
) -> None:
    write_meminfo(meminfo, 3.0)
    (docker_dir / "containers").write_text("abc123\n")
    job = queue.submit(sh("sleep 30"))
    start = time.monotonic()
    queue.worker(make_deps(), once=True)
    done = queue.status(job.job_id)
    assert time.monotonic() - start < 10
    assert done.status == FAILED and done.killed_by_watchdog
    assert "killed by memory watchdog at 3.00 GiB" in done.note
    assert "abc123" in (docker_dir / "kills").read_text()


def test_watchdog_blind_fails_closed(queue: JobQueue, make_deps: MakeDeps, meminfo: Path) -> None:
    meminfo.unlink()
    job = queue.submit(sh("sleep 30"))
    queue.worker(make_deps(), once=True)
    done = queue.status(job.job_id)
    assert done.status == FAILED and "watchdog blind: meminfo unreadable" in done.note


def test_peak_memory_is_recorded(queue: JobQueue, make_deps: MakeDeps, meminfo: Path) -> None:
    write_meminfo(meminfo, 50.0)
    job = queue.submit(sh("sleep 0.3"))
    queue.worker(make_deps(), once=True)
    assert queue.status(job.job_id).peak_used_gb == 78.0
    assert queue.status(job.job_id).min_available_gb == 50.0


def test_cancel_queued(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(["true"])
    assert queue.cancel(job.job_id).status == CANCELLED
    assert queue.worker(make_deps(), once=True) == 0
    assert queue.status(job.job_id).status == CANCELLED


def test_cancel_running_stops_the_job(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(sh("sleep 30"))
    deps = make_deps()
    thread = threading.Thread(target=lambda: queue.run_next(deps))
    thread.start()
    for _ in range(100):
        if queue.status(job.job_id).pid:
            break
        time.sleep(0.05)
    assert queue.status(job.job_id).status == RUNNING
    queue.cancel(job.job_id)
    thread.join(timeout=15)
    done = queue.status(job.job_id)
    assert done.status == CANCELLED and "cancelled while running" in done.note


def test_reconcile_fails_jobs_left_running(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(["true"])
    stale = queue.status(job.job_id)
    stale.status, stale.pid, stale.proc_start = RUNNING, 2**22, "1"
    queue._save(stale)
    queue.worker(make_deps(), once=True)
    done = queue.status(job.job_id)
    assert done.status == FAILED and done.note == "worker died"


def test_swift_job_records_image_id_and_runs_labelled_docker(
    queue: JobQueue, make_deps: MakeDeps, docker_dir: Path
) -> None:
    job = queue.submit(["swift", "sft", "configs/swift/x.yaml"], image="swift")
    queue.worker(make_deps(), once=True)
    done = queue.status(job.job_id)
    assert done.status == DONE and done.image_id == FAKE_IMAGE_ID
    argv = (docker_dir / "run_argv").read_text().split()
    assert f"cxv.job={job.job_id}" in argv and "--memory-swap" in argv
    assert argv[-3:] == ["swift", "sft", "configs/swift/x.yaml"]


def test_unresolvable_image_refuses_job_exit_3(
    queue: JobQueue, make_deps: MakeDeps, docker_dir: Path, serve: FakeServe
) -> None:
    (docker_dir / "no_image").touch()
    job = queue.submit(["swift", "sft", "x.yaml"], image="swift")
    assert queue.worker(make_deps(), once=True) == 3
    refused = queue.status(job.job_id)
    assert refused.exit_code == 3 and "cannot resolve image" in refused.note
    assert not (docker_dir / "run_argv").exists()
    assert serve.events == ["stop", "start"]  # serve was stopped, so it comes back


def test_job_process_env_never_leaks_server_secrets(
    queue: JobQueue, make_deps: MakeDeps, tmp_path: Path, docker_dir: Path
) -> None:
    dump = tmp_path / "env.txt"
    queue.submit(sh(f"env > {dump}"))
    queue.submit(["swift", "sft", "x.yaml"], image="swift")
    queue.worker(make_deps(), once=True)
    for text in (dump.read_text(), (docker_dir / "run_argv").read_text()):
        for name in ("POSTGRES_PASSWORD", "MLFLOW_AUTH_ADMIN_PASSWORD", "CXV_PSEUDONYM_SALT"):
            assert name not in text
        assert SECRET_VALUES["POSTGRES_PASSWORD"] not in text
        assert SECRET_VALUES["CXV_PSEUDONYM_SALT"] not in text
    assert "HF_TOKEN=" + SECRET_VALUES["HF_TOKEN"] in dump.read_text()
    # container job: the secret reaches the docker client by env, not by argv
    run_env = (docker_dir / "run_env").read_text()
    assert "HF_TOKEN=" + SECRET_VALUES["HF_TOKEN"] in run_env
    assert SECRET_VALUES["HF_TOKEN"] not in (docker_dir / "run_argv").read_text()
    assert "POSTGRES_PASSWORD" not in run_env


def test_run_ids_captured_at_submit_reach_the_job(
    queue: JobQueue, make_deps: MakeDeps, tmp_path: Path
) -> None:
    dump = tmp_path / "env.txt"
    queue.submit(sh(f"env > {dump}"), env={"CXV_PARENT_RUN_ID": "parent9"})
    queue.worker(make_deps(), once=True)
    assert "CXV_PARENT_RUN_ID=parent9" in dump.read_text()


def test_failed_job_ends_its_mlflow_run(queue: JobQueue, make_deps: MakeDeps) -> None:
    failed: list[str] = []
    queue.submit(sh("exit 1"), env={"MLFLOW_RUN_ID": "run-bad"})
    queue.submit(["true"], env={"MLFLOW_RUN_ID": "run-ok"})
    queue.submit(["true"])  # no child run: nothing to end
    queue.worker(make_deps(fail_run=failed.append), once=True)
    assert failed == ["run-bad"]


def test_watchdog_kill_and_refusal_end_the_mlflow_run(
    queue: JobQueue, make_deps: MakeDeps, meminfo: Path, serve: FakeServe
) -> None:
    failed: list[str] = []
    write_meminfo(meminfo, 2.0)
    queue.submit(sh("sleep 30"), env={"MLFLOW_RUN_ID": "run-killed"})
    queue.worker(make_deps(fail_run=failed.append), once=True)
    serve.busy = True
    queue.submit(["true"], env={"MLFLOW_RUN_ID": "run-refused"})
    queue.worker(make_deps(fail_run=failed.append), once=True)
    assert failed == ["run-killed", "run-refused"]


def test_mlflow_failure_while_ending_run_is_noted(queue: JobQueue, make_deps: MakeDeps) -> None:
    def boom(run_id: str) -> None:
        raise RuntimeError("down")

    job = queue.submit(sh("exit 1"), env={"MLFLOW_RUN_ID": "r"})
    queue.worker(make_deps(fail_run=boom), once=True)
    assert "not closed" in queue.status(job.job_id).note


def test_container_is_killed_after_client_exits_cleanly(
    queue: JobQueue, make_deps: MakeDeps, docker_dir: Path
) -> None:
    (docker_dir / "containers").write_text("leftover1\n")  # still listed (ps -a) after exit 0
    job = queue.submit(["swift", "sft", "x.yaml"], image="swift")
    queue.worker(make_deps(), once=True)
    assert queue.status(job.job_id).status == DONE
    assert "leftover1" in (docker_dir / "kills").read_text()


def test_cancel_after_clean_exit_keeps_done(queue: JobQueue, make_deps: MakeDeps) -> None:
    # the job asks for its own cancel marker, then exits 0 before the worker ever sends SIGTERM
    job = queue.submit(sh(f"touch {queue.jobs_dir}/$CXV_JOB_ID/cancel"))
    queue.worker(make_deps(), once=True)
    assert queue.status(job.job_id).status == DONE


def test_unreadable_job_file_is_skipped_and_reported(queue: JobQueue) -> None:
    good = queue.submit(["true"])
    bad = queue.submit(["true"])
    (queue._job_dir(bad.job_id) / "job.json").write_text("{not json")
    assert [j.job_id for j in queue.list()] == [good.job_id]
    assert queue.unreadable == [bad.job_id]


def test_serve_not_restored_during_shutdown(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    job = queue.submit(["true"])
    queue.request_shutdown()
    queue._claim_next()
    queue._restore_serve(queue.status(job.job_id), make_deps(uat=True))
    assert serve.events == []


# --- max_seconds (hard stop native to the queue) ----------------------------------------------


def test_max_seconds_stops_the_job_and_marks_it_timed_out(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    job = queue.submit(sh("sleep 30"), max_seconds=1)
    t0 = time.monotonic()
    queue.run_next(make_deps())
    done = queue.status(job.job_id)
    assert time.monotonic() - t0 < 10
    assert done.status == FAILED and done.timed_out
    assert done.note == "time limit reached: stopped after 1 s"
    assert done.max_seconds == 1


def test_job_within_max_seconds_is_untouched(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(["true"], max_seconds=60)
    queue.run_next(make_deps())
    done = queue.status(job.job_id)
    assert done.status == DONE and not done.timed_out and done.note == ""


def test_cancel_before_the_limit_is_still_a_cancel(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(sh("sleep 30"), max_seconds=60)
    deps = make_deps()
    thread = threading.Thread(target=lambda: queue.run_next(deps))
    thread.start()
    for _ in range(100):
        if queue.status(job.job_id).pid:
            break
        time.sleep(0.05)
    queue.cancel(job.job_id)
    thread.join(timeout=15)
    done = queue.status(job.job_id)
    assert done.status == CANCELLED and not done.timed_out


@pytest.mark.parametrize("bad", [0, -5])
def test_max_seconds_must_be_positive(queue: JobQueue, bad: float) -> None:
    with pytest.raises(ValueError, match="max_seconds"):
        queue.submit(["true"], max_seconds=bad)


def test_timed_out_job_is_tagged_and_carries_its_limit() -> None:
    job = Job(job_id="j", command=["true"], max_seconds=9000, timed_out=True)
    assert job_tags(job)["cxv.queue.timed_out"] == "true"
    assert job_params(job)["queue.max_seconds"] == "9000"
    plain = Job(job_id="k", command=["true"])
    assert "cxv.queue.timed_out" not in job_tags(plain)
    assert "queue.max_seconds" not in job_params(plain)


def test_jobs_written_before_max_seconds_still_load() -> None:
    old = '{"job_id": "j", "command": ["true"], "status": "done"}'
    job = Job.from_json(old)
    assert job.max_seconds is None and job.timed_out is False


def test_job_ignoring_sigterm_is_killed_after_the_grace(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    job = queue.submit(sh("trap '' TERM; sleep 30"), max_seconds=1)
    t0 = time.monotonic()
    queue.run_next(make_deps())
    done = queue.status(job.job_id)
    assert done.status == FAILED and done.timed_out and time.monotonic() - t0 < 8


def test_time_out_flags_do_not_leak_to_the_next_job(queue: JobQueue, make_deps: MakeDeps) -> None:
    a = queue.submit(sh("sleep 30"), max_seconds=1)
    b = queue.submit(["true"])
    queue.worker(make_deps(), once=True)
    assert queue.status(a.job_id).timed_out
    nxt = queue.status(b.job_id)
    assert nxt.status == DONE and not nxt.timed_out and nxt.note == ""


def test_time_out_removes_the_job_containers(
    queue: JobQueue, make_deps: MakeDeps, docker_dir: Path
) -> None:
    (docker_dir / "containers").write_text("abc123\n")
    queue.submit(sh("sleep 30"), max_seconds=1)
    queue.run_next(make_deps())
    assert "abc123" in (docker_dir / "kills").read_text()


def test_cancel_in_the_grace_after_a_time_out_stays_a_time_out(
    queue: JobQueue, make_deps: MakeDeps
) -> None:
    job = queue.submit(sh("trap '' TERM; sleep 30"), max_seconds=1)
    deps = make_deps()
    thread = threading.Thread(target=lambda: queue.run_next(deps))
    thread.start()
    time.sleep(1.8)  # SIGTERM sent at ~1 s; still inside the 2 s grace
    queue.cancel(job.job_id)
    thread.join(timeout=15)
    done = queue.status(job.job_id)
    assert done.status == FAILED and done.timed_out and "time limit reached" in done.note


def test_watchdog_kill_in_the_grace_keeps_the_time_out_flag(
    queue: JobQueue, make_deps: MakeDeps, meminfo: Path
) -> None:
    job = queue.submit(sh("trap '' TERM; sleep 30"), max_seconds=1)
    deps = make_deps()
    thread = threading.Thread(target=lambda: queue.run_next(deps))
    thread.start()
    time.sleep(1.6)
    write_meminfo(meminfo, 3.0)
    thread.join(timeout=15)
    done = queue.status(job.job_id)
    assert done.status == FAILED and done.killed_by_watchdog and done.timed_out
    assert "watchdog" in done.note


def test_whole_and_fractional_limits_format_plainly() -> None:
    assert (
        job_params(Job(job_id="j", command=["true"], max_seconds=1234567))["queue.max_seconds"]
        == "1234567"
    )
    assert (
        job_params(Job(job_id="j", command=["true"], max_seconds=1.5))["queue.max_seconds"] == "1.5"
    )


def test_list_works_inside_hold_claims(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    q.submit(["echo"])
    with q.hold_claims():
        assert [j.status for j in q.list()] == ["queued"]


# --- bounded queue lock (serve stage change holds it) ---


class _FakeTime:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps = 0

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s
        self.sleeps += 1


def _held_elsewhere(q: JobQueue) -> threading.Thread:
    ready, release = threading.Event(), threading.Event()

    def hold() -> None:
        with q.hold_claims():
            ready.set()
            release.wait(10)

    t = threading.Thread(target=hold)
    t.release = release  # type: ignore[attr-defined]
    t.start()
    assert ready.wait(5)
    return t


def test_submit_times_out_and_names_the_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cx_voice.ops.queue import QueueLockTimeout

    q = JobQueue(tmp_path)
    ft = _FakeTime()
    q._clock, q._sleep = ft.clock, ft.sleep
    monkeypatch.setenv("CXV_QUEUE_LOCK_TIMEOUT_S", "1")
    holder = _held_elsewhere(q)
    try:
        with pytest.raises(QueueLockTimeout, match="serve set-stage"):
            q.submit(["echo"])
        with pytest.raises(QueueLockTimeout):
            q.cancel("nope")
    finally:
        holder.release.set()  # type: ignore[attr-defined]
        holder.join(5)
    err = capsys.readouterr().err
    assert err.count("serve stage change holds the queue lock") == 2  # once per call
    assert "serve set-stage (pid" in err


def test_lock_released_mid_wait_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    q = JobQueue(tmp_path)
    monkeypatch.setenv("CXV_QUEUE_LOCK_TIMEOUT_S", "30")
    holder = _held_elsewhere(q)
    ft = _FakeTime()

    def sleep(s: float) -> None:
        ft.sleep(s)
        if ft.sleeps == 2:
            holder.release.set()  # type: ignore[attr-defined]
            holder.join(5)

    q._clock, q._sleep = ft.clock, sleep
    job = q.submit(["echo"])
    assert job.status == "queued" and ft.sleeps >= 2


def test_worker_claim_returns_none_while_held(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    q.submit(["echo"])
    holder = _held_elsewhere(q)
    try:
        start = time.monotonic()
        assert q._claim_next() is None
        assert time.monotonic() - start < 2
    finally:
        holder.release.set()  # type: ignore[attr-defined]
        holder.join(5)
    claimed = q._claim_next()
    assert claimed is not None and claimed.status == "running"


def test_holder_marker_written_and_removed(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    marker = q.root / "claims.holder"
    with q.hold_claims():
        info = json.loads(marker.read_text())
        assert info["holder"] == "serve set-stage" and info["pid"] == os.getpid()
        assert "started_at" in info
    assert not marker.exists()
    with pytest.raises(RuntimeError, match="boom"), q.hold_claims():
        raise RuntimeError("boom")
    assert not marker.exists()
    q.submit(["echo"])  # the lock was released too


def test_lock_timeout_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cx_voice.ops.queue import lock_timeout_s

    monkeypatch.delenv("CXV_QUEUE_LOCK_TIMEOUT_S", raising=False)
    env_file = tmp_path / "e.env"
    env_file.write_text("HF_TOKEN=x\n")
    env_file.chmod(0o600)
    monkeypatch.setenv("CXV_ENV_FILE", str(env_file))
    assert lock_timeout_s() == 900.0
    env_file.write_text("CXV_QUEUE_LOCK_TIMEOUT_S=7\n")
    assert lock_timeout_s() == 7.0
    monkeypatch.setenv("CXV_QUEUE_LOCK_TIMEOUT_S", "2.5")
    assert lock_timeout_s() == 2.5
    monkeypatch.setenv("CXV_QUEUE_LOCK_TIMEOUT_S", "abc")
    with pytest.raises(ValueError, match="CXV_QUEUE_LOCK_TIMEOUT_S"):
        lock_timeout_s()


def test_restore_serve_skipped_while_a_stage_change_holds_the_lock(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    job = queue.submit(["true"])
    holder = _held_elsewhere(queue)
    try:
        queue._restore_serve(queue.status(job.job_id), make_deps(uat=True))
    finally:
        holder.release.set()  # type: ignore[attr-defined]
        holder.join(5)
    assert serve.events == []  # set-stage owns serve while it holds the lock
    assert "serve restart deferred" in queue.status(job.job_id).note
    queue._retry_restore(make_deps(uat=True))  # the worker loop retries the deferred restore
    assert serve.events  # lock free: the restore runs
    n = len(serve.events)
    queue._retry_restore(make_deps(uat=True))  # nothing pending any more
    assert len(serve.events) == n


def test_deferred_restore_is_retried_by_the_worker_loop(
    queue: JobQueue, make_deps: MakeDeps, serve: FakeServe
) -> None:
    """A restore skipped on a briefly busy lock (submit, cancel) is not lost (architect, #179)."""
    job = queue.submit(["true"])
    with queue._try_locked() as got:  # plain contention: no stage-change marker
        assert got
        other = JobQueue(queue.root.parent)
        other._restore_serve(other.status(job.job_id), make_deps(uat=True))
    assert serve.events == [] and other._restore_pending is not None
    other.worker(make_deps(uat=True), poll_s=0.01, once=True)
    assert serve.events and other._restore_pending is None


def test_busy_lock_without_marker_is_not_called_a_stage_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cx_voice.ops.queue import QueueLockTimeout

    monkeypatch.setenv("CXV_QUEUE_LOCK_TIMEOUT_S", "0.05")
    q = JobQueue(tmp_path)
    with q._try_locked() as got:
        assert got
        with pytest.raises(QueueLockTimeout):
            JobQueue(tmp_path).submit(["true"])
    err = capsys.readouterr().err
    assert "the queue lock is busy" in err and "stage change" not in err

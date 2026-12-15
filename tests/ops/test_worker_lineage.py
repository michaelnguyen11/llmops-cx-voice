"""Worker code lineage (R.12): git sha, dirty flag and untracked-code flag stamped on each job."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from test_jobtrack import FakeTracker

from cx_voice.ops import jobtrack
from cx_voice.ops.launcher import WORKER_SHA_ENV, capture_job_vars, worker_git_state
from cx_voice.ops.queue import DONE, TRAIN_PARENT_ENV, Job, JobQueue, WorkerDeps, job_tags

MakeDeps = Callable[..., WorkerDeps]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "wrepo"
    (path / "plugins").mkdir(parents=True)
    (path / "plugins" / "p.py").write_text("x = 1\n")
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "init")
    return path


def test_clean_repo(repo: Path) -> None:
    state = worker_git_state(repo)
    assert state.sha == git(repo, "rev-parse", "HEAD")
    assert (state.dirty, state.untracked_code, state.error) == (False, False, "")


def test_modified_tracked_file_is_dirty(repo: Path) -> None:
    (repo / "plugins" / "p.py").write_text("x = 2\n")
    assert worker_git_state(repo).dirty is True


def test_untracked_noncode_file_is_ignored(repo: Path) -> None:
    (repo / "notes.txt").write_text("scratch")
    state = worker_git_state(repo)
    assert (state.dirty, state.untracked_code) == (False, False)


@pytest.mark.parametrize("where", ["plugins/new.py", "configs/x.yaml", "scripts/run.sh"])
def test_untracked_code_is_flagged_but_not_dirty(repo: Path, where: str) -> None:
    target = repo / where
    target.parent.mkdir(exist_ok=True)
    target.write_text("x")
    state = worker_git_state(repo)
    assert (state.dirty, state.untracked_code) == (False, True)


def test_git_failure_gives_unknown(tmp_path: Path) -> None:
    state = worker_git_state(tmp_path / "missing")
    assert (state.sha, state.dirty, state.untracked_code) == ("unknown", None, None)
    assert state.error


def test_job_is_stamped_and_runs(queue: JobQueue, make_deps: MakeDeps, repo: Path) -> None:
    (repo / "plugins" / "new.py").write_text("x")
    job = queue.submit(["true"])
    queue.worker(make_deps(repo=repo), once=True)
    done = queue.status(job.job_id)
    assert done.status == DONE
    assert done.worker_git_sha == git(repo, "rev-parse", "HEAD")
    assert (done.worker_git_dirty, done.worker_git_untracked_code) == (False, True)
    assert job_tags(done)["cxv.worker_git_dirty"] == "false"


def test_container_gets_the_worker_sha(
    queue: JobQueue, make_deps: MakeDeps, repo: Path, docker_dir: Path
) -> None:
    queue.submit(["swift", "sft", "c.yaml"], image="swift")
    queue.worker(make_deps(repo=repo), once=True)
    argv = (docker_dir / "run_argv").read_text().split("\n")
    assert f"{WORKER_SHA_ENV}" in argv  # passed as `-e NAME`, the value from the client env
    assert git(repo, "rev-parse", "HEAD") in (docker_dir / "run_env").read_text()


def test_git_failure_does_not_block_the_job(queue: JobQueue, make_deps: MakeDeps) -> None:
    job = queue.submit(["true"])
    queue.worker(make_deps(repo=Path("/nonexistent/repo")), once=True)
    done = queue.status(job.job_id)
    assert done.status == DONE
    assert done.worker_git_sha == "unknown"
    assert done.worker_git_dirty is None
    assert "worker git state unknown" in done.note


def test_old_job_json_loads_with_defaults() -> None:
    job = Job.from_json('{"job_id": "j", "command": ["true"], "status": "done"}')
    assert (job.worker_git_sha, job.worker_git_dirty, job.worker_git_untracked_code) == (
        "", None, None,
    )  # fmt: skip
    assert not [k for k in job_tags(job) if k.startswith("cxv.worker_git")]


def test_submitter_cannot_set_the_worker_sha() -> None:
    assert WORKER_SHA_ENV not in capture_job_vars({WORKER_SHA_ENV: "spoofed"})


def test_mlflow_runs_are_tagged_at_claim(queue: JobQueue, make_deps: MakeDeps, repo: Path) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def tag(run_id: str, tags: Mapping[str, str]) -> None:
        calls.append((run_id, dict(tags)))

    queue.submit(["true"], env={"MLFLOW_RUN_ID": "child", TRAIN_PARENT_ENV: "parent"})
    tracker = FakeTracker()
    queue.worker(make_deps(repo=repo, tag_run=tag, tracker=tracker), once=True)
    sha = git(repo, "rev-parse", "HEAD")
    want = {"cxv.worker_git_sha": sha, "cxv.worker_git_dirty": "false"}
    assert calls == [("child", want), ("parent", want)]
    record_tags: dict[str, str] = tracker.records[0]["tags"]  # type: ignore[assignment]
    assert record_tags["cxv.worker_git_sha"] == sha


def test_mlflow_tag_failure_is_noted_and_job_still_runs(
    queue: JobQueue, make_deps: MakeDeps, repo: Path
) -> None:
    def boom(run_id: str, tags: Mapping[str, str]) -> None:
        raise RuntimeError("down")

    job = queue.submit(["true"], env={"MLFLOW_RUN_ID": "child"})
    queue.worker(make_deps(repo=repo, tag_run=boom), once=True)
    done = queue.status(job.job_id)
    assert done.status == DONE
    assert "worker git tags not set" in done.note


def test_busy_tracker_does_not_fail_the_job(
    queue: JobQueue, make_deps: MakeDeps, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(fn: Callable[[], object], deadline_s: float) -> object:
        raise jobtrack.TrackingBusy("busy")

    monkeypatch.setattr("cx_voice.ops.queue.run_bounded", busy)
    job = queue.submit(["true"], env={"MLFLOW_RUN_ID": "child"})
    queue.worker(make_deps(repo=repo, tag_run=lambda r, t: None), once=True)
    assert queue.status(job.job_id).status == DONE

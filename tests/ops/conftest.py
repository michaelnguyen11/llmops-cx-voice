"""Fakes for the ops tests: docker CLI (a shell script), /proc/meminfo, serve control, MLflow."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
from fakes import DOCKER_SCRIPT, FAKE_IMAGE_ID, SECRET_VALUES, FakeServe, write_meminfo

from cx_voice.common.env import Settings
from cx_voice.ops import jobtrack
from cx_voice.ops.queue import JobQueue, WorkerDeps


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(jobtrack, "_inflight", None)  # an abandoned call of an earlier test
    monkeypatch.setattr(jobtrack, "_child", None)
    monkeypatch.setattr(jobtrack, "_mem_child", None)
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID", "CXV_DOCKER_CMD"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": SECRET_VALUES["HF_TOKEN"],
            "hf_org": "acme",
            "mlflow_tracking_uri": "http://127.0.0.1:5000",
            "mlflow_tracking_username": "cxv",
            "mlflow_tracking_password": SECRET_VALUES["MLFLOW_TRACKING_PASSWORD"],
            "cxv_pseudonym_salt": SECRET_VALUES["CXV_PSEUDONYM_SALT"],
            "cxv_cache_dir": tmp_path / "cache",
            "cxv_runs_dir": tmp_path / "runs",
            "cxv_job_mem_limit_gb": 100.0,
            "cxv_watchdog_max_read_failures": 2,
        }
    )


@pytest.fixture
def meminfo(tmp_path: Path) -> Path:
    return write_meminfo(tmp_path / "meminfo", 100.0)


@pytest.fixture
def docker_dir(tmp_path: Path) -> Path:
    d = tmp_path / "fakedocker"
    d.mkdir()
    return d


@pytest.fixture
def docker_bin(tmp_path: Path, docker_dir: Path) -> Path:
    path = tmp_path / "bin" / "docker"
    path.parent.mkdir()
    path.write_text(DOCKER_SCRIPT.format(d=docker_dir, image_id=FAKE_IMAGE_ID))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def serve(tmp_path: Path) -> FakeServe:
    return FakeServe(tmp_path / "serve_stopped")


@pytest.fixture
def queue(settings: Settings) -> JobQueue:
    return JobQueue(settings.cxv_cache_dir)


@pytest.fixture
def worker_repo(tmp_path: Path) -> Path:
    """The worker's own checkout: a real, clean git repo (the queue stamps its sha on each job)."""
    path = tmp_path / "repo"
    path.mkdir()
    ident = ["-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), *ident, "commit", "-q", "--allow-empty", "-m", "i"],
                   check=True)  # fmt: skip
    return path


@pytest.fixture
def make_deps(
    settings: Settings, serve: FakeServe, meminfo: Path, docker_bin: Path, worker_repo: Path
):  # type: ignore[no-untyped-def]
    def build(uat: bool | Exception = True, **kw: object) -> WorkerDeps:
        def uat_exists() -> bool:
            if isinstance(uat, Exception):
                raise uat
            return uat

        base = {
            "PATH": os.environ["PATH"],
            "CXV_DOCKER_CMD": str(docker_bin),
            "POSTGRES_PASSWORD": SECRET_VALUES["POSTGRES_PASSWORD"],
            "MLFLOW_AUTH_ADMIN_PASSWORD": "admin_pw_value",
        }
        deps = WorkerDeps(
            settings=settings, base_env=base, serve=serve, uat_exists=uat_exists,
            repo=worker_repo, meminfo=meminfo, poll_ms=20, grace_s=2.0,
        )  # fmt: skip
        for k, v in kw.items():
            setattr(deps, k, v)
        return deps

    return build

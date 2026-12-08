import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cx_voice.cli import app
from cx_voice.ops.launcher import (
    LaunchError,
    docker_run_command,
    job_env,
    launch_spec,
    mem_limit_gb,
    resolve_image_id,
)
from cx_voice.ops.queue import FAILED, JobQueue

SECRETS = {
    "HF_TOKEN": "hf-secret-value",
    "MLFLOW_TRACKING_PASSWORD": "mlflow-secret-value",
    "POSTGRES_PASSWORD": "pg-secret-value",
    "MLFLOW_AUTH_ADMIN_PASSWORD": "admin-secret-value",
    "MLFLOW_FLASK_SERVER_SECRET_KEY": "flask-secret-value",
    "CXV_PSEUDONYM_SALT": "salt-value",
}


def env_for(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {
        "PATH": "/usr/bin",
        "HOME": str(tmp_path / "home"),
        "CXV_CACHE_DIR": str(tmp_path / "cache"),
        "HF_HOME": str(tmp_path / "hf"),
        "HF_ORG": "org",
        "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
        "CXV_PARENT_RUN_ID": "run1",
        **SECRETS,
        **extra,
    }


def build(tmp_path: Path, **extra: str) -> list[str]:
    return docker_run_command(
        image="opd",
        image_id="sha256:abc",
        job_id="J1",
        command=["python", "-m", "pytest"],
        environ=env_for(tmp_path, **extra),
        repo=Path("/repo"),
        git=("deadbeef", True),
        uid=1000,
        gid=1001,
    )


def pairs(cmd: list[str], flag: str) -> list[str]:
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == flag]


def test_docker_run_fixed_flags(tmp_path: Path) -> None:
    cmd = build(tmp_path)
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert "--ipc=host" in cmd and pairs(cmd, "--gpus") == ["all"]
    assert pairs(cmd, "--network") == ["host"]
    assert pairs(cmd, "--label") == ["cxv.job=J1"]
    assert pairs(cmd, "--user") == ["1000:1001"]
    assert pairs(cmd, "--memory") == pairs(cmd, "--memory-swap") == ["100g"]
    assert pairs(cmd, "-w") == ["/workspace"]
    assert "/repo:/workspace" in pairs(cmd, "-v")
    assert cmd[-4:] == ["cx-voice-opd:latest", "python", "-m", "pytest"]


def test_mounts_and_cache_env_stay_out_of_repo(tmp_path: Path) -> None:
    cmd = build(tmp_path)
    mounts = pairs(cmd, "-v")
    assert f"{tmp_path / 'cache' / 'container'}:/cx-cache" in mounts
    assert f"{tmp_path / 'hf'}:/hf-cache" in mounts
    assert (tmp_path / "cache" / "container" / "home").is_dir() and (tmp_path / "hf").is_dir()
    env = dict(e.split("=", 1) for e in pairs(cmd, "-e") if "=" in e)
    assert env["HOME"].startswith("/cx-cache")
    assert env["UNSLOTH_COMPILE_LOCATION"].startswith("/cx-cache")
    assert env["HF_HOME"] == "/hf-cache" and env["CXV_CACHE_DIR"] == "/cx-cache"
    assert env["CXV_CONTAINER_DIGEST"] == "sha256:abc"
    assert env["CXV_GIT_COMMIT"] == "deadbeef" and env["CXV_GIT_DIRTY"] == "1"
    assert env["CXV_JOB_ID"] == "J1"


def test_env_allowlist_and_no_secret_values_in_argv(tmp_path: Path) -> None:
    cmd = build(tmp_path)
    flat = " ".join(cmd)
    for value in SECRETS.values():
        assert value not in flat
    names = {e for e in pairs(cmd, "-e") if "=" not in e}
    assert {"HF_TOKEN", "MLFLOW_TRACKING_PASSWORD", "HF_ORG", "CXV_PARENT_RUN_ID"} <= names
    assert "MLFLOW_TRACKING_URI" in names
    for banned in ("POSTGRES_PASSWORD", "MLFLOW_AUTH_ADMIN_PASSWORD", "CXV_PSEUDONYM_SALT"):
        assert banned not in flat
    assert "MLFLOW_FLASK_SERVER_SECRET_KEY" not in flat


def test_mem_limit_setting(tmp_path: Path) -> None:
    assert pairs(build(tmp_path, CXV_JOB_MEM_LIMIT_GB="64"), "--memory") == ["64g"]
    assert mem_limit_gb({}) == 100
    for bad in ("x", "0", "-3"):
        with pytest.raises(LaunchError):
            mem_limit_gb({"CXV_JOB_MEM_LIMIT_GB": bad})


def test_job_env_excludes_admin_secrets() -> None:
    env = job_env({**SECRETS, "PATH": "/usr/bin", "RANDOM_VAR": "x"}, "J9")
    assert env["HF_TOKEN"] == SECRETS["HF_TOKEN"] and env["CXV_JOB_ID"] == "J9"
    assert not {"POSTGRES_PASSWORD", "MLFLOW_AUTH_ADMIN_PASSWORD", "RANDOM_VAR"} & set(env)
    assert "MLFLOW_FLASK_SERVER_SECRET_KEY" not in env and "CXV_PSEUDONYM_SALT" not in env


class Runner:
    def __init__(self, out: str = "sha256:feed\n", fail: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.out, self.fail = out, fail

    def __call__(self, cmd: list[str], **_: object) -> "subprocess.CompletedProcess[str]":
        self.calls.append(cmd)
        if self.fail:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=self.out, stderr="")


def test_resolve_image_id() -> None:
    run = Runner()
    assert resolve_image_id("sft", run) == "sha256:feed"
    assert run.calls == [
        ["docker", "image", "inspect", "--format", "{{.Id}}", "cx-voice-sft:latest"]
    ]
    with pytest.raises(LaunchError):
        resolve_image_id("sft", Runner(fail=True))
    with pytest.raises(LaunchError):
        resolve_image_id("nope", run)


def test_launch_spec_plain_job_has_no_image(tmp_path: Path) -> None:
    argv, env, image_id = launch_spec(
        image=None, command=["echo"], job_id="J", environ=env_for(tmp_path), repo=tmp_path
    )
    assert argv == ["echo"] and image_id is None and env["CXV_JOB_ID"] == "J"


def test_image_job_records_image_id_and_refuses_when_unresolvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CXV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    run = Runner(fail=True)
    q = JobQueue(tmp_path, runner=run)
    jid = q.submit(["true"], image="opd")
    assert q.status(jid).image == "opd"

    class Svc:
        def stop(self, name: str) -> None: ...
        def start(self, name: str) -> None: ...

    assert q.worker(Svc(), lambda: False, once=True) == 3
    job = q.status(jid)
    assert job.status == FAILED and job.exit_code == 3 and "cannot resolve image" in job.note


def test_cli_submit_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CXV_CACHE_DIR", str(tmp_path))
    r = CliRunner()
    res = r.invoke(app, ["queue", "submit", "--image", "sft", "--", "python", "-c", "1"])
    assert res.exit_code == 0
    assert "[sft]" in r.invoke(app, ["queue", "list"]).output
    bad = r.invoke(app, ["queue", "submit", "--image", "nope", "--", "x"])
    assert bad.exit_code == 1

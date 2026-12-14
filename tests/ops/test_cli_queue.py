"""`cxv queue ...` prints JSON and uses the spec exit codes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cx_voice.cli import app
from cx_voice.ops.queue import JobQueue

runner = CliRunner()


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "HF_TOKEN": "hf_secret_token_value",
        "HF_ORG": "acme",
        "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
        "CXV_CACHE_DIR": str(tmp_path / "cache"),
        "CXV_RUNS_DIR": str(tmp_path / "runs"),
    }.items():
        monkeypatch.setenv(name, value)


def call(*argv: str) -> tuple[int, dict[str, Any]]:
    result = runner.invoke(app, ["queue", *argv])
    return result.exit_code, json.loads(result.stdout)


def test_submit_status_list_cancel_roundtrip() -> None:
    code, out = call("submit", "--image", "swift", "--", "swift", "sft", "configs/swift/x.yaml")
    assert code == 0 and out["status"] == "queued" and out["image"] == "swift"
    job_id = out["job_id"]
    code, job = call("status", job_id)
    assert code == 0 and job["command"] == ["swift", "sft", "configs/swift/x.yaml"]
    code, listing = call("list")
    assert code == 0 and [j["job_id"] for j in listing["jobs"]] == [job_id]
    code, cancelled = call("cancel", job_id)
    assert code == 0 and cancelled["status"] == "cancelled"


def test_submit_eval_image_swift_eval_only() -> None:
    code, out = call("submit", "--image", "eval", "--", "swift", "eval", "--eval_dataset", "ifeval")
    assert code == 0 and out["image"] == "eval"
    code, out = call("submit", "--image", "eval", "--", "swift", "sft", "c.yaml")
    assert code == 3 and "runs only `swift eval`" in out["error"]


def test_submit_captures_run_ids(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CXV_PARENT_RUN_ID", "parent1")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "nope")
    _, out = call("submit", "--", "nvidia-smi")
    job = JobQueue(tmp_path / "cache").status(out["job_id"])
    assert job.env == {"CXV_PARENT_RUN_ID": "parent1"} and job.image is None


def test_unknown_job_exits_1() -> None:
    code, out = call("status", "nope")
    assert code == 1 and out["status"] == "error"
    assert call("cancel", "nope")[0] == 1


def test_missing_settings_exit_1_without_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_ORG")
    code, out = call("list")
    assert code == 1 and "HF_ORG" in out["error"]


def test_second_worker_exits_3(tmp_path: Path) -> None:
    with JobQueue(tmp_path / "cache").worker_lock():
        code, out = call("worker", "--once")
    assert code == 3 and out["status"] == "refused"


def test_job_context_ignores_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cx_voice.common.env import load_settings

    env_file = tmp_path / "x.env"
    env_file.write_text("HF_ORG=from_file\nMLFLOW_TRACKING_URI=http://file\nHF_TOKEN=t\n")
    env_file.chmod(0o600)
    monkeypatch.setenv("CXV_ENV_FILE", str(env_file))
    monkeypatch.setenv("CXV_JOB_ID", "job1")
    assert load_settings().hf_org == "acme"  # env only; the file is not read in a job
    monkeypatch.delenv("CXV_JOB_ID")
    monkeypatch.delenv("HF_ORG")
    assert load_settings().hf_org == "from_file"


def test_submit_max_seconds_reaches_the_job() -> None:
    code, out = call("submit", "--max-seconds", "9000", "--", "true")
    assert code == 0 and out["max_seconds"] == 9000
    code, job = call("status", out["job_id"])
    assert code == 0 and job["max_seconds"] == 9000 and job["timed_out"] is False


def test_submit_max_seconds_below_one_is_a_usage_error() -> None:
    result = runner.invoke(app, ["queue", "submit", "--max-seconds", "0", "--", "true"])
    assert result.exit_code == 2

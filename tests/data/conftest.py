from __future__ import annotations

from pathlib import Path

import pytest

from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read the developer's real repo .env or tracking env."""
    monkeypatch.chdir(tmp_path)
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    # run_build exports HF_TOKEN for the loaders: let monkeypatch undo that after each test
    monkeypatch.setenv("HF_TOKEN", "placeholder")
    monkeypatch.delenv("HF_TOKEN")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": "hf_secret_token",
            "hf_org": "acme",
            "mlflow_tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
            "cxv_cache_dir": tmp_path / "cache",
            "cxv_runs_dir": tmp_path / "runs",
            "cxv_judge_model": "claude-test",
        }
    )


@pytest.fixture
def tracker(settings: Settings, tmp_path: Path) -> Tracker:
    return Tracker(settings, artifact_location=str(tmp_path / "artifacts"))


@pytest.fixture(autouse=True)
def _no_system_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """The monitor thread writes to the sqlite test store concurrently: opt in per test."""
    from cx_voice.data import build_tracking

    monkeypatch.setattr(build_tracking, "SYSTEM_METRICS", False)


@pytest.fixture(autouse=True)
def _restore_fast_fail_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A build leaves the fast-fail MLflow HTTP env set for the process: undo it after each test."""
    from cx_voice.common.tracking import FAST_FAIL_ENV

    for key in FAST_FAIL_ENV:
        monkeypatch.setenv(key, "placeholder")  # records the prior value for the undo
        monkeypatch.delenv(key)


@pytest.fixture(autouse=True)
def _review_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_build`` never starts ``claude`` for the strict review: every reply passes."""
    from build_helpers import pass_all_reviewer

    from cx_voice.data import cli_ops

    monkeypatch.setattr(cli_ops, "make_reviewer", lambda *_a, **_k: pass_all_reviewer())

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pub_fakes import SECRET, FakeHub, FakeQueue, FakeTracker

from cx_voice.common.env import Settings
from cx_voice.publish.model import PublishDeps

CONTEXT_VARS = ("CXV_SESSION", "CXV_TASK", "CXV_PR", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID")


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for var in CONTEXT_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": SECRET,
            "hf_org": "acme",
            "mlflow_tracking_uri": "http://127.0.0.1:1",
            "cxv_cache_dir": tmp_path / "cache",
            "cxv_runs_dir": tmp_path / "runs",
        }
    )


@pytest.fixture
def tracker() -> FakeTracker:
    return FakeTracker()


@pytest.fixture
def hub() -> FakeHub:
    return FakeHub()


@pytest.fixture
def queue(settings: Settings) -> FakeQueue:
    return FakeQueue(settings.cxv_cache_dir / "container")


@pytest.fixture
def deps(settings: Settings, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue) -> PublishDeps:
    return PublishDeps(
        settings=settings,
        hub=hub,
        tracker=tracker,
        queue=queue,
        repo=Path("."),
        base_name="qwen35-4b",
        environ={"CXV_SESSION": "sess-1", "CXV_PR": "42", "HF_TOKEN": SECRET},
        git=lambda _repo: ("g" * 40, False),
        sleep=lambda _s: None,
        now=lambda: datetime(2026, 12, 22, 9, 0, 0, tzinfo=UTC),
    )

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from train_fakes import REPO, SECRET, FakeHub

from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker
from cx_voice.data.cli_ops import DEFAULT_CONFIG
from cx_voice.ops.queue import JobQueue
from cx_voice.train import swift_compat
from cx_voice.train.run import RunDeps

CONTEXT_VARS = ("CXV_SESSION", "CXV_TASK", "CXV_PR")


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID", *CONTEXT_VARS):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": SECRET,
            "hf_org": "acme",
            "mlflow_tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
            "cxv_cache_dir": tmp_path / "cache",
            "cxv_runs_dir": tmp_path / "runs",
            "cxv_judge_model": "claude-test",
        }
    )


@pytest.fixture
def tracker(settings: Settings, tmp_path: Path) -> Tracker:
    t = Tracker(settings, artifact_location=str(tmp_path / "artifacts"))
    build = t.create_child_run("build-v1", tags={"dataset_version": "v1"})
    t.set_tags(build, {"approved": "true"})
    t.finish_run(build)
    return t


@pytest.fixture
def hub() -> FakeHub:
    return FakeHub("acme/cx-voice-data", "acme/cx-voice-qwen35-4b")


@pytest.fixture
def deps(settings: Settings, tracker: Tracker, hub: FakeHub) -> RunDeps:
    counter = iter(range(1, 1000))
    return RunDeps(
        settings=settings,
        hub=hub,
        tracker=tracker,
        queue=JobQueue(settings.cxv_cache_dir),
        repo=REPO,
        data_config=DEFAULT_CONFIG,
        grounded_data_config=REPO / "configs" / "data" / "grounded-pilot.yaml",
        base_name="qwen35-4b",
        now=lambda: datetime(2026, 12, 11, 9, 30, 0, tzinfo=UTC),
        sleep=lambda _s: None,
        token=lambda: f"{next(counter):06x}",
        git=lambda _repo: ("g" * 40, False),
        image_id=lambda: "sha256:img",
    )


@pytest.fixture
def base_rows_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the pinned ms-swift handles micro-batches that mix voice and base rows, so tests
    of plain OPSD with ``opsd/base.jsonl`` run. Refusal tests re-break it (``break_mixed_base``)."""
    monkeypatch.setattr(swift_compat, "MIXED_BASE_BROKEN", frozenset())

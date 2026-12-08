from __future__ import annotations

from pathlib import Path

import pytest

from cx_voice.common.env import Settings
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.tracking import Tracker


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read the developer's real repo .env or tracking env."""
    monkeypatch.chdir(tmp_path)
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": "hf_secret_token",
            "hf_org": "acme",
            "mlflow_tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
        }
    )


@pytest.fixture
def tracker(settings: Settings, tmp_path: Path) -> Tracker:
    return Tracker(settings, artifact_location=str(tmp_path / "artifacts"))


@pytest.fixture
def lineage() -> LineageRecord:
    return LineageRecord(
        dataset_repo="acme/cx-voice-data",
        dataset_revision="d" * 40,
        base_model="Qwen/Qwen3.5-4B",
        base_revision="b" * 40,
        config_hash="abc123",
        ms_swift_commit="m" * 40,
        image_digest="sha256:1",
        seed=42,
        git_sha="g" * 40,
        git_dirty=False,
    )

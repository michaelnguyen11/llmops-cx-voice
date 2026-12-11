from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from train_fakes import FakeHub

from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker
from cx_voice.data.cli_ops import DEFAULT_CONFIG
from cx_voice.ops.queue import DONE, Job, JobQueue
from cx_voice.train.run import RunDeps

REPO = Path(__file__).resolve().parents[2]
SECRET = "hf_secret_token_value"


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID", "CXV_SESSION"):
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
        base_name="qwen35-4b",
        now=lambda: datetime(2026, 12, 11, 9, 30, 0, tzinfo=UTC),
        sleep=lambda _s: None,
        token=lambda: f"{next(counter):06x}",
        git=lambda _repo: ("g" * 40, False),
        image_id=lambda: "sha256:img",
    )


def complete_job(
    deps: RunDeps, run_dir: Path, job_id: str, status: str = DONE, *, write_output: bool = True
) -> Job:
    """Mark the queued job finished and, for ``done``, leave what ms-swift would leave."""
    job = deps.queue.status(job_id)
    job.status, job.submitted_at, job.started_at, job.finished_at = status, 90.0, 100.0, 160.0
    job.peak_used_gb, job.min_available_gb = 50.0, 20.0
    deps.queue._save(job)
    if status == DONE and write_output:
        out = run_dir / "output"
        ckpt = out / "checkpoint-20"
        (ckpt / "global_step20").mkdir(parents=True)
        for name in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state_0.pth",
            "global_step20/zero.pt",
        ):
            (ckpt / name).write_text(name)
        history = [
            {"loss": 2.0, "step": 5},
            {"eval_loss": 1.7, "step": 10},
            {"loss": 1.5, "step": 20},
            {"eval_loss": 1.4, "step": 20},
        ]
        rec = {
            "last_model_checkpoint": str(ckpt),
            "best_model_checkpoint": None,
            "best_metric": None,
            "global_step": 20,
            "log_history": history,
            "memory": {"device:0": "12.30GiB"},
        }
        (out / "logging.jsonl").write_text(
            json.dumps({"loss": 2.0}) + "\n" + json.dumps(rec) + "\n"
        )
    return job

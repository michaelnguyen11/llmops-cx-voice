"""Run context tags and the experiment guard (every MLflow run is findable by session/task/PR)."""

from __future__ import annotations

import logging

import pytest

from cx_voice.common.env import Settings, context_tags
from cx_voice.common.tracking import Tracker, TrackingError
from cx_voice.ops.launcher import capture_job_vars
from cx_voice.ops.queue import Job, job_tags

CTX = {"CXV_SESSION": "data-followups", "CXV_TASK": "1.5", "CXV_PR": "60"}
TAGS = {"cxv.session": "data-followups", "cxv.task": "1.5", "cxv.pr": "60"}


def test_context_tags_from_env_skip_blank_and_unset() -> None:
    assert context_tags(CTX) == TAGS
    assert context_tags({"CXV_SESSION": "  ", "CXV_TASK": "1.5"}) == {"cxv.task": "1.5"}
    assert context_tags({}) == {}
    assert len(context_tags({"CXV_PR": "x" * 1000})["cxv.pr"]) == 250


def test_every_run_kind_carries_the_context(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k, v in CTX.items():
        monkeypatch.setenv(k, v)
    runs = [
        tracker.create_child_run("child", tags={"cxv.kind": "data_build"}),
        tracker.start_cycle("cycle"),
        tracker.create_gpu_job_run("job1"),
    ]
    for rid in runs:
        tags = tracker.client.get_run(rid).data.tags
        assert {k: tags.get(k) for k in TAGS} == TAGS
    assert tracker.client.get_run(runs[0]).data.tags["cxv.kind"] == "data_build"


def test_explicit_tags_win_over_the_env(tracker: Tracker, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CXV_TASK", "1.5")
    rid = tracker.create_child_run("child", tags={"cxv.task": "G.5"})
    assert tracker.client.get_run(rid).data.tags["cxv.task"] == "G.5"


def test_no_context_no_tags(tracker: Tracker) -> None:
    tags = tracker.client.get_run(tracker.create_child_run("child")).data.tags
    assert not set(TAGS) & set(tags)


def _settings(tmp: object, name: str) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": "t",
            "hf_org": "o",
            "mlflow_tracking_uri": f"sqlite:///{tmp}/mlflow.db",
            "mlflow_experiment_name": name,
        }
    )


def test_default_experiment_is_refused(tmp_path: object) -> None:
    t = Tracker(_settings(tmp_path, "Default"))
    with pytest.raises(TrackingError, match="Default"):
        t.create_child_run("x")
    assert t.client.search_runs(["0"]) == []


def test_another_experiment_warns(tmp_path: object, caplog: pytest.LogCaptureFixture) -> None:
    t = Tracker(_settings(tmp_path, "scratch"))
    with caplog.at_level(logging.WARNING, logger="cx_voice.common.tracking"):
        t.create_child_run("x")
    assert "not 'cx-voice'" in caplog.text


def test_queue_jobs_carry_the_submitting_context() -> None:
    env = capture_job_vars({**CTX, "HF_TOKEN": "secret", "PATH": "/bin"})
    assert env == CTX
    job = Job(job_id="j1", command=["true"], env=env)
    tags = job_tags(job)
    assert {k: tags[k] for k in TAGS} == TAGS
    assert tags["cxv.queue.job_id"] == "j1"


def test_lookup_then_create_never_reaches_default(tmp_path: object) -> None:
    t = Tracker(_settings(tmp_path, "Default"))
    with pytest.raises(TrackingError, match="Default"):
        t.lookup_experiment_id()
    with pytest.raises(TrackingError, match="Default"):
        t.create_child_run("x")
    assert t.client.search_runs(["0"]) == []


def test_a_cached_default_id_is_refused(tracker: Tracker) -> None:
    """The id branch: even a resolved id ``0`` (a renamed Default) is never used."""
    tracker._experiment_id = "0"
    with pytest.raises(TrackingError, match="id 0"):
        tracker.create_child_run("x")
    with pytest.raises(TrackingError, match="id 0"):
        tracker.lookup_experiment_id()


def test_a_job_run_takes_the_job_context_not_the_worker_env(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CXV_SESSION", "worker-session")
    monkeypatch.setenv("CXV_PR", "99")
    job_env = {"CXV_SESSION": "submitter", "CXV_TASK": "1.5"}
    rid = tracker.create_gpu_job_run("j1", None, context_tags(job_env))
    tags = tracker.client.get_run(rid).data.tags
    assert tags["cxv.session"] == "submitter" and tags["cxv.task"] == "1.5"
    assert "cxv.pr" not in tags


def test_traces_carry_the_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from cx_voice.common import judge_trace

    seen: dict[str, object] = {}

    class Client:
        def start_trace(self, name: str, **kw: object) -> object:
            seen.update(kw)
            return type("S", (), {"trace_id": "t1"})()

        def end_trace(self, *a: object, **kw: object) -> None:
            pass

    monkeypatch.setenv("CXV_TASK", "1.5")
    sink = judge_trace.MlflowTraceSink("1", "r")
    sink._client = Client()  # type: ignore[assignment]
    sink.emit(
        "judge.score_turn", inputs={}, outputs={}, attributes={}, tags={"k": "v"},
        start_ns=0, end_ns=1, ok=True,
    )  # fmt: skip
    assert seen["tags"] == {"cxv.task": "1.5", "k": "v"}

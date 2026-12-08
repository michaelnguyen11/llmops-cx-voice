from __future__ import annotations

import pytest

from cx_voice.common.env import Settings
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.tracking import (
    PARENT_RUN_ENV,
    Tracker,
    TrackingError,
    TrackingServerError,
    check_alias_caller,
    child_env,
    flatten_params,
)

CFG = {"model": "Qwen/Qwen3.5-4B", "lora": {"rank": 16, "targets": ["q", "v"]}}


def test_check_server_ok(tracker: Tracker) -> None:
    tracker.check_server()


def test_check_server_unreachable_no_credentials() -> None:
    s = Settings.model_validate(
        {
            "hf_token": "t",
            "hf_org": "o",
            "mlflow_tracking_uri": "http://127.0.0.1:9",
            "mlflow_tracking_username": "user1",
            "mlflow_tracking_password": "pw-secret",
        }
    )
    with pytest.raises(TrackingServerError) as e:
        Tracker(s).check_server(timeout_s=1)
    assert "pw-secret" not in str(e.value) and "user1" not in str(e.value)


def test_flatten_params() -> None:
    assert flatten_params(CFG) == {
        "model": "Qwen/Qwen3.5-4B",
        "lora.rank": "16",
        "lora.targets": '["q", "v"]',
    }


def test_run_logs_config_lineage_and_finishes(tracker: Tracker, lineage: LineageRecord) -> None:
    with tracker.run("sft", CFG, lineage) as rid:
        pass
    run = tracker.client.get_run(rid)
    assert run.info.status == "FINISHED"
    assert run.data.params["lora.rank"] == "16"
    assert run.data.params["lineage.seed"] == "42"
    assert len(run.data.tags["config_hash"]) == 16
    names = {a.path for a in tracker.client.list_artifacts(rid)}
    assert {"resolved.yaml", "lineage.json", "lineage.md"} <= names


def test_run_marks_failed_on_exception(tracker: Tracker) -> None:
    with pytest.raises(RuntimeError, match="boom"), tracker.run("sft", CFG) as rid:
        raise RuntimeError("boom")
    assert tracker.client.get_run(rid).info.status == "FAILED"


def test_child_run_parent_explicit_and_env(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tracker.start_cycle("cycle-1")
    with tracker.run("sft", CFG, parent_run_id=parent) as a:
        pass
    assert tracker.client.get_run(a).data.tags["mlflow.parentRunId"] == parent
    monkeypatch.setenv(PARENT_RUN_ENV, parent)
    b = tracker.create_child_run("opd")
    assert tracker.client.get_run(b).data.tags["mlflow.parentRunId"] == parent
    with pytest.raises(TrackingError):
        tracker.create_child_run("x", parent_run_id="does-not-exist")


def test_child_env() -> None:
    assert child_env("r1")["MLFLOW_RUN_ID"] == "r1"


def test_register_idempotent_per_sha(tracker: Tracker, lineage: LineageRecord) -> None:
    v1 = tracker.register_version("qwen35-4b", "acme/cx-voice-qwen35-4b", "sha1", lineage, "card")
    again = tracker.register_version(
        "qwen35-4b", "acme/cx-voice-qwen35-4b", "sha1", lineage, "card"
    )
    v2 = tracker.register_version("qwen35-4b", "acme/cx-voice-qwen35-4b", "sha2", lineage, "card")
    assert (v1, again, v2) == ("1", "1", "2")
    tracker.set_alias("qwen35-4b", "candidate", v1, caller="gate")
    r = tracker.resolve_alias("qwen35-4b", "candidate")
    assert (r.hub_repo, r.hub_revision, r.hub_tag) == ("acme/cx-voice-qwen35-4b", "sha1", None)
    assert tracker.get_alias("qwen35-4b", "candidate") == "1"


def test_register_hub_tag_validated(tracker: Tracker, lineage: LineageRecord) -> None:
    with pytest.raises(ValueError):
        tracker.register_version("b", "o/r", "sha", lineage, "c", hub_tag="latest")
    with pytest.raises(ValueError):
        tracker.register_version("b", "o/r", "", lineage, "c")
    v = tracker.register_version("b", "o/r", "sha", lineage, "c", hub_tag="v1")
    tracker.set_alias("b", "uat", v, caller="serve")
    assert tracker.resolve_alias("b", "uat").hub_tag == "v1"


def test_alias_guard() -> None:
    check_alias_caller("candidate", "gate")
    check_alias_caller("uat", "serve")
    check_alias_caller("champion", "serve")
    with pytest.raises(PermissionError):
        check_alias_caller("uat", "gate")
    with pytest.raises(PermissionError):
        check_alias_caller("candidate", "serve")
    with pytest.raises(PermissionError):
        check_alias_caller("candidate", "train")
    with pytest.raises(ValueError):
        check_alias_caller("prod", "gate")


def test_alias_exists_false_never_raises_when_absent(
    tracker: Tracker, lineage: LineageRecord
) -> None:
    assert tracker.alias_exists("nomodel", "uat") is False  # model missing
    v = tracker.register_version("m", "o/r", "sha", lineage, "c")
    assert tracker.alias_exists("m", "uat") is False  # alias missing
    assert tracker.get_alias("m", "uat") is None
    tracker.set_alias("m", "uat", v, caller="serve")
    assert tracker.alias_exists("m", "uat") is True


def test_alias_exists_raises_typed_when_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    s = Settings.model_validate(
        {"hf_token": "t", "hf_org": "o", "mlflow_tracking_uri": "http://127.0.0.1:9"}
    )
    with pytest.raises(TrackingServerError):
        Tracker(s).alias_exists("m", "uat")

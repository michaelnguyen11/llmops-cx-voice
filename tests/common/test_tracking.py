from __future__ import annotations

import os

import pytest
from pydantic import SecretStr

from cx_voice.common.env import Settings
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.tracking import (
    PARENT_RUN_ENV,
    Tracker,
    TrackingError,
    TrackingServerError,
    check_alias_caller,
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
    msg = str(e.value)
    assert "pw-secret" not in msg and "user1" not in msg and "127.0.0.1" not in msg


def test_flatten_params() -> None:
    assert flatten_params(CFG) == {
        "model": "Qwen/Qwen3.5-4B",
        "lora.rank": "16",
        "lora.targets": '["q", "v"]',
    }


def test_run_logs_config_lineage_and_finishes(tracker: Tracker, lineage: LineageRecord) -> None:
    with tracker.run("sft", CFG, lineage.config_hash, lineage) as rid:
        pass
    run = tracker.client.get_run(rid)
    assert run.info.status == "FINISHED"
    assert run.data.params["lora.rank"] == "16"
    assert run.data.params["lineage.seed"] == "42"
    assert run.data.tags["config_hash"] == lineage.config_hash
    names = {a.path for a in tracker.client.list_artifacts(rid)}
    assert {"resolved.yaml", "lineage.json", "lineage.md"} <= names


def test_run_marks_failed_on_exception(tracker: Tracker) -> None:
    with pytest.raises(RuntimeError, match="boom"), tracker.run("sft", CFG, "h" * 12) as rid:
        raise RuntimeError("boom")
    assert tracker.client.get_run(rid).info.status == "FAILED"


def test_child_run_parent_explicit_and_env(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tracker.start_cycle("cycle-1")
    with tracker.run("sft", CFG, "h" * 12, parent_run_id=parent) as a:
        pass
    assert tracker.client.get_run(a).data.tags["mlflow.parentRunId"] == parent
    monkeypatch.setenv(PARENT_RUN_ENV, parent)
    b = tracker.create_child_run("opd")
    assert tracker.client.get_run(b).data.tags["mlflow.parentRunId"] == parent
    with pytest.raises(TrackingError):
        tracker.create_child_run("x", parent_run_id="does-not-exist")


def test_child_run_can_ignore_the_env_parent(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_parent, own = tracker.start_cycle("env-cycle"), tracker.start_cycle("own-cycle")
    monkeypatch.setenv(PARENT_RUN_ENV, env_parent)
    top = tracker.create_child_run("stock", inherit_env=False)
    assert "mlflow.parentRunId" not in tracker.client.get_run(top).data.tags
    child = tracker.create_child_run("l2", own, inherit_env=False)
    assert tracker.client.get_run(child).data.tags["mlflow.parentRunId"] == own


def test_run_rejects_hash_mismatch(tracker: Tracker, lineage: LineageRecord) -> None:
    with pytest.raises(ValueError), tracker.run("sft", CFG, "other", lineage):
        pass


def test_container_env_and_fail_run_if_running(tracker: Tracker) -> None:
    rid = tracker.create_child_run("swift")
    env = tracker.container_env(rid)
    assert env == {"MLFLOW_RUN_ID": rid, "MLFLOW_EXPERIMENT_NAME": "cx-voice"}
    assert tracker.fail_run_if_running(rid) is True
    assert tracker.client.get_run(rid).info.status == "FAILED"
    done = tracker.create_child_run("ok")
    tracker.finish_run(done)
    assert tracker.fail_run_if_running(done) is False
    assert tracker.client.get_run(done).info.status == "FINISHED"


def test_credential_env_scoped_not_global(
    tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    s = tracker.settings.model_copy(
        update={
            "mlflow_tracking_username": SecretStr("u"),
            "mlflow_tracking_password": SecretStr("pw-secret"),
        }
    )
    t = Tracker(s, artifact_location=str(tracker._artifact_location))
    t.start_cycle("c")
    assert "MLFLOW_TRACKING_PASSWORD" not in os.environ
    assert t.credential_env()["MLFLOW_TRACKING_PASSWORD"] == "pw-secret"


APPROVED = {"cxv.dataset_approved": "true"}


def test_register_idempotent_per_sha(tracker: Tracker, lineage: LineageRecord) -> None:
    v1 = tracker.register_version(
        "qwen35-4b", "acme/cx-voice-qwen35-4b", "sha1", lineage, "card", train_tags=APPROVED
    )
    again = tracker.register_version(
        "qwen35-4b", "acme/cx-voice-qwen35-4b", "sha1", lineage, "card"
    )
    v2 = tracker.register_version("qwen35-4b", "acme/cx-voice-qwen35-4b", "sha2", lineage, "card")
    assert (v1, again, v2) == ("1", "1", "2")
    tracker.set_alias("qwen35-4b", "candidate", v1, caller="gate")
    tags = tracker.get_version("qwen35-4b", v1).tags
    assert (tags["hub_repo"], tags["hub_revision"]) == ("acme/cx-voice-qwen35-4b", "sha1")
    assert "hub_tag" not in tags
    assert tracker.get_alias("qwen35-4b", "candidate") == "1"


def test_register_hub_tag_validated(tracker: Tracker, lineage: LineageRecord) -> None:
    with pytest.raises(ValueError):
        tracker.register_version("b", "o/r", "sha", lineage, "c", hub_tag="latest")
    with pytest.raises(ValueError):
        tracker.register_version("b", "o/r", "", lineage, "c")
    v = tracker.register_version("b", "o/r", "sha", lineage, "c", hub_tag="v1", train_tags=APPROVED)
    tracker.set_alias("b", "uat", v, caller="serve")
    assert tracker.get_alias("b", "uat") == v
    assert tracker.get_version("b", v).tags["hub_tag"] == "v1"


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
    v = tracker.register_version("m", "o/r", "sha", lineage, "c", train_tags=APPROVED)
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


@pytest.mark.parametrize(
    "tag", ["cxv.experiment_only=true", "cxv.dataset_approved=false", "cxv.dataset_partial=true"]
)
def test_set_alias_refuses_experiment_parent(
    tracker: Tracker, lineage: LineageRecord, monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    """The register run is a child of the training parent (CXV_PARENT_RUN_ID): refused."""
    from cx_voice.common.tracking import PromotionRefused

    key, value = tag.split("=")
    parent = tracker.start_cycle("train-parent")
    tracker.set_tags(parent, {key: value})
    monkeypatch.setenv("CXV_PARENT_RUN_ID", parent)
    v = tracker.register_version("exp", "o/r", "shaX", lineage, "c")
    with pytest.raises(PromotionRefused):
        tracker.set_alias("exp", "candidate", v, caller="gate")
    assert tracker.get_alias("exp", "candidate") is None


def test_set_alias_refuses_experiment_source_run_and_allows_clean(
    tracker: Tracker, lineage: LineageRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.common.tracking import PromotionRefused

    v = tracker.register_version("exp2", "o/r", "shaY", lineage, "c")
    run_id = tracker.client.get_model_version("cx-voice-exp2", v).run_id
    tracker.set_tags(run_id, {"cxv.experiment_only": "true"})
    with pytest.raises(PromotionRefused):
        tracker.set_alias("exp2", "uat", v, caller="serve")
    # approval on the parent alone never counts: it must be on the register run itself
    parent = tracker.start_cycle("ok-parent")
    tracker.set_tags(parent, {"cxv.dataset_approved": "true", "cxv.dataset_partial": "false"})
    monkeypatch.setenv("CXV_PARENT_RUN_ID", parent)
    v2 = tracker.register_version("exp2", "o/r", "shaZ", lineage, "c")
    with pytest.raises(PromotionRefused, match="register run"):
        tracker.set_alias("exp2", "uat", v2, caller="serve")
    v3 = tracker.register_version("exp2", "o/r", "shaW", lineage, "c", train_tags=APPROVED)
    tracker.set_alias("exp2", "uat", v3, caller="serve")
    assert tracker.get_alias("exp2", "uat") == v3


def test_set_alias_fails_closed_without_parent_or_approval(
    tracker: Tracker, lineage: LineageRecord
) -> None:
    from cx_voice.common.tracking import PromotionRefused

    v = tracker.register_version("fc", "o/r", "shaA", lineage, "c")  # no parent, no train_tags
    with pytest.raises(PromotionRefused, match="dataset_approved=true"):
        tracker.set_alias("fc", "candidate", v, caller="gate")
    with pytest.raises(PromotionRefused):
        tracker.set_alias("fc", "uat", "99", caller="serve")  # unknown version: unreadable
    assert tracker.get_alias("fc", "candidate") is None


def test_register_train_tags_make_version_promotable(
    tracker: Tracker, lineage: LineageRecord
) -> None:
    from cx_voice.common.tracking import PromotionRefused

    ok = tracker.register_version("tt", "o/r", "shaB", lineage, "c", train_tags=APPROVED)
    tracker.set_alias("tt", "candidate", ok, caller="gate")
    assert tracker.get_alias("tt", "candidate") == ok
    bad = tracker.register_version(
        "tt",
        "o/r",
        "shaC",
        lineage,
        "c",
        train_tags={"cxv.dataset_approved": "true", "cxv.dataset_partial": "true"},
    )
    with pytest.raises(PromotionRefused):
        tracker.set_alias("tt", "uat", bad, caller="serve")


def test_train_tags_restricted_to_known_keys(tracker: Tracker, lineage: LineageRecord) -> None:
    with pytest.raises(ValueError, match="mlflow.parentRunId"):
        tracker.register_version(
            "k", "o/r", "shaK", lineage, "c", train_tags={"mlflow.parentRunId": "x"}
        )
    ok = {**APPROVED, "cxv.train.run_id": "sft-20261211T000000Z-abcdef"}
    assert tracker.register_version("k", "o/r", "shaK", lineage, "c", train_tags=ok)


def test_register_failure_ends_register_run_failed(
    tracker: Tracker, lineage: LineageRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("registry down")

    monkeypatch.setattr(tracker.client, "create_model_version", boom)
    with pytest.raises(TrackingError):
        tracker.register_version("rf", "o/r", "shaF1234", lineage, "c", train_tags=APPROVED)
    runs = tracker.client.search_runs(
        [tracker.experiment_id()], filter_string="tags.`mlflow.runName` = 'register-shaF1234'"
    )
    assert len(runs) == 1 and runs[0].info.status == "FAILED"


def test_promotion_check_reraises_server_errors(
    tracker: Tracker, lineage: LineageRecord, monkeypatch: pytest.MonkeyPatch
) -> None:
    v = tracker.register_version("se", "o/r", "shaS", lineage, "c", train_tags=APPROVED)

    def down(*_a: object, **_k: object) -> None:
        raise ConnectionError("connection refused")  # what a real outage raises

    monkeypatch.setattr(tracker.client, "search_experiments", down)
    monkeypatch.setattr(tracker.client, "get_model_version", down)
    with pytest.raises(TrackingServerError):
        tracker.set_alias("se", "uat", v, caller="serve")


def test_check_promotable_is_the_public_set_alias_check(
    tracker: Tracker, lineage: LineageRecord
) -> None:
    from cx_voice.common.tracking import PromotionRefused

    bad = tracker.register_version("pp", "o/r", "shaP1", lineage, "c")
    with pytest.raises(PromotionRefused, match="dataset_approved=true"):
        tracker.check_promotable("pp", bad, "candidate")
    ok = tracker.register_version("pp", "o/r", "shaP2", lineage, "c", train_tags=APPROVED)
    tracker.check_promotable("pp", ok, "candidate")
    assert tracker.get_alias("pp", "candidate") is None  # a check never sets an alias


def test_set_version_tags_allowlist_and_find_versions(
    tracker: Tracker, lineage: LineageRecord
) -> None:
    v = tracker.register_version("vt", "o/r", "shaV1", lineage, "c", train_tags=APPROVED)
    tracker.set_version_tags("vt", v, {"hub_tag": "v3", "hub_model_revision": "abc123"})
    assert tracker.find_versions_by_tag("vt", "hub_tag", "v3") == [int(v)]
    assert tracker.find_versions_by_tag("vt", "hub_tag", "v4") == []
    info = tracker.get_version("vt", v)
    assert info.tags["hub_model_revision"] == "abc123"
    assert info.tags["hub_revision"] == "shaV1"  # the adapter commit is untouched
    assert info.run_id


@pytest.mark.parametrize(
    "tags",
    [
        {"hub_repo": "evil/repo"},
        {"hub_revision": "x"},
        {"cxv.dataset_approved": "true"},
        {"hub_tag": "v3", "approved": "true"},
    ],
)
def test_set_version_tags_refuses_other_keys(
    tracker: Tracker, lineage: LineageRecord, tags: dict[str, str]
) -> None:
    v = tracker.register_version("vt2", "o/r", "shaV2", lineage, "c")
    with pytest.raises(ValueError, match="may only set"):
        tracker.set_version_tags("vt2", v, tags)
    assert tracker.get_version("vt2", v).tags.get("hub_tag") is None


@pytest.mark.parametrize("bad", ["v3b", "3", "v3-approved", "eval-v1", ""])
def test_set_version_tags_validates_hub_tag(
    tracker: Tracker, lineage: LineageRecord, bad: str
) -> None:
    v = tracker.register_version("vt3", "o/r", "shaV3", lineage, "c")
    with pytest.raises(ValueError):
        tracker.set_version_tags("vt3", v, {"hub_tag": bad})


def test_set_version_tags_accepts_the_gate_keys_and_overwrites(
    tracker: Tracker, lineage: LineageRecord
) -> None:
    from cx_voice.common.tracking import VERSION_TAG_KEYS

    assert {
        "cxv.train.run_id", "cxv.adapter_path", "cxv.filter_version",
        "cxv.gate.run_id", "hub_tag", "hub_model_revision",
    } == VERSION_TAG_KEYS  # fmt: skip
    v = tracker.register_version("vt4", "o/r", "shaV4", lineage, "c")
    tags = {
        "cxv.train.run_id": "sft-1",
        "cxv.adapter_path": "runs/sft-1",
        "cxv.filter_version": "of-7",
        "cxv.gate.run_id": "g1",
    }
    tracker.set_version_tags("vt4", v, tags)
    tracker.set_version_tags("vt4", v, {"cxv.filter_version": "of-8"})  # no unchanged-value check
    got = tracker.get_version("vt4", v).tags
    assert got["cxv.filter_version"] == "of-8" and got["cxv.adapter_path"] == "runs/sft-1"

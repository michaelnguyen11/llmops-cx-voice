import json
from pathlib import Path

import mlflow
import pytest

from cx_voice.common.config import LoraConfig, config_hash
from cx_voice.common.env import Settings, load_settings
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.tracking import (
    PARENT_RUN_ENV,
    PARENT_TAG,
    Tracker,
    TrackingError,
    TrackingServerError,
    pseudonymize,
)


def make_settings(uri: str, **extra: str) -> Settings:
    env = {"HF_TOKEN": "t", "HF_ORG": "acme", "MLFLOW_TRACKING_URI": uri, **extra}
    return load_settings(environ=env)


def local_uri(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


@pytest.fixture
def tr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tracker:
    monkeypatch.delenv(PARENT_RUN_ENV, raising=False)
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    return Tracker(make_settings(local_uri(tmp_path)), str(tmp_path / "art"))


def lineage() -> LineageRecord:
    return LineageRecord(
        dataset_repo="acme/cx-voice-data",
        dataset_revision="abc123def4567890",
        base_model="m",
        base_revision="x",
        config_hash="h",
        seed=1,
    )


def test_cycle_and_child_runs(tr: Tracker) -> None:
    cfg = LoraConfig()
    cycle = tr.start_cycle("cycle-1", {"lora": cfg})
    child = tr.start_run("sft", {"lora": cfg}, lineage(), parent_run_id=cycle)
    run = tr.client.get_run(child)
    assert run.data.tags[PARENT_TAG] == cycle
    assert run.data.tags["config_hash"] == config_hash(cfg)
    assert run.data.params["lora.r"] == "64"
    assert tr.client.get_run(cycle).data.tags["job_type"] == "cycle"
    arts = {a.path for a in tr.client.list_artifacts(child)}
    assert {"resolved_config.yaml", "lineage.json"} <= arts
    tr.finish_run(child)
    assert tr.client.get_run(child).info.status == "FINISHED"


def test_experiment_name_from_settings(tmp_path: Path) -> None:
    t = Tracker(
        make_settings(local_uri(tmp_path), MLFLOW_EXPERIMENT_NAME="exp-x"), str(tmp_path / "art")
    )
    rid = t.start_cycle("c")
    exp = t.client.get_experiment(t.client.get_run(rid).info.experiment_id)
    assert exp.name == "exp-x"


def test_child_parent_from_env_in_other_process(
    tr: Tracker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cycle = tr.start_cycle("c")
    monkeypatch.setenv(PARENT_RUN_ENV, cycle)
    other = Tracker(make_settings(local_uri(tmp_path)), str(tmp_path / "art"))
    child = other.start_run("opd", {"lora": LoraConfig()})
    assert other.client.get_run(child).data.tags[PARENT_TAG] == cycle
    explicit = other.start_run("sft", {"lora": LoraConfig()}, parent_run_id=cycle)
    assert other.client.get_run(explicit).data.tags[PARENT_TAG] == cycle


def test_no_parent_means_top_level(tr: Tracker) -> None:
    rid = tr.start_run("eval", {"lora": LoraConfig()})
    assert PARENT_TAG not in tr.client.get_run(rid).data.tags


def test_unknown_parent_raises(tr: Tracker) -> None:
    with pytest.raises(TrackingError, match="parent run lookup"):
        tr.start_run("sft", {"lora": LoraConfig()}, parent_run_id="deadbeef")


def test_run_context_marks_failed(tr: Tracker) -> None:
    holder: list[str] = []
    with pytest.raises(ValueError), tr.run("sft", {"lora": LoraConfig()}) as rid:
        holder.append(rid)
        raise ValueError("boom")
    assert tr.client.get_run(holder[0]).info.status == "FAILED"


def test_log_dataset_source_and_approved(tr: Tracker) -> None:
    rid = tr.start_run("dataset-build", {"lora": LoraConfig()})
    tr.log_dataset(rid, "acme/cx-voice-data", "v3", "abc123def4567890")
    tr.mark_approved(rid)
    run = tr.client.get_run(rid)
    ds = run.inputs.dataset_inputs[0].dataset
    assert ds.source_type == "hugging_face"
    assert "acme/cx-voice-data" in ds.source and "v3" in ds.source
    assert run.data.tags["approved"] == "true"
    assert run.data.tags["dataset_ref"] == "hf://datasets/acme/cx-voice-data@abc123def4567890"
    assert {a.path for a in tr.client.list_artifacts(rid)} <= {"resolved_config.yaml"}


def test_registry_version_has_no_weights(tr: Tracker) -> None:
    v1 = tr.register_model_version("ozzy", "acme/cx-voice-ozzy", "v1", "sha1", lineage(), "# c\n")
    v2 = tr.register_model_version("ozzy", "acme/cx-voice-ozzy", "v2", "sha2", lineage(), "# d\n")
    assert (v1, v2) == ("1", "2")
    mv = tr.client.get_model_version("cx-voice-ozzy", v2)
    assert mv.tags["hub_tag"] == "v2" and mv.tags["hub_revision"] == "sha2"
    assert mv.run_id is not None
    files = [a.path for a in tr.client.list_artifacts(mv.run_id, "manifest")]
    assert sorted(files) == ["manifest/MODEL_CARD.md", "manifest/lineage.json"]
    assert len(tr.client.search_registered_models()) == 1
    path = mlflow.artifacts.download_artifacts(f"runs:/{mv.run_id}/manifest/lineage.json")
    manifest = json.loads(Path(path).read_text())
    assert manifest["hub_uri"] == "hf://acme/cx-voice-ozzy@sha2"
    assert manifest["lineage"]["dataset_repo"] == "acme/cx-voice-data"


def test_alias_guard_and_set(tr: Tracker) -> None:
    tr.register_model_version("ozzy", "acme/m", "v1", "s", lineage(), "c")
    name = "cx-voice-ozzy"
    with pytest.raises(PermissionError):
        tr.set_alias(name, "champion", "1", caller="uat-app")
    with pytest.raises(ValueError):
        tr.set_alias(name, "approved", "1", caller="gate")
    with pytest.raises(ValueError):
        tr.set_alias(name, "latest", "1", caller="serve")
    tr.set_alias(name, "candidate", "1", caller="gate")
    tr.set_alias(name, "champion", "1", caller="serve")
    assert int(tr.client.get_model_version_by_alias(name, "champion").version) == 1
    assert int(tr.client.get_model_version_by_alias(name, "candidate").version) == 1


def test_judged_pair_trace(tr: Tracker) -> None:
    tid = tr.trace_judged_pair(
        prompt="hi",
        response_a="a",
        response_b="b",
        verdict="A",
        rationale="warmer",
        judge_model="judge-1",
    )
    trace = tr.client.get_trace(tid)
    span = trace.data.spans[0]
    assert span.inputs["prompt"] == "hi"
    assert span.outputs == {"verdict": "A", "rationale": "warmer"}
    assert trace.info.tags["kind"] == "l2_judged_pair"


def test_uat_decision_attaches_human_feedback(tr: Tracker) -> None:
    rev = pseudonymize("jane@example.com", "salt")
    tid = tr.trace_uat_decision(
        prompt="q", response="r", decision="approve", reviewer_id=rev, rationale="good"
    )
    fb = tr.client.get_trace(tid).info.assessments
    assert len(fb) == 1
    assert fb[0].value == "approve"
    assert fb[0].source.source_type == "HUMAN"
    assert fb[0].source.source_id == rev and "@" not in rev


def test_uat_rejects_email_reviewer(tr: Tracker) -> None:
    with pytest.raises(ValueError):
        tr.trace_uat_decision(prompt="q", response="r", decision="x", reviewer_id="a@b.c")


def test_check_server_ok_on_local_store(tr: Tracker) -> None:
    tr.check_server()


def test_check_server_unreachable_is_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    t = Tracker(make_settings("http://127.0.0.1:9", MLFLOW_TRACKING_PASSWORD="pw-secret"))
    with pytest.raises(TrackingServerError) as exc:
        t.check_server()
    assert "127.0.0.1:9" in str(exc.value)
    assert "pw-secret" not in str(exc.value)


def test_mid_run_failure_raises_not_skips(tr: Tracker) -> None:
    rid = tr.start_run("sft", {"lora": LoraConfig()})
    tr.client.delete_run(rid)
    with pytest.raises(TrackingError):
        tr.log_dataset(rid, "acme/d", "v1", "abcdef0123456789")

import json
import os
import re
from pathlib import Path

import mlflow
import pytest

from cx_voice.common.config import LoraConfig, config_hash
from cx_voice.common.env import Settings, load_settings
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.tracking import (
    PARENT_RUN_ENV,
    PARENT_TAG,
    ResolvedVersion,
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
    v1 = tr.register_model_version("ozzy", "acme/cx-voice-ozzy", "sha1", lineage(), "# c\n")
    v2 = tr.register_model_version(
        "ozzy", "acme/cx-voice-ozzy", "sha2", lineage(), "# d\n", hub_tag="v2"
    )
    assert (v1, v2) == ("1", "2")
    mv = tr.client.get_model_version("cx-voice-ozzy", v2)
    assert mv.tags["hub_tag"] == "v2" and mv.tags["hub_revision"] == "sha2"
    assert "hub_tag" not in tr.client.get_model_version("cx-voice-ozzy", v1).tags
    assert mv.run_id is not None
    files = [a.path for a in tr.client.list_artifacts(mv.run_id, "manifest")]
    assert sorted(files) == ["manifest/MODEL_CARD.md", "manifest/lineage.json"]
    assert len(tr.client.search_registered_models()) == 1
    path = mlflow.artifacts.download_artifacts(f"runs:/{mv.run_id}/manifest/lineage.json")
    manifest = json.loads(Path(path).read_text())
    assert manifest["hub_uri"] == "hf://acme/cx-voice-ozzy@sha2"
    assert manifest["lineage"]["dataset_repo"] == "acme/cx-voice-data"


def test_register_is_idempotent_per_revision(tr: Tracker) -> None:
    first = tr.register_model_version("ozzy", "acme/m", "sha1", lineage(), "c")
    again = tr.register_model_version("ozzy", "acme/m", "sha1", lineage(), "c")
    other = tr.register_model_version("ozzy", "acme/m", "sha2", lineage(), "c")
    assert (first, again, other) == ("1", "1", "2")
    assert len(tr.client.search_model_versions("name='cx-voice-ozzy'")) == 2


def test_register_requires_revision_and_valid_tag(tr: Tracker) -> None:
    with pytest.raises(ValueError):
        tr.register_model_version("ozzy", "acme/m", "", lineage(), "c")
    with pytest.raises(ValueError):
        tr.register_model_version("ozzy", "acme/m", "s", lineage(), "c", hub_tag="latest")


def test_publish_tags_same_version_and_lookup(tr: Tracker) -> None:
    v = tr.register_model_version("ozzy", "acme/m", "sha1", lineage(), "c")
    assert tr.version_for_tag("ozzy", "v1") is None
    tr.tag_published("ozzy", v, "v1")
    assert tr.version_for_tag("ozzy", "v1") == v
    tr.tag_published("ozzy", v, "v1")  # same version again is fine
    v2 = tr.register_model_version("ozzy", "acme/m", "sha2", lineage(), "c")
    with pytest.raises(TrackingError, match="already belongs"):
        tr.tag_published("ozzy", v2, "v1")
    with pytest.raises(ValueError):
        tr.tag_published("ozzy", v2, "release-2")


def test_set_version_tags(tr: Tracker) -> None:
    v = tr.register_model_version("ozzy", "acme/m", "sha1", lineage(), "c")
    tr.set_version_tags("ozzy", v, {"approved_by": "qa", "note": "x"})
    tags = tr.client.get_model_version("cx-voice-ozzy", v).tags
    assert tags["approved_by"] == "qa" and tags["note"] == "x"


def test_resolve_alias_returns_hub_coordinates(tr: Tracker) -> None:
    v = tr.register_model_version("ozzy", "acme/m", "sha1", lineage(), "c")
    tr.set_alias("ozzy", "candidate", v, caller="gate")
    got = tr.resolve_alias("ozzy", "candidate")
    assert got == ResolvedVersion("ozzy", v, "acme/m", "sha1", None)
    tr.tag_published("ozzy", v, "v1")
    assert tr.resolve_alias("ozzy", "candidate").hub_tag == "v1"
    with pytest.raises(TrackingError):
        tr.resolve_alias("ozzy", "champion")
    with pytest.raises(ValueError):
        tr.resolve_alias("ozzy", "latest")


def test_alias_guard_and_set(tr: Tracker) -> None:
    v = tr.register_model_version("ozzy", "acme/m", "s", lineage(), "c")
    name = "cx-voice-ozzy"
    with pytest.raises(PermissionError):
        tr.set_alias("ozzy", "champion", v, caller="uat-app")
    with pytest.raises(ValueError):
        tr.set_alias("ozzy", "approved", v, caller="gate")
    with pytest.raises(ValueError):
        tr.set_alias("ozzy", "latest", v, caller="serve")
    with pytest.raises(PermissionError):
        tr.set_alias("ozzy", "champion", v, caller="gate")
    with pytest.raises(PermissionError):
        tr.set_alias("ozzy", "uat", v, caller="gate")
    with pytest.raises(PermissionError):
        tr.set_alias("ozzy", "candidate", v, caller="serve")
    tr.set_alias("ozzy", "candidate", v, caller="gate")
    tr.set_alias("ozzy", "uat", v, caller="serve")
    tr.set_alias("ozzy", "champion", v, caller="serve")
    for alias in ("candidate", "uat", "champion"):
        assert int(tr.client.get_model_version_by_alias(name, alias).version) == 1


SRC = Path(__file__).resolve().parents[2] / "src"


def _rel(path: Path) -> str:
    return path.relative_to(SRC.parent).as_posix()


def test_alias_setters_only_in_allowed_modules() -> None:
    raw_allowed = {"src/cx_voice/common/tracking.py"}
    alias_allowed = raw_allowed | {
        "src/cx_voice/eval/gate",
        "src/cx_voice/publish/serve",
    }
    bad: list[str] = []
    for path in SRC.rglob("*.py"):
        rel, text = _rel(path), path.read_text()
        if "set_registered_model_alias" in text and rel not in raw_allowed:
            bad.append(f"{rel}: set_registered_model_alias")
        if re.search(r"\bset_alias\(", text) and not (
            rel in raw_allowed or any(rel.startswith(a) for a in alias_allowed)
        ):
            bad.append(f"{rel}: set_alias(")
    assert not bad, f"alias setters outside allowed modules: {bad}"


def test_check_server_restores_http_env(tr: Tracker, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "77")
    seen: dict[str, str | None] = {}
    real = tr.client.search_experiments

    def spy(*a: object, **k: object) -> object:
        seen["retries"] = os.environ.get("MLFLOW_HTTP_REQUEST_MAX_RETRIES")
        seen["timeout"] = os.environ.get("MLFLOW_HTTP_REQUEST_TIMEOUT")
        return real(*a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(tr.client, "search_experiments", spy)
    tr.check_server(timeout_s=5)
    assert seen == {"retries": "0", "timeout": "5"}
    assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ
    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "77"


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
    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "2"


def test_check_server_failure_also_restores_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_TIMEOUT", raising=False)
    t = Tracker(make_settings("http://127.0.0.1:9"))
    with pytest.raises(TrackingServerError):
        t.check_server(timeout_s=1)
    assert "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ
    assert "MLFLOW_HTTP_REQUEST_TIMEOUT" not in os.environ


def test_non_mlflow_exceptions_are_wrapped(tr: Tracker, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(mlflow, "start_span_no_context", boom)
    with pytest.raises(TrackingError, match="trace logging") as exc:
        tr.trace_judged_pair(
            prompt="p", response_a="a", response_b="b", verdict="A", rationale="r", judge_model="j"
        )
    assert isinstance(exc.value.__cause__, OSError)
    monkeypatch.setattr(tr.client, "set_tag", boom)
    with pytest.raises(TrackingError, match="mark_approved"):
        tr.mark_approved("rid")


def test_mid_run_failure_raises_not_skips(tr: Tracker) -> None:
    rid = tr.start_run("sft", {"lora": LoraConfig()})
    tr.client.delete_run(rid)
    with pytest.raises(TrackingError):
        tr.log_dataset(rid, "acme/d", "v1", "abcdef0123456789")

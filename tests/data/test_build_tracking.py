"""MLflow tracking of a data build (task 1.7, FR-D9): a run from the start, traces, prompts.

Real MLflow on a temporary sqlite file; the Hub is the in-memory fake of ``test_publish``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from build_helpers import patch_loaders, write_config
from test_publish import FakeHub  # type: ignore[import-not-found]

from cx_voice.common.env import Settings
from cx_voice.common.judge import (
    CLI_BACKEND,
    CallObserver,
    JudgeError,
    JudgeItem,
    Mode,
    Usage,
    Verdict,
)
from cx_voice.common.judge_cli import JudgeLimitReached
from cx_voice.common.tracking import Tracker
from cx_voice.data import cli_ops
from cx_voice.data import publish as pub

GIT = ("b" * 40, False)
PAYLOAD = {"score": 0.9, "reasons": "ok", "flags": []}


class TracedStub:
    """Scorer scoring 0.9 from 4 threads, reporting every call to its observer."""

    backend = CLI_BACKEND

    def __init__(self, fail: BaseException | None = None) -> None:
        self.observer: CallObserver | None = None
        self.fail = fail
        self.seen: list[JudgeItem] = []

    def one(self, item: JudgeItem) -> Verdict:
        start = time.time_ns()
        v = Verdict(
            item.custom_id,
            PAYLOAD,
            None,
            Usage(5, 0, 0, 20),
            backend=CLI_BACKEND,
            thinking_tokens=3,
        )
        if self.observer is not None:
            self.observer.record(item, v, start_ns=start, attempts=1)
        return v

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
        if self.fail is not None:
            raise self.fail
        self.seen += items
        with ThreadPoolExecutor(4) as pool:
            return {v.custom_id: v for v in pool.map(self.one, items)}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: GIT)


def opts(tmp_path: Path, **kw: Any) -> cli_ops.BuildOptions:
    kw.setdefault("no_publish", True)
    return cli_ops.BuildOptions(write_config(tmp_path), out_dir=tmp_path / "out", **kw)


def build(
    settings: Settings, tracker: Tracker, o: cli_ops.BuildOptions, scorer: Any, **kw: Any
) -> tuple[int, dict[str, Any], list[str]]:
    seen: list[str] = []
    code, out = cli_ops.run_build(
        settings, o, seen.append, tracker=tracker, scorer=scorer, analyzer=lambda t: [], **kw
    )
    return code, out, seen


def runs(tracker: Tracker) -> list[Any]:
    return list(tracker.client.search_runs([tracker.experiment_id()]))


def traces(tracker: Tracker) -> list[Any]:
    return list(tracker.client.search_traces(locations=[tracker.experiment_id()]))


def test_no_publish_build_has_a_run_with_params_metrics_and_artifacts(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    code, out, _ = build(settings, tracker, opts(tmp_path, limit=5), TracedStub())
    assert code == 0 and out["status"] == "built_local"
    (run,) = runs(tracker)
    t, p, m = run.data.tags, run.data.params, run.data.metrics
    assert run.info.status == "FINISHED" and run.info.run_name.startswith("data-build-")
    assert t["cxv.kind"] == "data_build" and t["cxv.publish"] == "false"
    assert t["cxv.git_sha"] == GIT[0] and t["cxv.config_hash"] and t["cxv.status"] == "built_local"
    assert p["build.limit"] == "5" and p["build.no_score"] == "false"
    assert p["build.stage_cache"] == "true" and p["judge.model"] == "claude-test"
    assert len(p["judge.rubric_sha"]) == 16 and "sources.jira.role" in p
    assert m["stage.load.out"] > 0 and "stage.redact.seconds" in m and "stage.clean.in" in m
    assert m["redact.progress"] == 1.0 and "redact.seen" in m and "score.scored" in m
    assert m["judge.calls"] > 0 and m["judge.thinking_tokens"] == 3 * m["judge.calls"]
    assert "judge.latency_p50_s" in m and m["judge.usage_pauses"] == 0
    names = {a.path for a in tracker.client.list_artifacts(run.info.run_id)}
    assert {
        "manifest.json",
        "stage_summary.json",
        "score_distribution.json",
        "review_sample.json",
    } <= names
    exp = tracker.client.get_experiment(tracker.experiment_id())
    assert exp.tags["cxv.owner_repo"] == "llmops-cx-voice" and exp.tags["mlflow.note.content"]


def test_review_sample_holds_redacted_text_only(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    build(settings, tracker, opts(tmp_path), TracedStub())
    run = runs(tracker)[0]
    local = tracker.client.download_artifacts(run.info.run_id, "review_sample.json")
    table = json.loads(Path(local).read_text())
    assert table["columns"] == [
        "conversation_id",
        "source",
        "turn",
        "score",
        "customer_text",
        "agent_text",
    ]
    assert 0 < len(table["data"]) <= 50


def test_unscored_build_logs_no_judge_artifacts(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    code, _, _ = build(settings, tracker, opts(tmp_path, no_score=True), None)
    assert code == 0
    (run,) = runs(tracker)
    names = {a.path for a in tracker.client.list_artifacts(run.info.run_id)}
    assert "score_distribution.json" not in names and "review_sample.json" not in names
    assert run.data.params["judge.model"] == "none"


def test_publish_reuses_the_build_run(settings: Settings, tracker: Tracker, tmp_path: Path) -> None:
    hub = FakeHub()
    o = cli_ops.BuildOptions(write_config(tmp_path), no_score=True, freeze_unscored_eval=True)
    code, out, _ = build(settings, tracker, o, None, hub=hub)
    assert code == 0 and out["status"] == "published"
    (run,) = runs(tracker)  # one run only: publish did not create a second
    assert run.info.run_id == out["run_id"] and run.info.status == "FINISHED"
    assert run.info.run_name == "data-build-v1"
    assert run.data.tags["cxv.publish"] == "true" and run.data.tags["dataset_version"] == "v1"
    assert run.data.params["lineage.dataset_revision"] == out["revision"]
    assert run.data.metrics["stage.load.out"] > 0
    assert tracker.find_run_by_tag("dataset_version", "v1") == run.info.run_id
    assert tracker.find_run_by_tag("cxv.kind", "data_build") == run.info.run_id
    done = cli_ops.run_approve(
        settings, "v1", True, hub=hub, tracker=tracker, config=Path(o.config)
    )
    assert done[0] == 0 and tracker.get_run_tags(run.info.run_id)["approved"] == "true"


def test_publish_without_run_id_creates_and_ends_its_own_run(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    from build_helpers import build_result, make_cfg

    res = build_result(tmp_path / "o", None)
    done = pub.publish(  # type: ignore[arg-type]
        FakeHub(), tracker, make_cfg(), res, git=GIT, freeze_unscored_eval=True, run_id=None
    )
    (run,) = runs(tracker)
    assert run.info.run_id == done.run_id and run.info.status == "FINISHED"
    assert run.info.run_name == "data-build-v1"


def test_failure_ends_the_run_failed(settings: Settings, tracker: Tracker, tmp_path: Path) -> None:
    code, out, _ = build(settings, tracker, opts(tmp_path), TracedStub(JudgeError("boom")))
    assert code == 1
    (run,) = runs(tracker)
    assert run.info.status == "FAILED" and run.data.tags["cxv.status"] == "error"
    assert run.data.tags["cxv.error_type"] == "JudgeError"
    assert "boom" in out["error"] and "boom" not in json.dumps(run.data.tags)  # stdout only


def test_usage_limit_pause_ends_the_run_killed(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    stub = TracedStub(JudgeLimitReached("limit", "5pm"))
    code, out, _ = build(settings, tracker, opts(tmp_path), stub)
    assert out["status"] == "paused_usage_limit"
    (run,) = runs(tracker)
    assert run.info.status == "KILLED"
    assert run.data.tags["cxv.status"] == "paused_usage_limit"
    assert run.data.metrics["judge.usage_pauses"] == 1.0


def test_ctrl_c_ends_the_run_killed_and_propagates(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    with pytest.raises(KeyboardInterrupt):
        build(settings, tracker, opts(tmp_path), TracedStub(KeyboardInterrupt()))
    (run,) = runs(tracker)
    assert run.info.status == "KILLED" and run.data.tags["cxv.status"] == "interrupted"


def test_unreachable_mlflow_without_publish_only_warns(settings: Settings, tmp_path: Path) -> None:
    dead = settings.model_copy(update={"mlflow_tracking_uri": "http://127.0.0.1:9"})
    seen: list[str] = []
    o = opts(tmp_path, no_score=True)
    code, out = cli_ops.run_build(dead, o, seen.append, analyzer=lambda t: [])
    assert code == 0 and out["status"] == "built_local"
    assert sum("tracking unavailable" in m for m in seen) == 1
    assert (tmp_path / "out" / "manifest.json").is_file()


def test_unreachable_mlflow_with_publish_fails_fast(settings: Settings, tmp_path: Path) -> None:
    dead = settings.model_copy(update={"mlflow_tracking_uri": "http://127.0.0.1:9"})
    hub = FakeHub()
    o = cli_ops.BuildOptions(write_config(tmp_path), no_score=True, freeze_unscored_eval=True)
    code, out = cli_ops.run_build(dead, o, lambda m: None, hub=hub, analyzer=lambda t: [])  # type: ignore[arg-type]
    assert code == 3 and hub.uploads == []


# --- traces ----------------------------------------------------------------------------------


def test_traces_are_created_when_sampled_and_hold_no_raw_text(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    sampled = settings.model_copy(update={"cxv_trace_sample": 1.0})
    stub = TracedStub()
    build(sampled, tracker, opts(tmp_path, score_limit=4), stub)
    found = traces(tracker)
    assert len(found) == len(stub.seen) == 4
    (run,) = runs(tracker)
    sent = {i.custom_id: i.user_text for i in stub.seen}
    for tr in found:
        assert tr.info.trace_metadata["mlflow.sourceRun"] == run.info.run_id
        root = tr.data.spans[0]
        inputs = root.inputs
        assert inputs["text"] == sent[inputs["custom_id"]]  # the redacted text the judge got
        assert inputs["model"] == "claude-test" and inputs["backend"] == CLI_BACKEND
        assert inputs["rubric_sha"] == run.data.params["judge.rubric_sha"]
        assert root.outputs == PAYLOAD
        assert root.attributes["thinking_tokens"] == 3 and root.attributes["attempts"] == 1
        assert "latency_s" in root.attributes
        blob = json.dumps(tr.to_dict(), default=str)
        assert "hf_secret_token" not in blob and settings.mlflow_tracking_uri not in blob
    assert run.data.metrics["judge.traces"] == 4.0


def test_default_sample_is_all_for_pilots_and_two_percent_otherwise() -> None:
    from cx_voice.common.env import default_trace_sample

    assert default_trace_sample(200) == 1.0 and default_trace_sample(None) == 0.02


def test_sample_zero_logs_stats_but_no_traces(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    quiet = settings.model_copy(update={"cxv_trace_sample": 0.0})
    build(quiet, tracker, opts(tmp_path), TracedStub())
    assert traces(tracker) == []
    assert runs(tracker)[0].data.metrics["judge.calls"] > 0


def test_a_trace_error_does_not_fail_scoring(
    settings: Settings,
    tracker: Tracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cx_voice.common import judge_trace

    def boom(self: Any, *a: Any, **k: Any) -> None:
        raise RuntimeError("trace backend down")

    monkeypatch.setattr(judge_trace.MlflowTraceSink, "emit", boom)
    sampled = settings.model_copy(update={"cxv_trace_sample": 1.0})
    with caplog.at_level(logging.WARNING):
        code, out, _ = build(sampled, tracker, opts(tmp_path), TracedStub())
    assert code == 0 and out["status"] == "built_local"
    assert sum("judge tracing disabled" in r.message for r in caplog.records) == 1
    assert runs(tracker)[0].data.metrics["judge.calls"] > 0


# --- prompts ---------------------------------------------------------------------------------


def test_build_run_is_tagged_and_linked_with_prompt_versions(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    build(settings, tracker, opts(tmp_path, no_score=True), None)
    (run,) = runs(tracker)
    tags = {k: v for k, v in run.data.tags.items() if k.startswith("cxv.prompt.")}
    assert tags == {
        "cxv.prompt.cx-voice-student-system": "1",
        # the brand template and the rendered serving prompt are registered too (spec 2.6)
        "cxv.prompt.cx-voice-student-system-brand": "1",
        "cxv.prompt.cx-voice-serving-system": "1",
        "cxv.prompt.cx-voice-judge-turn-score": "1",
        "cxv.prompt.cx-voice-teacher-persona": "1",
    }
    linked = {p["name"]: p["version"] for p in json.loads(run.data.tags["mlflow.linkedPrompts"])}
    assert linked == {n.removeprefix("cxv.prompt."): "1" for n in tags}
    for name in linked:  # linked to cx-voice only, never to the Default experiment (0)
        info = tracker.client.get_prompt(name)
        assert info is not None
        assert info.tags["_mlflow_experiment_ids"] == f",{tracker.experiment_id()},"
        v = tracker.client.get_prompt_version(name, 1)
        assert v is not None and v.tags["git_dirty"] == "false"
    build(settings, tracker, opts(tmp_path, no_score=True), None)  # unchanged text: no new version
    assert all(v == "1" for k, v in runs(tracker)[0].data.tags.items() if "prompt." in k)


def test_system_metrics_are_logged_when_enabled(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.data import build_tracking

    monkeypatch.setattr(build_tracking, "SYSTEM_METRICS", True)
    monkeypatch.setenv("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", "0.2")

    class Slow(TracedStub):
        def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
            time.sleep(1.5)  # long enough for a few samples
            return super().run(items, mode=mode)

    build(settings, tracker, opts(tmp_path), Slow())
    (run,) = runs(tracker)
    assert any(k.startswith("system/") for k in run.data.metrics)


def test_stage_step_has_a_place_for_sample_and_survives_unknown_stages() -> None:
    from cx_voice.data.build import stage_step

    assert stage_step("load") == 1 and stage_step("demacro") == 4
    assert stage_step("sample") == 5 and stage_step("score") == 6 and stage_step("format") == 7
    assert stage_step("something-new") == 8


def test_sample_and_pass_rate_metrics_reach_the_run(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    import yaml

    cfg_path = write_config(tmp_path)
    raw = yaml.safe_load(cfg_path.read_text())
    raw["data"]["score"]["max_turns"] = 50
    for name in ("written", "multidoc2dial"):
        raw["data"]["sources"][name]["sample"] = True
        raw["data"]["sources"][name]["weight"] = 0.3
    cfg_path.write_text(yaml.safe_dump(raw))
    o = cli_ops.BuildOptions(cfg_path, out_dir=tmp_path / "out", no_publish=True)
    code, out, _ = build(settings, tracker, o, TracedStub())
    assert code == 0, out
    (run,) = runs(tracker)
    m = run.data.metrics
    assert m["sample.max_turns"] == 50 and "sample.turns_to_score" in m
    assert "score.pass_rate" in m and "score.budget_turns" in m
    # live, per stage, not only the end-of-build copy
    hist = tracker.client.get_metric_history(run.info.run_id, "sample.turns_to_score")
    assert [h.step for h in hist] and hist[0].step == 5
    score_in = tracker.client.get_metric_history(run.info.run_id, "stage.score.in")
    sample_out = tracker.client.get_metric_history(run.info.run_id, "stage.sample.out")
    assert score_in[0].value == sample_out[0].value  # the score stage's input is the sample


def test_mix_error_ends_failed_with_only_the_class(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.data import build as build_mod
    from cx_voice.data.format import MixError

    def boom(*a: Any, **k: Any) -> Any:
        raise MixError("source 'jira' has 3 rows, below the minimum; row text lives here")

    monkeypatch.setattr(build_mod, "load_all", boom)
    code, out, _ = build(settings, tracker, opts(tmp_path, no_score=True), None)
    (run,) = runs(tracker)
    assert code == 1 and "row text" in out["error"]
    assert run.info.status == "FAILED" and run.data.tags["cxv.error_type"] == "MixError"
    assert "row text" not in json.dumps(run.data.tags)


def test_publish_writes_lineage_with_default_http_retries(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from build_helpers import build_result, make_cfg

    from cx_voice.common.tracking import FAST_FAIL_ENV

    for k, v in FAST_FAIL_ENV.items():  # as inside a build
        monkeypatch.setenv(k, v)
    seen: dict[str, bool] = {}
    real = Tracker.log_lineage

    def spy(self: Tracker, run_id: str, lineage: Any) -> None:
        seen["fast_fail_set"] = any(k in os.environ for k in FAST_FAIL_ENV)
        real(self, run_id, lineage)

    monkeypatch.setattr(Tracker, "log_lineage", spy)
    res = build_result(tmp_path / "o", None)
    pub.publish(  # type: ignore[arg-type]
        FakeHub(), tracker, make_cfg(), res, git=GIT, freeze_unscored_eval=True
    )
    assert seen == {"fast_fail_set": False}
    assert all(os.environ[k] == v for k, v in FAST_FAIL_ENV.items())  # restored after

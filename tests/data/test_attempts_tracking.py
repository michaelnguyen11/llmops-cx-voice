"""Full MLflow tracking across usage-limit resumes (task 1.5 tracking gaps).

Real ``ClaudeCliJudge`` with a fake runner (no ``claude`` call), real MLflow on a temporary
sqlite file, the in-memory Hub of ``test_publish``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from build_helpers import DATA, build_result, make_cfg, patch_loaders
from test_publish import FakeHub  # type: ignore[import-not-found]

from cx_voice.common import judge_cli
from cx_voice.common.config import load_data_config
from cx_voice.common.env import Settings
from cx_voice.common.judge import CLI_BACKEND, JudgeItem, JudgeStore, Usage, Verdict
from cx_voice.common.judge_cli import (
    CallStats,
    ClaudeCliJudge,
    JudgeLimitReached,
)
from cx_voice.common.tracking import Tracker
from cx_voice.data import attempts as att
from cx_voice.data import cli_ops, score_experiment
from cx_voice.data import publish as pub
from cx_voice.data.build_tracking import BuildRecorder
from cx_voice.data.format import data_config_hash
from cx_voice.data.label import LabelReport, build_label_spec
from cx_voice.data.score import build_spec

GIT = ("b" * 40, False)
OK = {"score": 0.9, "reasons": "ok", "flags": []}
LIMIT_TEXT = "You've hit your limit · resets 7pm"


def envelope(**kw: Any) -> str:
    base: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "structured_output": OK,
        "result": "",
        "usage": {"input_tokens": 10, "output_tokens": 30},
    }
    base.update(kw)
    return json.dumps(base)


class Runner:
    """Fake ``claude``: scores every item 0.9; after ``limit_after`` scoring calls it is limited."""

    def __init__(self, limit_after: int | None = None) -> None:
        self.limit_after = limit_after
        self.scoring = 0

    def __call__(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        def done(out: str) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess([], 0, out, "")

        if argv[1] == "--version":
            return done("2.1.337 (Claude Code)\n")
        if argv[1:3] == ["auth", "status"]:
            return done(json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))
        self.scoring += 1
        if self.limit_after is not None and self.scoring > self.limit_after:
            return done(envelope(is_error=True, result=LIMIT_TEXT))
        ids = re.findall(r'<item id="(x[0-9a-f]{8})">', input)
        if not ids:
            return done(envelope())
        return done(envelope(structured_output={"verdicts": [{"id": i, **OK} for i in ids]}))


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: GIT)
    monkeypatch.setattr(judge_cli.shutil, "which", lambda name: f"/usr/bin/{name}")


def cli_config(tmp_path: Path) -> Path:
    data = json.loads(json.dumps(DATA))
    data["score"] = {"judge": {"backend": "claude_cli", "model": "claude-test", "batch_size": 5}}
    path = tmp_path / "cli.yaml"
    path.write_text(yaml.safe_dump({"data": data}), encoding="utf-8")
    return path


def make_scorer(settings: Settings, cfg_path: Path, runner: Runner) -> ClaudeCliJudge:
    cfg = load_data_config(cfg_path, env=cli_ops.config_env(settings))
    spec = build_spec(cfg.score)
    store = JudgeStore(settings.cxv_runs_dir / "score" / cli_ops.score_run_name(cfg), spec)
    return ClaudeCliJudge(
        spec,
        store=store,
        runner=runner,
        concurrency=1,  # deterministic: the call that hits the limit is the same every time
        environ={"PATH": "/usr/bin", "HOME": "/home/u"},
    )


def run_once(
    settings: Settings, tracker: Tracker, tmp_path: Path, runner: Runner, **kw: Any
) -> tuple[int, dict[str, Any]]:
    kw.setdefault("no_publish", True)
    o = cli_ops.BuildOptions(cli_config(tmp_path), out_dir=tmp_path / "out", **kw)
    scorer = make_scorer(settings, o.config, runner)
    return cli_ops.run_build(
        settings,
        o,
        lambda m: None,
        tracker=tracker,
        scorer=scorer,
        analyzer=lambda t: [],
        **kw_hub(kw),
    )


def kw_hub(kw: dict[str, Any]) -> dict[str, Any]:
    return {"hub": kw.pop("_hub")} if "_hub" in kw else {}


def runs(tracker: Tracker) -> list[Any]:
    found = list(tracker.client.search_runs([tracker.experiment_id()], order_by=["start_time ASC"]))
    return [r for r in found if r.data.tags.get("cxv.kind") == "data_build"]


# --- gap 1: resume across usage limits ---------------------------------------------------------


def test_limit_then_resume_is_one_attempt_group_with_cumulative_counters(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    first = Runner(limit_after=1)  # one batch of 5 scored, the second call hits the limit
    code, out = run_once(settings, tracker, tmp_path, first)
    assert code == 1 and out["status"] == "paused_usage_limit" and out["reset"] == "7pm"
    second = Runner()
    code, out = run_once(settings, tracker, tmp_path, second)
    assert code == 0 and out["status"] == "built_local"

    r1, r2 = runs(tracker)
    t1, t2 = r1.data.tags, r2.data.tags
    assert t1["cxv.attempt_group"] == t2["cxv.attempt_group"] and t1["cxv.attempt_group"]
    assert (t1["cxv.attempt"], t2["cxv.attempt"]) == ("1", "2")
    assert t2["cxv.prev_attempt_run"] == r1.info.run_id and "cxv.prev_attempt_run" not in t1
    assert (t1["cxv.stop_reason"], t2["cxv.stop_reason"]) == ("usage_limit", "completed")
    assert t1["cxv.limit_reset"] == "7pm" and t1["cxv.stop_stage"] == "score"
    assert r1.info.status == "KILLED" and r2.info.status == "FINISHED"

    # the killed attempt kept its partial metrics: real calls (the limited one included), the
    # store progress and a usage pause
    m1 = r1.data.metrics
    assert m1["score.calls"] == first.scoring == 2 and m1["score.cli.calls"] == 2
    assert m1["score.items_done"] == 5 and m1["score.items_total"] > 5
    assert 0 < m1["score.progress"] < 1 and m1["judge.usage_pauses"] == 1.0
    assert m1["judge.calls"] == 2 and m1["attempt.1.score.calls"] == 2

    # the final run is cumulative: sum of the real calls of both attempts, per attempt as well
    m2 = r2.data.metrics
    real = first.scoring + second.scoring
    assert m2["judge.calls"] == real and m2["score.calls"] == real and m2["score.cli.calls"] == real
    assert m2["attempt.1.score.calls"] == first.scoring
    assert m2["attempt.2.score.calls"] == second.scoring
    assert m2["judge.usage_pauses"] == 1.0
    assert m2["score.items_done"] == m2["score.items_total"] == m1["score.items_total"]
    assert m2["score.tokens.cli.input"] == 10 * real
    ledger = json.loads(next((settings.cxv_runs_dir / "score").glob("*/attempts.json")).read_text())
    (entry,) = ledger["groups"].values()
    assert [a["stop_reason"] for a in entry["attempts"]] == ["usage_limit", "completed"]
    assert [a["run_id"] for a in entry["attempts"]] == [r1.info.run_id, r2.info.run_id]


def test_a_third_build_after_completion_starts_a_new_cycle(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    run_once(settings, tracker, tmp_path, Runner())
    run_once(settings, tracker, tmp_path, Runner())  # same command, everything stored
    r1, r2 = runs(tracker)
    assert r1.data.tags["cxv.attempt_group"] != r2.data.tags["cxv.attempt_group"]
    assert r2.data.tags["cxv.attempt"] == "1" and r2.data.metrics["judge.calls"] == 0.0


def test_pilot_flags_make_another_group(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    run_once(settings, tracker, tmp_path, Runner(), score_limit=5)
    run_once(settings, tracker, tmp_path, Runner())
    r1, r2 = runs(tracker)
    assert r1.data.tags["cxv.attempt_group"] != r2.data.tags["cxv.attempt_group"]


def test_error_attempt_has_stop_reason_error(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    class Broken(Runner):
        def __call__(self, argv: Sequence[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            if argv[1] == "-p":
                raise OSError("no exec")
            return super().__call__(argv, **kw)

    code, _ = run_once(settings, tracker, tmp_path, Broken())
    (run,) = runs(tracker)
    assert code == 1 and run.data.tags["cxv.stop_reason"] == "error"
    assert run.info.status == "FAILED"


# --- gap 4: final metrics at the end of the build, not only at publish -------------------------


def test_after_build_logs_result_metrics(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    rec = BuildRecorder(lambda m: None, system_metrics=False)
    cfg = make_cfg()
    rec.begin(settings, tracker, cfg, data_config_hash(cfg), {}, GIT, publish=False)
    result = build_result(tmp_path / "o", None)
    result.metrics["only.in.result"] = 7.0
    rec.after_build(result)
    rec.finish(0, {"status": "built_local"})
    rec.close()
    (run,) = runs(tracker)
    assert run.data.metrics["only.in.result"] == 7.0
    assert run.data.tags["cxv.stop_reason"] == "completed"


# --- gap 5: the label stage has its own observer -----------------------------------------------


class LabelStub:
    """A label judge: an observer slot, call counters and a store."""

    backend = CLI_BACKEND

    def __init__(self, tmp_path: Path, stats: CallStats) -> None:
        spec = build_label_spec(make_cfg().score)
        self.store = JudgeStore(tmp_path / "label-store", spec)
        self.observer: Any = None
        self._stats = stats

    def call_stats(self) -> CallStats:
        return self._stats


LABEL_STATS = CallStats(
    4,
    Usage(100, 20, 0, 40),
    3,
    (1.0, 2.0, 3.0, 4.0),
    0,
    retries=1,
    call_tokens=(10, 20, 30, 40),
)


def test_label_observer_metrics_and_partial_metrics_on_a_limit(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    rec = BuildRecorder(lambda m: None, system_metrics=False)
    cfg = make_cfg()
    rec.begin(settings, tracker, cfg, data_config_hash(cfg), {}, GIT, publish=False)
    stub = LabelStub(tmp_path, LABEL_STATS)
    rec.attach_label_judge(
        settings.model_copy(update={"cxv_trace_sample": 0.0}), cfg, stub, label_limit=None
    )
    assert stub.observer is not None and rec.label_observer is stub.observer
    items = [JudgeItem(f"l{i}", f"<context>{i}</context>") for i in range(6)]
    rec.items("label", items)
    verdict = Verdict("l0", {"x": 1}, None, Usage(), backend=CLI_BACKEND)
    stub.store.put(items[0].content_sha, verdict)  # one of six is stored
    stub.observer.record(items[0], verdict, start_ns=1, attempts=2)
    rec.finish(1, {"status": "paused_usage_limit", "reset": "3pm"})
    rec.close()
    (run,) = runs(tracker)
    m, t = run.data.metrics, run.data.tags
    assert m["judge.label.calls"] == 4.0 and m["judge.label.retries"] == 1.0
    assert m["judge.label.latency_p50_s"] == 3.0 and m["judge.label.latency_p95_s"] == 4.0
    assert m["judge.label.tokens_per_call_p95"] == 40.0
    assert m["judge.label.retried_calls"] == 1.0 and m["judge.label.input_tokens"] == 120.0
    assert m["label.calls"] == 4.0 and m["label.cli.calls"] == 4.0
    assert m["label.items_done"] == 1.0 and m["label.items_total"] == 6.0
    assert t["cxv.stop_stage"] == "label" and t["cxv.stop_reason"] == "usage_limit"
    assert "judge.calls" not in m  # no score observer was attached


def test_label_report_metrics_use_the_real_calls() -> None:
    rep = LabelReport(sent=10, calls=4, stats=LABEL_STATS)
    m = rep.as_metrics()
    assert m["label.calls"] == 4.0 and m["label.latency_p50_s"] == 3.0
    assert m["label.tokens_per_call_p50"] == 30.0 and m["label.retries"] == 1.0
    assert m["label.fallback_rate"] == 0.0 and m["label.failed_items"] == 0.0


# --- gap 2: the score report has the call metrics ----------------------------------------------


def test_score_report_metrics_include_calls_latency_fallback_and_failures() -> None:
    from cx_voice.data.score import ScoreReport

    rep = ScoreReport(
        cli_calls=7,
        sent=10,
        failed_items=2,
        stats=CallStats(7, latencies_s=(1.0, 3.0), fallback_items=5),
    )
    m = rep.as_metrics()
    assert m["score.calls"] == 7.0 and m["score.fallback_items"] == 5.0
    assert m["score.fallback_rate"] == 0.5 and m["score.failed_items"] == 2.0
    assert m["score.latency_p50_s"] == 3.0 and "score.latency_p95_s" in m


def test_attempt_ledger_cycles_and_sums(tmp_path: Path) -> None:
    ledger = att.AttemptLedger(tmp_path / "attempts.json", att.group_id("h", "judge-x"))
    a = ledger.start()
    assert (a.n, a.prev_run_id) == (1, None)
    ledger.bind(1, "run1")
    ledger.end(1, att.AttemptEnd("usage_limit", "5pm", "score", {"score": CallStats(3)}))
    b = ledger.start()
    assert (b.n, b.prev_run_id, b.group) == (2, "run1", a.group)
    assert ledger.prior_stats("score", 2).calls == 3 and ledger.prior_pauses(2) == 1
    ledger.end(2, att.AttemptEnd("completed", None, None, {"score": CallStats(4)}))
    c = ledger.start()  # the last attempt completed: new cycle, counters start from zero
    assert c.n == 1 and c.group == f"{a.group}-c2"
    assert ledger.prior_stats("score", 1).calls == 0


# --- gap 6: the experiment helper logs a KILLED run on a limit ---------------------------------


def test_experiment_limit_logs_a_killed_run_with_partial_stats(
    settings: Settings,
    tracker: Tracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = score_experiment.with_judge(make_cfg(), "claude-test", 5)
    runner = Runner(limit_after=1)
    real = ClaudeCliJudge

    def fake(spec: Any, **kw: Any) -> ClaudeCliJudge:
        kw.update(runner=runner, concurrency=1, environ={"PATH": "/usr/bin", "HOME": "/h"})
        return real(spec, **kw)

    monkeypatch.setattr(score_experiment, "ClaudeCliJudge", fake)
    items = [JudgeItem(f"e{i}", f"<context>{i}</context>") for i in range(12)]
    with pytest.raises(score_experiment.ExperimentStopped) as err:
        score_experiment.run_experiment(
            items, cfg, tmp_path / "store", concurrency=1, timeout_s=5.0, claude="claude"
        )
    stopped = err.value
    assert isinstance(stopped, JudgeLimitReached | score_experiment.JudgeError)
    assert stopped.limit and stopped.reset == "7pm"
    assert stopped.stats.calls == 2 and len(stopped.verdicts) == 5  # one batch stored
    args = argparse.Namespace(model="claude-test", batch_size=5)
    picked = [(i, "abcd") for i in items]
    score_experiment._log_stopped(args, cfg, settings, picked, stopped, 1, 2.0)
    (run,) = tracker.client.search_runs([tracker.experiment_id()])
    t, m = run.data.tags, run.data.metrics
    assert run.info.status == "KILLED" and t["cxv.stop_reason"] == "usage_limit"
    assert t["cxv.limit_reset"] == "7pm" and t["cxv.kind"] == "experiment"
    assert m["calls"] == 2.0 and m["n_items"] == 5.0 and m["n_planned"] == 12.0
    assert t["cxv.git_sha"] and "cxv.git_dirty" in t
    assert any(k.startswith("cxv.prompt.") for k in t)  # the scoring prompt version


def test_experiment_completed_run_has_git_and_prompt_tags(
    settings: Settings, tracker: Tracker
) -> None:
    rows = [{"custom_id": "a", "source": "abcd"}]
    run_id = score_experiment.log_experiment(
        tracker, model="m", batch_size=1, concurrency=1, rubric="r", digest="d", rows=rows,
        metrics={"calls": 1.0}, git=GIT,
    )  # fmt: skip
    run = tracker.client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.data.tags["cxv.git_sha"] == GIT[0]
    assert run.data.tags["cxv.stop_reason"] == "completed"


# --- gap 7: the Hub manifest and card name the MLflow run --------------------------------------


def test_publish_manifest_and_card_name_the_mlflow_run_and_group(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    hub = FakeHub()
    o = cli_ops.BuildOptions(cli_config(tmp_path), freeze_unscored_eval=True)
    scorer = make_scorer(settings, o.config, Runner())
    code, out = cli_ops.run_build(
        settings, o, lambda m: None, hub=hub, tracker=tracker, scorer=scorer,
        analyzer=lambda t: [],
    )  # type: ignore[arg-type]  # fmt: skip
    assert code == 0 and out["status"] == "published"
    (run,) = runs(tracker)
    sha = out["revision"]
    manifest = json.loads(hub.files[(sha, "manifest.json")])
    assert manifest["build"]["mlflow_run_id"] == run.info.run_id == out["run_id"]
    assert manifest["build"]["attempt_group"] == run.data.tags["cxv.attempt_group"]
    card = hub.files[(sha, "README.md")].decode()
    assert run.info.run_id in card and manifest["build"]["attempt_group"] in card
    # what was logged to the run is the same manifest
    local = tracker.client.download_artifacts(run.info.run_id, "manifest.json")
    assert json.loads(Path(local).read_text())["build"]["mlflow_run_id"] == run.info.run_id
    assert run.data.params["judge.batch_size"] == "5"


def test_publish_without_a_group_records_null(tmp_path: Path, tracker: Tracker) -> None:
    res = build_result(tmp_path / "o", None)
    done = pub.publish(  # type: ignore[arg-type]
        FakeHub(), tracker, make_cfg(), res, git=GIT, freeze_unscored_eval=True
    )
    assert res.manifest["build"]["mlflow_run_id"] == done.run_id
    assert res.manifest["build"]["attempt_group"] is None


# --- gap 8: queue records the git state --------------------------------------------------------


def test_queue_job_params_copy_the_git_state() -> None:
    from cx_voice.ops.queue import Job, job_params

    # a real Job (not a stand-in), so fields added to it later (max_seconds, #106) keep working
    job = Job(
        job_id="j",
        command=["swift", "sft"],
        submitted_at=1.0,
        image_id="sha256:x",
        env={"CXV_GIT_COMMIT": "c" * 40, "CXV_GIT_DIRTY": "1"},
    )
    p = job_params(job)
    assert p["cxv.git_sha"] == "c" * 40 and p["cxv.git_dirty"] == "true"
    job.env = {}
    assert "cxv.git_sha" not in job_params(job)

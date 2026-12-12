"""Follow-ups to PR #51 (task 1.5 tracking): ledger without MLflow, lost runs, rebuild cycles,
the label stage's own group under ``--no-score``.

Real ``ClaudeCliJudge`` with a fake runner and real MLflow on a temporary sqlite file, as in
``test_attempts_tracking``; the label tests use a store-backed stub label judge. No ``claude``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml
from build_helpers import patch_loaders
from test_attempts_tracking import (  # type: ignore[import-not-found]
    Runner,
    _env,  # noqa: F401  (autouse: loaders, git state, claude on PATH)
    cli_config,
    make_scorer,
    run_once,
    runs,
)
from test_grounded import data_dir  # type: ignore[import-not-found]  # noqa: F401
from test_label import FakeJudge  # type: ignore[import-not-found]
from test_label_cache_only_build import (  # type: ignore[import-not-found]
    grounded_config,
    options,
)

from cx_voice.common import judge
from cx_voice.common.config import load_data_config
from cx_voice.common.env import Settings
from cx_voice.common.judge import JudgeItem, Usage, Verdict
from cx_voice.common.judge_cli import CallStats, JudgeLimitReached
from cx_voice.common.tracking import Tracker
from cx_voice.data import attempts as att
from cx_voice.data import cli_ops
from cx_voice.data import label as lb


def ledger_rows(settings: Settings, kind: str = "score") -> list[dict[str, Any]]:
    (path,) = (settings.cxv_runs_dir / kind).glob(f"*/{att.LEDGER_FILE}")
    data = json.loads(path.read_text(encoding="utf-8"))
    (entry,) = data["groups"].values()
    rows: list[dict[str, Any]] = entry["attempts"]
    return rows


def down(settings: Settings) -> tuple[Settings, Tracker]:
    """The same build settings with an MLflow server that does not answer."""
    s = settings.model_copy(update={"mlflow_tracking_uri": "http://127.0.0.1:9"})
    return s, Tracker(s)


# --- the ledger does not need MLflow --------------------------------------------------------


def test_an_attempt_with_mlflow_down_still_counts(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    first = Runner(limit_after=1)
    assert run_once(settings, tracker, tmp_path, first)[0] == 1  # limit, tracked
    s_down, t_down = down(settings)
    second = Runner(limit_after=1)
    code, out = run_once(s_down, t_down, tmp_path, second)  # limit again, MLflow down
    assert code == 1 and out["status"] == "paused_usage_limit"
    third = Runner()
    assert run_once(settings, tracker, tmp_path, third)[0] == 0

    r1, r3 = runs(tracker)  # attempt 2 has no MLflow run
    assert r3.data.tags["cxv.attempt"] == "3"  # not attempt 2 of a new cycle
    assert r3.data.tags["cxv.attempt_group"] == r1.data.tags["cxv.attempt_group"]
    assert r3.data.tags["cxv.prev_attempt_run"] == r1.info.run_id  # the last attempt with a run
    real = first.scoring + second.scoring + third.scoring
    m = r3.data.metrics
    assert m["judge.calls"] == real and m["score.calls"] == real and m["score.cli.calls"] == real
    assert m["attempt.2.score.calls"] == second.scoring and m["judge.usage_pauses"] == 2.0
    rows = ledger_rows(settings)
    assert [r["stop_reason"] for r in rows] == ["usage_limit", "usage_limit", "completed"]
    assert rows[1]["run_id"] is None and rows[1]["stats"]["score"]["calls"] == second.scoring


# --- a SIGKILL leaves a RUNNING run: the next attempt ends it ------------------------------------


def test_the_next_attempt_ends_a_killed_attempts_run(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    first = Runner(limit_after=1)
    run_once(settings, tracker, tmp_path, first)
    (r1,) = runs(tracker)
    # simulate a SIGKILL: the ledger entry never ended and the run is still RUNNING
    (path,) = (settings.cxv_runs_dir / "score").glob(f"*/{att.LEDGER_FILE}")
    data = json.loads(path.read_text(encoding="utf-8"))
    (entry,) = data["groups"].values()
    entry["attempts"][0].update(stop_reason=None, stats=None, items=None)
    path.write_text(json.dumps(data), encoding="utf-8")
    tracker.client.update_run(r1.info.run_id, status="RUNNING")

    second = Runner()
    assert run_once(settings, tracker, tmp_path, second)[0] == 0
    r1, r2 = runs(tracker)
    assert r1.info.status == "KILLED" and r1.data.tags["cxv.stop_reason"] == "lost"
    assert r2.data.tags["cxv.attempt"] == "2"  # the cycle continues
    assert r2.data.tags["cxv.prev_attempt_run"] == r1.info.run_id
    assert r2.data.metrics["judge.calls"] == second.scoring  # the lost counters are not invented


def test_a_finished_previous_run_is_left_alone(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    run_once(settings, tracker, tmp_path, Runner(limit_after=1))
    run_once(settings, tracker, tmp_path, Runner())
    r1, _ = runs(tracker)
    assert r1.info.status == "KILLED" and r1.data.tags["cxv.stop_reason"] == "usage_limit"


# --- a rebuild after a completed cycle -----------------------------------------------------------


def test_a_rebuild_reports_one_call_count_and_names_the_scoring_cycle(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_once(settings, tracker, tmp_path, Runner())  # the full --no-publish run
    seen: dict[str, Any] = {}

    def fake_publish(*a: Any, **kw: Any) -> Any:
        seen.update(kw)
        return SimpleNamespace(
            version="v1", repo="r", revision="x", run_id=kw["run_id"], eval_state="new",
            partial=False, plain_eval_state="new", grounded_eval_state=None, warnings=(),
            deleted=(),
        )  # fmt: skip

    monkeypatch.setattr(cli_ops, "_preflight", lambda *a, **k: None)
    monkeypatch.setattr(cli_ops, "publish", fake_publish)
    rerun = Runner()
    o = cli_ops.BuildOptions(cli_config(tmp_path), out_dir=tmp_path / "out")
    code, out = cli_ops.run_build(
        settings, o, lambda m: None, tracker=tracker, hub=cast(Any, object()),
        scorer=make_scorer(settings, o.config, rerun), analyzer=lambda t: [],
    )  # fmt: skip
    assert code == 0 and out["status"] == "published" and rerun.scoring == 0

    r1, r2 = runs(tracker)
    g1, g2 = r1.data.tags["cxv.attempt_group"], r2.data.tags["cxv.attempt_group"]
    assert g2 == f"{g1}-c2"
    assert seen["attempt_group"] == g1  # the card names the cycle that did the scoring
    assert r2.data.tags["cxv.scored_in_group"] == g1
    m = r2.data.metrics
    assert m["judge.calls"] == m["score.calls"] == m["score.cli.calls"] == 0.0
    assert m["score.calls_from_store"] == r1.data.metrics["score.calls"] > 0


def test_a_rebuild_that_calls_the_judge_names_its_own_cycle(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    from cx_voice.data.build_tracking import BuildRecorder

    rec = BuildRecorder(lambda m: None, system_metrics=False)
    ledger = att.AttemptLedger(tmp_path / att.LEDGER_FILE, "g")
    first = ledger.start()
    ledger.end(first.n, att.AttemptEnd(att.STOP_COMPLETED, stats={"score": CallStats(4)}))
    rec.ledger = ledger
    rec._start_attempt()
    rec._judges["score"] = SimpleNamespace(call_stats=lambda: CallStats(3))
    assert rec.group == "g-c2" and rec.scoring_group == "g-c2"
    rec._judges["score"] = SimpleNamespace(call_stats=lambda: CallStats(0))
    assert rec.scoring_group == "g"


# --- the label stage under --no-score: its own ledger, a limit in the label stage ---------------


class LimitedLabeller(FakeJudge):
    """Store-backed label judge: stored items are replayed for free; after ``limit`` new items
    in one run it hits the usage limit, like ``ClaudeCliJudge``."""

    def __init__(self, run_dir: Path, cfg: Any, limit: int | None) -> None:
        super().__init__()
        self.store = judge.JudgeStore(run_dir, lb.build_label_spec(cfg.score))
        self.limit = limit
        self._stats = CallStats()
        self.observer: Any = None  # the build recorder attaches its label observer here

    def call_stats(self) -> CallStats:
        return self._stats

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        self._stats = CallStats()
        out: dict[str, Verdict] = {}
        new = [it for it in items if self.store.get(it) is None]
        for it in items:
            v = self.store.get(it)
            if v is not None:
                out[it.custom_id] = v
        for k, it in enumerate(new):
            if self.limit is not None and k >= self.limit:
                raise JudgeLimitReached("You've hit your limit", reset="3pm")
            v = super().run([it])[it.custom_id]
            self.store.put(it.content_sha, v)
            self._stats += CallStats(1, Usage(10, 0, 0, 5), 0, (1.0,), 0, call_tokens=(15,))
            out[it.custom_id] = v
        return out


def test_no_score_label_run_resumes_in_its_own_group(
    settings: Settings,
    tracker: Tracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> None:
    patch_loaders(monkeypatch)
    path = grounded_config(tmp_path)
    cfg = load_data_config(path, env=cli_ops.config_env(settings, no_score=True))
    run_dir = settings.cxv_runs_dir / "label" / lb.label_run_name(cfg.score)
    opts = options(path, tmp_path)  # label_limit 50 over train, test and eval

    first = LimitedLabeller(run_dir, cfg, limit=1)
    code, out = cli_ops.run_build(
        settings, opts, print, tracker=tracker, analyzer=lambda t: [], label_judge=first
    )
    assert code == 1 and out["status"] == "paused_usage_limit", out
    second = LimitedLabeller(run_dir, cfg, limit=None)
    code, out = cli_ops.run_build(
        settings, opts, print, tracker=tracker, analyzer=lambda t: [], label_judge=second
    )
    assert code == 0, out

    r1, r2 = runs(tracker)
    assert r1.data.tags["cxv.attempt_group"] == r2.data.tags["cxv.attempt_group"]
    assert r1.data.tags["cxv.stop_stage"] == "label"
    assert (r1.data.tags["cxv.attempt"], r2.data.tags["cxv.attempt"]) == ("1", "2")
    calls = first._stats.calls + second._stats.calls
    assert first._stats.calls == 1 and second._stats.calls > 0
    m = r2.data.metrics
    assert m["judge.label.calls"] == calls and m["label.calls"] == calls
    assert m["attempt.1.label.calls"] == 1 and "judge.calls" not in m  # nothing was scored
    assert not (settings.cxv_runs_dir / "score").exists()  # the ledger sits on the label store
    assert [r["stop_reason"] for r in ledger_rows(settings, "label")] == [
        "usage_limit",
        "completed",
    ]


def test_attempt_ledger_placement(settings: Settings, tmp_path: Path) -> None:
    path = grounded_config(tmp_path)
    cfg = load_data_config(path, env=cli_ops.config_env(settings, no_score=True))

    def ledger(**kw: Any) -> att.AttemptLedger | None:
        return cli_ops.attempt_ledger(settings, cfg, "h", options(path, tmp_path, **kw))

    label = ledger(label_all=True, label_limit=None)
    assert label is not None and label.path.parent.parent.name == "label"
    assert ledger(no_label=True, label_limit=None) is None
    assert ledger(label_cache_only=True) is None
    assert ledger(no_score=False, stored_only=True, no_label=True, label_limit=None) is None


def test_a_limit_in_the_label_stage_resumes_with_scoring_replayed_for_free(
    settings: Settings,
    tracker: Tracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> None:
    patch_loaders(monkeypatch)
    path = grounded_config(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["data"]["score"] = {"judge": {"backend": "claude_cli", "model": "claude-test"}}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_data_config(path, env=cli_ops.config_env(settings))
    run_dir = settings.cxv_runs_dir / "label" / lb.label_run_name(cfg.score)
    opts = options(path, tmp_path, no_score=False)

    def build(score_runner: Runner, labeller: LimitedLabeller) -> tuple[int, dict[str, Any]]:
        return cli_ops.run_build(
            settings, opts, print, tracker=tracker, analyzer=lambda t: [],
            scorer=make_scorer(settings, path, score_runner), label_judge=labeller,
        )  # fmt: skip

    s1, s2 = Runner(), Runner()
    l1, l2 = LimitedLabeller(run_dir, cfg, limit=1), LimitedLabeller(run_dir, cfg, limit=None)
    code, out = build(s1, l1)
    assert code == 1 and out["status"] == "paused_usage_limit", out
    code, out = build(s2, l2)
    assert code == 0, out
    assert s1.scoring > 0 and s2.scoring == 0  # the score stage was replayed from the store

    r1, r2 = runs(tracker)
    assert r1.data.tags["cxv.stop_stage"] == "label"
    assert r1.data.tags["cxv.attempt_group"] == r2.data.tags["cxv.attempt_group"]
    m = r2.data.metrics
    assert m["judge.calls"] == m["score.calls"] == s1.scoring  # replay added 0
    assert m["attempt.2.score.calls"] == 0
    assert m["judge.label.calls"] == m["label.calls"] == l1._stats.calls + l2._stats.calls
    assert ledger_rows(settings)[0]["stage"] == "label"  # one ledger, on the score store


def test_a_publish_retry_in_the_new_cycle_still_names_the_scoring_cycle(tmp_path: Path) -> None:
    from cx_voice.data.build_tracking import BuildRecorder

    ledger = att.AttemptLedger(tmp_path / att.LEDGER_FILE, "g")
    first = ledger.start()
    ledger.end(first.n, att.AttemptEnd(att.STOP_COMPLETED, stats={"score": CallStats(4)}))
    failed = ledger.start()  # c2: the publish failed (HF error), no judge call
    ledger.end(failed.n, att.AttemptEnd(att.STOP_ERROR, stats={"score": CallStats(0)}))
    rec = BuildRecorder(lambda m: None, system_metrics=False)
    rec.ledger = att.AttemptLedger(tmp_path / att.LEDGER_FILE, "g")
    rec._start_attempt()
    rec._judges["score"] = SimpleNamespace(call_stats=lambda: CallStats(0))
    assert rec.group == "g-c2" and rec.attempt == 2 and rec.scoring_group == "g"


def test_judges_without_call_stats_get_no_override_or_partial_metrics(tmp_path: Path) -> None:
    """Anthropic / stub judges have no real-call counter: their report metrics stand."""
    from cx_voice.data.build_tracking import BuildRecorder

    rec = BuildRecorder(lambda m: None, system_metrics=False)
    rec.ledger = att.AttemptLedger(tmp_path / att.LEDGER_FILE, "g")
    rec._start_attempt()
    rec._judges["score"] = SimpleNamespace(store=None)  # no call_stats
    assert rec._cumulative_overrides({"score.calls": 7.0, "score.cli.calls": 7.0}) == {}
    rec._stage = "score"
    assert rec._partial_metrics() == {}

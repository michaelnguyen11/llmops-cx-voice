"""claude_cli scoring through the pipeline, preflight and publish guards. Offline."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from build_helpers import StubJudge, build_result, make_cfg, patch_loaders, write_config
from test_score import CFG, ROLES, conv  # type: ignore[import-not-found]

from cx_voice.common.config import JudgeConfig, ScoreConfig
from cx_voice.common.env import Settings
from cx_voice.common.judge import CLI_BACKEND, JudgeItem, Mode, Usage, Verdict
from cx_voice.common.judge_cli import (
    ClaudeCliJudge,
    CliInfo,
    JudgeAuthError,
    JudgeLimitReached,
)
from cx_voice.data import cli_ops
from cx_voice.data import publish as pub
from cx_voice.data.publish import PublishRefused
from cx_voice.data.score import ScoreReport, score_conversations

GIT = ("a" * 40, False)
PAYLOAD = {"score": 0.9, "reasons": "ok", "flags": []}


class CliStub:
    """Duck-typed claude_cli judge: scores 0.9, records the backend and thinking tokens."""

    backend = CLI_BACKEND
    concurrency = 4

    def __init__(self) -> None:
        self.seen: list[str] = []

    def cli_version(self) -> str:
        return "2.1.337"

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
        self.seen += [i.custom_id for i in items]
        return {
            i.custom_id: Verdict(
                i.custom_id,
                PAYLOAD,
                None,
                Usage(5, 0, 0, 20),
                backend=CLI_BACKEND,
                thinking_tokens=3,
            )
            for i in items
        }


@pytest.fixture(autouse=True)
def _loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


# --- score_conversations ---------------------------------------------------------------------


def test_score_limit_sends_only_first_n_and_reports_cli_usage() -> None:
    convs = [conv(f"twitter:{i}") for i in range(4)]  # two eligible agent turns each
    stub, rep, plans = CliStub(), ScoreReport(), []
    out = score_conversations(
        convs, CFG, stub, roles=ROLES, report=rep, score_limit=3, on_plan=plans.append
    )
    assert len(stub.seen) == 3 and rep.eligible_turns == 8
    assert rep.unscored["score_limit"] == 5 and rep.scored == 3
    assert rep.backend == CLI_BACKEND and rep.cli_version == "2.1.337"
    assert rep.cli_calls == 3 and rep.cli_thinking_tokens == 9
    assert rep.cli_usage == Usage(15, 0, 0, 60) and rep.sync_usage == Usage()
    assert rep.cost_usd == 0.0  # subscription: nothing priced
    m = rep.as_metrics()
    assert m["score.cli.calls"] == 3 and m["score.score_limit"] == 3
    assert m["score.tokens.cli.output"] == 60
    assert "subscription, no API charge" in plans[0] and "3 calls" in plans[0]
    scored_turns = sum(len(c.meta["turn_scores"]) for c in out if c.meta)
    assert scored_turns == 3 and len(out) == 4  # nothing dropped


def test_hard_flag_semantics_are_backend_independent() -> None:
    class Flagging(CliStub):
        def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
            bad = {"score": 0.9, "reasons": "x", "flags": ["claims_human"]}
            return {i.custom_id: Verdict(i.custom_id, bad, backend=CLI_BACKEND) for i in items}

    out = score_conversations([conv()], CFG, Flagging(), roles=ROLES)
    meta = out[0].meta or {}
    assert meta["turn_scores"] == {} and meta["hard_flag_turns"] == [1, 3]


def test_mixed_backends_are_reported_together() -> None:
    class Mixed(CliStub):
        def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
            v = super().run(items)
            first = items[0].custom_id
            v[first] = Verdict(first, PAYLOAD, backend="anthropic", batch=True)
            return v

    rep = ScoreReport()
    score_conversations([conv()], CFG, Mixed(), roles=ROLES, report=rep)
    assert rep.backend == "anthropic+claude_cli"


# --- build + manifest ------------------------------------------------------------------------


def test_build_records_backend_in_manifest_and_prints_plan(tmp_path: Path) -> None:
    notes: list[str] = []
    res = build_result(tmp_path / "o", CliStub(), on_note=notes.append, score_limit=2)
    build = res.manifest["build"]
    assert build["score_backend"] == CLI_BACKEND and build["score_limit"] == 2
    assert build["score_cli_version"] == "2.1.337"
    assert res.score_backend == CLI_BACKEND and res.score_limit == 2
    assert any("subscription, no API charge" in n for n in notes)
    plain = build_result(tmp_path / "p", StubJudge())
    assert plain.manifest["build"]["score_backend"] == "anthropic"
    assert plain.score_limit is None


# --- cli_ops: preflight, overrides, exit codes -----------------------------------------------


def test_claude_cli_scorer_needs_no_api_key(settings: Settings) -> None:
    assert settings.anthropic_api_key is None
    cfg = make_cfg().model_copy(
        update={"score": ScoreConfig(judge=JudgeConfig(backend="claude_cli", model="claude-test"))}
    )
    scorer = cli_ops.make_scorer(cfg, settings)
    assert isinstance(scorer, ClaudeCliJudge) and scorer.concurrency == 4


def test_anthropic_scorer_still_needs_the_key_and_names_the_cli_option(
    settings: Settings,
) -> None:
    with pytest.raises(PublishRefused, match="ANTHROPIC_API_KEY.*claude_cli"):
        cli_ops.make_scorer(make_cfg(), settings)


def test_backend_override_and_neutral_store_name() -> None:
    cfg = make_cfg()
    cli_cfg = cli_ops.with_backend(cfg, "claude_cli")
    assert cli_cfg.score.judge.backend == "claude_cli" and cfg.score.judge.backend == "anthropic"
    assert cli_ops.with_backend(cfg, None) is cfg
    assert cli_ops.score_run_name(cfg) == cli_ops.score_run_name(cli_cfg)  # resume across


def patch_cli(monkeypatch: pytest.MonkeyPatch, *, run_error: Exception | None = None) -> None:
    def ready(self: ClaudeCliJudge) -> CliInfo:
        self.info = CliInfo("2.1.337", "claude.ai")
        return self.info

    def run(self: ClaudeCliJudge, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> Any:
        if run_error is not None:
            raise run_error
        return CliStub().run(items)

    monkeypatch.setattr(ClaudeCliJudge, "check_ready", ready)
    monkeypatch.setattr(ClaudeCliJudge, "run", run)


def test_pilot_build_with_cli_backend_needs_no_key(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_cli(monkeypatch)
    logs: list[str] = []
    opts = cli_ops.BuildOptions(
        write_config(tmp_path),
        no_publish=True,
        judge_backend="claude_cli",
        score_limit=2,
    )
    code, out = cli_ops.run_build(settings, opts, logs.append, analyzer=lambda t: [])
    assert code == 0 and out["status"] == "built_local" and out["scored"] is True
    assert out["score_backend"] == "claude_cli" and out["score_limit"] == 2
    assert out["out_dir"].endswith("-scored-score2")
    assert any("subscription login" in m for m in logs)
    manifest = json.loads((Path(out["out_dir"]) / "manifest.json").read_text())
    assert manifest["build"]["score_backend"] == "claude_cli"


def test_score_limit_is_never_publishable(settings: Settings, tmp_path: Path) -> None:
    opts = cli_ops.BuildOptions(write_config(tmp_path), score_limit=5)
    code, out = cli_ops.run_build(settings, opts, lambda m: None)
    assert code == 3 and "--no-publish" in out["error"]
    for bad in (
        cli_ops.BuildOptions(write_config(tmp_path), no_publish=True, score_limit=0),
        cli_ops.BuildOptions(write_config(tmp_path), no_publish=True, no_score=True, score_limit=5),
    ):
        assert cli_ops.run_build(settings, bad, lambda m: None)[0] == 3


def test_not_logged_in_is_refused_before_the_pipeline(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def not_ready(self: ClaudeCliJudge) -> CliInfo:
        raise JudgeAuthError("claude is not logged in: run `claude`, then `/login`")

    monkeypatch.setattr(ClaudeCliJudge, "check_ready", not_ready)
    opts = cli_ops.BuildOptions(write_config(tmp_path), no_publish=True, judge_backend="claude_cli")
    code, out = cli_ops.run_build(settings, opts, lambda m: None, analyzer=lambda t: [])
    assert code == 3 and "/login" in out["error"]


def test_usage_limit_pauses_with_reset_and_a_resumable_exit(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_cli(monkeypatch, run_error=JudgeLimitReached("limit; Re-run to resume", "3pm"))
    opts = cli_ops.BuildOptions(write_config(tmp_path), no_publish=True, judge_backend="claude_cli")
    code, out = cli_ops.run_build(settings, opts, lambda m: None, analyzer=lambda t: [])
    assert code == 1 and out["status"] == "paused_usage_limit" and out["reset"] == "3pm"


# --- publish guards --------------------------------------------------------------------------


def test_publish_refuses_a_pilot(tmp_path: Path) -> None:
    res = build_result(tmp_path / "o", CliStub(), score_limit=2)
    with pytest.raises(PublishRefused, match="pilot"):
        pub.publish(None, None, make_cfg(), res, git=GIT)  # type: ignore[arg-type]


def test_publish_refuses_a_limit_pilot_and_an_empty_opd_source(tmp_path: Path) -> None:
    res = build_result(tmp_path / "a", None)
    res.manifest["build"]["limit"] = 5
    with pytest.raises(PublishRefused, match="--limit pilot"):
        pub.publish(None, None, make_cfg(), res, git=GIT)  # type: ignore[arg-type]
    res.manifest["build"]["limit"] = None
    res.manifest["mix"]["empty_sources"] = ["voice"]
    with pytest.raises(PublishRefused, match="empty OPD source"):
        pub.publish(None, None, make_cfg(), res, git=GIT)  # type: ignore[arg-type]


def test_card_and_tags_name_the_backend(tmp_path: Path) -> None:
    cli = build_result(tmp_path / "a", CliStub())
    card = pub.render_card(make_cfg(), cli, "v1", git_commit=GIT[0], git_dirty=False)
    assert "via Claude Code CLI" in card
    api = build_result(tmp_path / "b", StubJudge())
    card = pub.render_card(make_cfg(), api, "v1", git_commit=GIT[0], git_dirty=False)
    assert "via Anthropic API" in card
    assert pub._run_tags(cli, "v1", "new")["score_backend"] == CLI_BACKEND

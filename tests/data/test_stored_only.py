"""``cxv data build --stored-only``, partial publish and approve refusing it [1.7, 1.5].

Fakes only: a real ``JudgeStore`` on a temp dir, the in-memory Hub of ``test_publish`` and a
sqlite MLflow. Anything that could start ``claude`` or call the API raises.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anthropic
import pytest
from build_helpers import StubJudge, build_result, make_cfg, patch_loaders, write_config
from test_grounded import data_dir  # noqa: F401
from test_publish import REPO, FakeHub, run_publish, seed_eval

from cx_voice.common import judge, judge_cli
from cx_voice.common.env import Settings
from cx_voice.common.judge import JudgeError, JudgeItem, JudgeStore, Verdict
from cx_voice.common.tracking import Tracker
from cx_voice.data import cli_ops
from cx_voice.data import publish as pub
from cx_voice.data.build import BuildResult, build_dataset
from cx_voice.data.format import FrozenEvalError
from cx_voice.data.publish import PublishRefused
from cx_voice.data.score import (
    StoredMiss,
    StoredOnlyJudge,
    build_spec,
    make_stored_only_judge,
)


@pytest.fixture(autouse=True)
def _fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


class Recorder(StubJudge):
    """Scores everything 0.9 and remembers the items it saw (to fill a store)."""

    def __init__(self) -> None:
        self.items: list[JudgeItem] = []

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        self.items += items
        return super().run(items, mode=mode)


def fill_store(run_dir: Path, tmp_path: Path, *, keep: float) -> tuple[int, int]:
    """Run one full build with a recorder, store ``keep`` of its verdicts; ``(stored, total)``."""
    rec = Recorder()
    build_result(tmp_path / "fill", rec)
    store = JudgeStore(run_dir, build_spec(make_cfg().score))
    n = max(1, int(len(rec.items) * keep)) if keep < 1 else len(rec.items)
    for item in rec.items[:n]:
        v = StubJudge.run(rec, [item])[item.custom_id]
        store.put(item.content_sha, v)
    return n, len(rec.items)


def snapshot(root: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()
    }


def stored_build(tmp_path: Path, run_dir: Path, name: str = "out") -> BuildResult:
    scorer = make_stored_only_judge(make_cfg().score, run_dir)
    return build_result(tmp_path / name, scorer, stored_only=True)


@pytest.fixture
def partial_build(tmp_path: Path) -> BuildResult:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.5)
    res = stored_build(tmp_path, run_dir)
    assert res.partial
    return res


# --- scoring ---------------------------------------------------------------------------------


def test_stored_only_scores_stored_turns_and_counts_the_rest(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    stored, total = fill_store(run_dir, tmp_path, keep=0.5)
    res = stored_build(tmp_path, run_dir)
    score = res.reports["score"]
    assert score.stored_only and score.sent == stored
    assert score.scored == stored and score.eligible_turns == total
    assert score.unscored["stored_only"] == total - stored > 0
    assert (res.turns_scored, res.turns_total) == (stored, total)
    b = res.manifest["build"]
    assert b["stored_only"] is True and b["partial"] is True
    assert (b["turns_scored"], b["turns_total"]) == (stored, total)
    assert res.metrics["score.partial"] == 1.0
    assert res.metrics["score.stored_only"] == 1.0
    assert res.metrics["score.unscored.stored_only"] == total - stored


def test_stored_only_with_every_verdict_stored_is_complete(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=1.0)
    res = stored_build(tmp_path, run_dir)
    assert res.stored_only and not res.partial
    assert res.manifest["build"]["partial"] is False


def test_stored_only_is_not_a_pilot(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.5)
    res = stored_build(tmp_path, run_dir)
    assert res.score_limit is None and res.manifest["build"]["limit"] is None


def test_stored_only_needs_the_store_judge(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="StoredOnlyJudge"):
        build_dataset(
            make_cfg(),
            tmp_path / "o",
            eval_version=1,
            scorer=StubJudge(),
            stored_only=True,
        )


def test_store_judge_run_raises_on_a_miss_instead_of_judging(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.5)
    sj = make_stored_only_judge(make_cfg().score, run_dir)
    with pytest.raises(StoredMiss):
        sj.run([JudgeItem("nope", "text")])


def test_store_judge_needs_a_read_only_store(tmp_path: Path) -> None:
    store = JudgeStore(tmp_path / "s", build_spec(make_cfg().score))
    with pytest.raises(ValueError, match="read-only"):
        StoredOnlyJudge(store)


# --- the store stays untouched ---------------------------------------------------------------


def test_missing_or_empty_store_is_an_error_and_is_not_created(tmp_path: Path) -> None:
    with pytest.raises(JudgeError, match="missing or empty"):
        make_stored_only_judge(make_cfg().score, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_stored_build_does_not_change_the_store(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.5)
    before = snapshot(run_dir)
    stored_build(tmp_path, run_dir)
    assert snapshot(run_dir) == before


def test_torn_last_line_is_skipped_but_not_truncated(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.5)
    with (run_dir / "verdicts.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "torn", "sha"')  # a writer is mid-append
    before = snapshot(run_dir)
    sj = make_stored_only_judge(make_cfg().score, run_dir)
    assert sj.store.torn_lines == 1
    assert snapshot(run_dir) == before


def test_read_only_store_refuses_writes(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.5)
    store = JudgeStore(run_dir, build_spec(make_cfg().score), read_only=True)
    with pytest.raises(JudgeError, match="read-only"):
        store.put("x", Verdict("a", None, "r"))


# --- no call, structurally -------------------------------------------------------------------


def boom(*_a: Any, **_k: Any) -> Any:
    raise AssertionError("claude, a process or the Anthropic API was reached")


def test_cli_stored_only_never_reaches_claude_or_the_api(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = write_config(tmp_path)
    settings = settings.model_copy(update={"cxv_claude_bin": "/nonexistent"})
    cfg = cli_ops.load_data_config(cfg_path, env=cli_ops.config_env(settings))
    run_dir = settings.cxv_runs_dir / "score" / cli_ops.score_run_name(cfg)
    stored, total = fill_store(run_dir, tmp_path, keep=0.5)
    for cls, name in (
        (judge_cli.ClaudeCliJudge, "run"),
        (judge_cli.ClaudeCliJudge, "check_ready"),
        (judge.Judge, "run"),
    ):
        monkeypatch.setattr(cls, name, boom)
    real_popen = subprocess.Popen

    def only_git(cmd: Any, *a: Any, **k: Any) -> Any:  # git_state reads the commit: allowed
        if Path(list(cmd)[0]).name != "git":
            boom()
        return real_popen(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", only_git)
    monkeypatch.setattr(anthropic, "Anthropic", boom)
    monkeypatch.setattr(judge, "make_client", boom)
    monkeypatch.setattr(cli_ops, "make_client", boom)
    monkeypatch.setattr(cli_ops, "make_scorer", boom)
    before = snapshot(run_dir)

    opts = cli_ops.BuildOptions(
        cfg_path, no_publish=True, stored_only=True, out_dir=tmp_path / "built"
    )
    code, out = cli_ops.run_build(settings, opts, print, analyzer=lambda t: [])
    assert code == 0, out
    assert out["stored_only"] is True and out["partial"] is True
    assert snapshot(run_dir) == before


def test_cli_stored_only_with_a_missing_store_is_exit_1_and_creates_nothing(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge_cli.ClaudeCliJudge, "check_ready", boom)
    opts = cli_ops.BuildOptions(
        write_config(tmp_path), no_publish=True, stored_only=True, out_dir=tmp_path / "o"
    )
    code, out = cli_ops.run_build(settings, opts, print, analyzer=lambda t: [])
    assert code == cli_ops.EXIT_ERROR and "missing or empty" in out["error"]
    assert not (settings.cxv_runs_dir / "score").exists()


@pytest.mark.parametrize(
    ("kw", "text"),
    [({"no_score": True}, "--no-score"), ({"score_limit": 5}, "--score-limit")],
)
def test_cli_rejects_stored_only_with_no_score_and_score_limit(
    settings: Settings, tmp_path: Path, kw: dict[str, Any], text: str
) -> None:
    opts = cli_ops.BuildOptions(
        write_config(tmp_path),
        no_publish=True,
        stored_only=True,
        **kw,  # type: ignore[arg-type]
    )
    code, out = cli_ops.run_build(settings, opts, print)
    assert code == cli_ops.EXIT_REFUSED and text in out["error"]


# --- partial publish -------------------------------------------------------------------------


def test_partial_publish_pushes_no_eval_and_creates_no_eval_tag(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, partial_build, freeze=False)
    assert done.partial and done.eval_state == "skipped" and done.version == "v1"
    assert hub.events == ["v1"] and set(hub.tags) == {"v1"}
    files = hub.uploads[0]["files"]
    assert not any("eval" in f.split("/")[:-1] or "eval" in f for f in files if f != "README.md")
    assert {"sft/train.jsonl", "sft/test.jsonl", "opsd/voice.jsonl", "manifest.json"} <= set(files)
    assert any(pub.is_eval_file(n) for n in partial_build.manifest["files"])  # built, not pushed
    pushed = json.loads(hub.read_file(REPO, "dataset", "manifest.json", "v1"))
    assert not any(pub.is_eval_file(n) for n in pushed["files"])
    assert pushed["build"]["partial"] is True


def test_partial_publish_does_not_check_a_frozen_eval(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    seed_eval(hub, b'{"a different frozen eval": 1}\n')  # would raise EvalFrozenError normally
    done = run_publish(hub, tracker, partial_build, freeze=False)
    assert done.eval_state == "skipped"
    assert hub.tags["eval-v1"] == "f" * 40 and hub.events == ["v1"]
    assert all("eval" not in f for f in hub.uploads[0]["files"] if f != "README.md")


def test_partial_publish_needs_no_freeze_flag(tracker: Tracker, partial_build: BuildResult) -> None:
    # partial builds are scored, so the unscored freeze rule does not apply either
    assert run_publish(FakeHub(), tracker, partial_build, freeze=False).partial


def test_partial_card_banner_is_on_top_and_lists_no_eval_file(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    run_publish(hub, tracker, partial_build)
    card = hub.read_file(REPO, "dataset", "README.md", "v1").decode()
    body = card.split("---\n", 2)[2].lstrip()
    r = partial_build
    assert body.startswith(
        f"> **PARTIAL: {r.turns_scored} of {r.turns_total} turns scored (stored-only build); "
        "eval set not included or frozen; not for approval; the complete scored set will be a "
        "later version**"
    )
    assert "eval/eval-v1.jsonl" not in card and "No eval file is included" in card


def test_partial_mlflow_tags(tracker: Tracker, partial_build: BuildResult) -> None:
    done = run_publish(FakeHub(), tracker, partial_build)
    tags = tracker.get_run_tags(done.run_id)
    assert tags["cxv.partial"] == "true"
    assert tags["cxv.turns_scored"] == str(partial_build.turns_scored)
    assert tags["cxv.turns_total"] == str(partial_build.turns_total)
    assert tags["eval_state"] == "skipped"


def test_complete_stored_only_build_publishes_normally_with_the_eval_tag(
    tracker: Tracker, tmp_path: Path
) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=1.0)
    res = stored_build(tmp_path, run_dir)
    hub = FakeHub()
    done = run_publish(hub, tracker, res, freeze=False)
    assert not done.partial and done.eval_state == "new"
    assert hub.events == ["eval-v1", "v1"]
    assert "cxv.partial" not in tracker.get_run_tags(done.run_id)
    assert pub.approve(hub, tracker, REPO, "v1").scored  # type: ignore[arg-type]


# --- approve ---------------------------------------------------------------------------------


def test_approve_refuses_a_partial_version_with_no_override(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, partial_build)
    for allow in (False, True):
        with pytest.raises(PublishRefused, match="PARTIAL"):
            pub.approve(hub, tracker, REPO, "v1", allow_unscored=allow)  # type: ignore[arg-type]
    assert "v1-approved" not in hub.tags
    assert "approved" not in tracker.get_run_tags(done.run_id)


def test_approve_refuses_partial_from_the_manifest_when_the_tag_is_missing(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, partial_build)
    tracker.set_tags(done.run_id, {"cxv.partial": "false"})  # tag tampered; the manifest says so
    with pytest.raises(PublishRefused, match="PARTIAL"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]


def test_approve_through_cli_ops_is_exit_3(
    settings: Settings, tracker: Tracker, partial_build: BuildResult, tmp_path: Path
) -> None:
    hub = FakeHub()
    run_publish(hub, tracker, partial_build)
    code, out = cli_ops.run_approve(
        settings,
        "v1",
        True,
        hub=hub,
        tracker=tracker,
        config=write_config(tmp_path),  # type: ignore[arg-type]
    )
    assert code == cli_ops.EXIT_REFUSED and "PARTIAL" in out["error"]


# --- review follow-ups -----------------------------------------------------------------------


def test_second_stored_only_run_into_the_same_dir_after_the_store_grew(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.3)
    first = stored_build(tmp_path, run_dir, "same")
    eval_file = tmp_path / "same" / "eval" / "eval-v1.jsonl"
    before = eval_file.read_bytes()
    fill_store(run_dir, tmp_path, keep=0.7)  # the paused scoring run made more progress
    second = stored_build(tmp_path, run_dir, "same")  # used to raise FrozenEvalError
    assert second.partial and second.turns_scored > first.turns_scored
    assert eval_file.read_bytes() != before  # eval membership moved: nothing was frozen


def test_partial_then_full_build_publishes_v2_with_eval_and_approves(
    tracker: Tracker, partial_build: BuildResult, tmp_path: Path
) -> None:
    hub = FakeHub()
    run_publish(hub, tracker, partial_build)
    full_dir = tmp_path / "full_store"
    fill_store(full_dir, tmp_path, keep=1.0)
    full = stored_build(tmp_path, full_dir, "full")
    done = run_publish(hub, tracker, full, freeze=False)
    assert done.version == "v2" and not done.partial and done.eval_state == "new"
    assert hub.events == ["v1", "eval-v1", "v2"]
    assert "eval/eval-v1.jsonl" in hub.uploads[1]["files"]
    assert pub.approve(hub, tracker, REPO, "v2").scored  # type: ignore[arg-type]
    with pytest.raises(PublishRefused, match="PARTIAL"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]


def test_partial_publish_keeps_local_manifest_and_strips_grounded_eval(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    gname = "grounded/eval/eval-grounded-v1.jsonl"
    gdir = partial_build.out_dir / "grounded" / "eval"
    gdir.mkdir(parents=True)
    (gdir / "eval-grounded-v1.jsonl").write_text("{}\n")
    entry = {"rows": 1, "sha256": hashlib.sha256(b"{}\n").hexdigest()}
    partial_build.manifest["files"][gname] = entry
    partial_build.manifest["build"]["grounded"] = {"variants": {"files": {gname: entry}}}
    (partial_build.out_dir / "grounded" / "manifest.json").write_text(
        json.dumps({"files": {gname: entry}, "template": {"id": "t"}, "eval_freeze": None})
    )
    local = partial_build.out_dir / "manifest.json"
    hub = FakeHub()
    run_publish(hub, tracker, partial_build)
    assert gname not in hub.uploads[0]["files"]
    pushed = json.loads(hub.read_file(REPO, "dataset", "manifest.json", "v1"))
    assert gname not in pushed["files"]
    assert gname not in pushed["build"]["grounded"]["variants"]["files"]
    assert not any(pub.is_eval_file(n) for n in pushed["files"])
    kept = json.loads(local.read_text())  # local copy is whole, and linked to its MLflow run
    assert "eval/eval-v1.jsonl" in kept["files"] and gname in kept["files"]
    assert gname in kept["build"]["grounded"]["variants"]["files"]
    assert (
        kept["build"]["mlflow_run_id"]
        == json.loads(hub.read_file(REPO, "dataset", "manifest.json", "v1"))["build"][
            "mlflow_run_id"
        ]
    )


def test_approve_refuses_with_only_the_mlflow_tag_set(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, partial_build)
    manifest = json.loads(hub.files[(done.revision, "manifest.json")])
    manifest["build"]["partial"] = False
    hub.files[(done.revision, "manifest.json")] = json.dumps(manifest).encode()
    with pytest.raises(PublishRefused, match="PARTIAL"):
        pub.approve(hub, tracker, REPO, "v1", allow_unscored=True)  # type: ignore[arg-type]


def test_approve_refuses_when_the_manifest_is_unreadable(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, partial_build)
    tracker.set_tags(done.run_id, {"cxv.partial": "false"})
    hub.files[(done.revision, "manifest.json")] = b"not json"
    with pytest.raises(PublishRefused, match="cannot read"):
        pub.approve(hub, tracker, REPO, "v1", allow_unscored=True)  # type: ignore[arg-type]
    assert "v1-approved" not in hub.tags


def test_run_params_do_not_log_a_real_backend_for_stored_only(tmp_path: Path) -> None:
    cfg = make_cfg()
    base = tmp_path / "c.yaml"
    plain = cli_ops.run_params(cfg, cli_ops.BuildOptions(base), None)
    stored = cli_ops.run_params(cfg, cli_ops.BuildOptions(base, stored_only=True), None)
    assert plain["build.judge_backend"] == "anthropic"
    assert stored["build.judge_backend"] == "stored" and stored["build.stored_only"] is True


# --- grounded configs: the label stage must not be able to call a judge ----------------------


def grounded_opts(path: Path, tmp_path: Path, **kw: Any) -> cli_ops.BuildOptions:
    base: dict[str, Any] = {
        "no_publish": True,
        "stored_only": True,
        "label_splits": ("train", "test", "eval"),
        "out_dir": tmp_path / "g",
    }
    return cli_ops.BuildOptions(path, **{**base, **kw})


@pytest.mark.parametrize("flags", [{"label_all": True}, {"label_limit": 5}, {}])
def test_stored_only_on_a_grounded_config_refuses_a_paid_label_stage(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: dict[str, Any],
) -> None:
    from test_label_cache_only_build import grounded_config

    monkeypatch.setattr(cli_ops, "make_labeller", boom)
    monkeypatch.setattr(cli_ops, "make_scorer", boom)
    code, out = cli_ops.run_build(
        settings, grounded_opts(grounded_config(tmp_path), tmp_path, **flags), print
    )
    assert code == cli_ops.EXIT_REFUSED == 3 and "--no-label" in out["error"]


def test_stored_only_with_label_cache_only_makes_no_call(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> None:
    from test_label_cache_only_build import _StoreWriter, grounded_config
    from test_label_cache_only_build import options as label_options

    from cx_voice.common.config import load_data_config
    from cx_voice.data import label as lb

    path = grounded_config(tmp_path)
    cfg = load_data_config(path, env=cli_ops.config_env(settings, no_score=True))
    run_dir = settings.cxv_runs_dir / "label" / lb.label_run_name(cfg.score)
    writer = _StoreWriter(run_dir, cfg)
    first = label_options(path, tmp_path, out_dir=tmp_path / "first")
    code, out = cli_ops.run_build(settings, first, print, analyzer=lambda t: [], label_judge=writer)
    assert code == 0 and writer.written > 0, out
    fill_store(settings.cxv_runs_dir / "score" / cli_ops.score_run_name(cfg), tmp_path, keep=0.5)
    for cls, name in (
        (judge_cli.ClaudeCliJudge, "run"),
        (judge_cli.ClaudeCliJudge, "check_ready"),
        (judge.Judge, "run"),
    ):
        monkeypatch.setattr(cls, name, boom)
    monkeypatch.setattr(judge, "make_client", boom)
    monkeypatch.setattr(cli_ops, "make_client", boom)
    monkeypatch.setattr(cli_ops, "make_scorer", boom)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: ("abc1234", False))
    opts = grounded_opts(
        path, tmp_path, label_limit=50, label_cache_only=True, out_dir=tmp_path / "second"
    )
    code, out = cli_ops.run_build(settings, opts, print, analyzer=lambda t: [])
    assert code == 0 and out["partial"] is True, out


def test_approve_refuses_a_manifest_without_an_eval_file(
    tracker: Tracker, partial_build: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, partial_build)
    tracker.set_tags(done.run_id, {"cxv.partial": "false"})
    manifest = json.loads(hub.files[(done.revision, "manifest.json")])
    manifest["build"]["partial"] = False
    hub.files[(done.revision, "manifest.json")] = json.dumps(manifest).encode()
    with pytest.raises(PublishRefused, match="no eval file"):
        pub.approve(hub, tracker, REPO, "v1", allow_unscored=True)  # type: ignore[arg-type]
    assert "v1-approved" not in hub.tags


def test_complete_stored_only_run_after_a_partial_one_in_the_same_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.3)
    assert stored_build(tmp_path, run_dir, "same").partial
    eval_file = tmp_path / "same" / "eval" / "eval-v1.jsonl"
    before = eval_file.read_bytes()
    fill_store(run_dir, tmp_path, keep=1.0)
    done = stored_build(tmp_path, run_dir, "same")  # the leftover eval file froze nothing
    assert not done.partial and eval_file.read_bytes() != before
    eval_file.write_bytes(b"{}\n")  # a complete build's eval file is checked again
    with pytest.raises(FrozenEvalError):
        stored_build(tmp_path, run_dir, "same")


def test_grounded_complete_stored_only_run_after_a_partial_one_in_the_same_dir(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> None:
    from test_label_cache_only_build import _StoreWriter, grounded_config

    from cx_voice.common.config import load_data_config
    from cx_voice.data import label as lb

    path = grounded_config(tmp_path)
    cfg = load_data_config(path, env=cli_ops.config_env(settings, no_score=False))
    writer = _StoreWriter(settings.cxv_runs_dir / "label" / lb.label_run_name(cfg.score), cfg)
    rec = Recorder()
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: ("abc1234", False))
    fill = grounded_opts(path, tmp_path, stored_only=False, label_limit=50, out_dir=tmp_path / "f")
    code, out = cli_ops.run_build(
        settings, fill, print, scorer=rec, analyzer=lambda t: [], label_judge=writer
    )
    assert code == 0 and rec.items, out
    store = JudgeStore(
        settings.cxv_runs_dir / "score" / cli_ops.score_run_name(cfg), build_spec(cfg.score)
    )

    def keep(share: float) -> None:
        for item in rec.items[: int(len(rec.items) * share)]:
            store.put(item.content_sha, StubJudge.run(rec, [item])[item.custom_id])

    for cls, name in ((judge_cli.ClaudeCliJudge, "run"), (judge.Judge, "run")):
        monkeypatch.setattr(cls, name, boom)
    monkeypatch.setattr(judge_cli.ClaudeCliJudge, "check_ready", boom)
    monkeypatch.setattr(judge, "make_client", boom)
    monkeypatch.setattr(cli_ops, "make_client", boom)
    monkeypatch.setattr(cli_ops, "make_scorer", boom)
    opts = grounded_opts(
        path, tmp_path, label_limit=50, label_cache_only=True, out_dir=tmp_path / "same"
    )
    gname = tmp_path / "same" / "grounded" / "eval" / "eval-grounded-v1.jsonl"
    keep(0.3)
    code, out = cli_ops.run_build(settings, opts, print, analyzer=lambda t: [])
    assert code == 0 and out["partial"] is True and gname.exists(), out
    gname.write_bytes(b"{}\n")  # a leftover that differs: it was never frozen
    keep(1.0)
    code, out = cli_ops.run_build(settings, opts, print, analyzer=lambda t: [])
    assert code == 0 and out["partial"] is False, out
    assert gname.read_bytes() != b"{}\n"
    gname.write_bytes(b"{}\n")  # after a complete build the grounded eval file is checked again
    code, out = cli_ops.run_build(settings, opts, print, analyzer=lambda t: [])
    assert code == cli_ops.EXIT_REFUSED and "bump the eval version" in out["error"], out
    assert gname.read_bytes() == b"{}\n"


def test_partial_build_into_a_complete_dir_keeps_its_frozen_eval(tmp_path: Path) -> None:
    full, part = tmp_path / "full_store", tmp_path / "part_store"
    fill_store(full, tmp_path, keep=1.0)
    fill_store(part, tmp_path, keep=0.3)
    assert not stored_build(tmp_path, full, "same").partial
    eval_file = tmp_path / "same" / "eval" / "eval-v1.jsonl"
    frozen = eval_file.read_bytes()
    with pytest.raises(FrozenEvalError):
        stored_build(tmp_path, part, "same")
    assert eval_file.read_bytes() == frozen

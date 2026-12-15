"""Freeze flags, preflight refusals and a real (fixture) build with the index [G.11]."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import typer
from build_helpers import PERSONA, patch_loaders
from build_helpers import make_cfg as plain_cfg
from test_freeze_variants import make_result
from test_grounded import data_dir  # noqa: F401
from test_label_cache_only_build import _StoreWriter, grounded_config
from test_stored_only import fill_store
from test_variants import make_cfg as grounded_cfg
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.common.config import load_data_config
from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker, TrackingServerError
from cx_voice.data import build as build_mod
from cx_voice.data import cli_ops, freeze_ops
from cx_voice.data import eval_freeze as fz
from cx_voice.data import label as lb
from cx_voice.data.build import build_dataset
from cx_voice.data.score import make_stored_only_judge
from cx_voice.data.variants import write_variants

ALL = ("train", "test", "eval")


def opts(**kw: Any) -> cli_ops.BuildOptions:
    return cli_ops.BuildOptions(Path("x.yaml"), **kw)


# --- the guard: every refusal of spec 1 ------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "grounded", "word"),
    [
        ({"replace_provisional_eval": True, "no_score": True}, True, "scored build"),
        ({"replace_provisional_eval": True, "limit": 5, "no_publish": True}, True, "--limit"),
        ({"replace_provisional_eval": True, "score_limit": 5, "no_publish": True}, True, "--score"),
        ({"replace_provisional_eval": True, "label_limit": 5, "no_publish": True}, True, "--label"),
        ({"replace_provisional_eval": True}, False, "grounded block"),
        ({"allow_provisional": True, "no_publish": True}, True, "--no-publish"),
        ({"allow_provisional": True}, False, "grounded block"),
        ({"freeze_unscored_eval": True, "limit": 5, "no_publish": True}, True, "--freeze-unscored"),
        ({"freeze_unscored_eval": True, "label_limit": 5, "no_publish": True}, True, "--label"),
        (
            {"no_score": True, "label_splits": ALL},
            True,
            "--freeze-unscored-eval",
        ),  # unscored, publishes, no flag
        (
            {"no_score": True, "freeze_unscored_eval": True, "label_splits": ALL},
            True,
            "--allow-provisional",
        ),
    ],
)
def test_guard_refuses(kw: dict[str, Any], grounded: bool, word: str) -> None:
    cfg = grounded_cfg() if grounded else plain_cfg()
    msg = freeze_ops.freeze_guard(cfg, opts(**kw))
    assert msg is not None and word in msg


@pytest.mark.parametrize(
    ("kw", "grounded"),
    [
        ({}, True),
        ({"replace_provisional_eval": True}, True),
        ({"no_score": True, "no_publish": True}, True),
        ({"no_score": True, "freeze_unscored_eval": True, "allow_provisional": True}, True),
        ({"freeze_unscored_eval": True, "no_publish": True}, True),  # no effect on a scored build
        ({"stored_only": True}, True),
        ({"no_score": True}, True),  # retrieve-only / train labels: no grounded eval to guard
        ({"no_score": True}, False),  # plain config: unchanged (the plain preflight decides)
        ({"freeze_unscored_eval": True, "no_publish": True, "no_score": True}, False),
    ],
)
def test_guard_allows(kw: dict[str, Any], grounded: bool) -> None:
    cfg = grounded_cfg() if grounded else plain_cfg()
    assert freeze_ops.freeze_guard(cfg, opts(**kw)) is None


def test_would_freeze_follows_the_spec_definition() -> None:
    g, p = grounded_cfg(), plain_cfg()
    ev = ALL
    assert freeze_ops.would_freeze(g, opts(label_splits=ev))
    assert freeze_ops.would_freeze(g, opts(label_splits=ev, stored_only=True))  # may end complete
    assert not freeze_ops.would_freeze(g, opts(label_splits=("train",)))  # no eval labels
    assert not freeze_ops.would_freeze(g, opts(label_splits=ev, no_score=True))
    assert freeze_ops.would_freeze(
        g, opts(label_splits=ev, no_score=True, freeze_unscored_eval=True)
    )
    for pilot in ({"limit": 3}, {"score_limit": 3}, {"label_limit": 3}):
        assert not freeze_ops.would_freeze(g, opts(label_splits=ev, **pilot))
    assert not freeze_ops.would_freeze(p, opts(label_splits=ev))  # no grounded block


# --- builds through run_build ----------------------------------------------------------------


def build_opts(path: Path, tmp_path: Path, out: str, **kw: Any) -> cli_ops.BuildOptions:
    base: dict[str, Any] = {
        "no_publish": True,
        "no_score": True,
        "freeze_unscored_eval": True,
        "label_all": True,
        "label_splits": ALL,
        "out_dir": tmp_path / out,
    }
    return cli_ops.BuildOptions(path, **{**base, **kw})


def fake_variants(
    monkeypatch: pytest.MonkeyPatch, seen: list[dict[str, Any]] | None = None
) -> None:
    """The fixture corpus is too small for ``min_grounded_share`` and has no eval items: swap
    the variants stage for ``write_variants`` over a synthetic result (the freeze wiring)."""

    def run(cfg: Any, out_dir: Path, grounded: Any, filler: Any, **kw: Any) -> dict[str, Any]:
        if seen is not None:
            seen.append({"scored": kw["scored"], "partial": kw["partial"], "pilot": kw["pilot"]})
        return write_variants(
            make_result(), out_dir, kw["eval_version"], pilot=kw["pilot"], note=kw["note"],
            scored=kw["scored"], check_frozen=kw["check_frozen"], freeze=kw["freeze"],
            partial=kw["partial"],
        )  # fmt: skip

    monkeypatch.setattr(build_mod, "run_variants", run)


@pytest.fixture
def pipeline(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> Path:
    patch_loaders(monkeypatch)
    fake_variants(monkeypatch)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: ("abc1234", False))
    return grounded_config(tmp_path)


def test_guard_refuses_before_the_pipeline(
    settings: Settings, pipeline: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("the pipeline started")

    monkeypatch.setattr(cli_ops, "build_dataset", boom)
    for kw in ({"replace_provisional_eval": True}, {"allow_provisional": True}):
        code, out = cli_ops.run_build(settings, build_opts(pipeline, tmp_path, "o", **kw), print)
        assert code == 3 and out["status"] == "refused", out


def test_a_build_that_would_freeze_needs_an_mlflow_run_even_with_no_publish(
    settings: Settings, pipeline: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down(Tracker):
        def check_server(self, timeout_s: int = 10) -> None:
            raise TrackingServerError("down")

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("the pipeline started")

    monkeypatch.setattr(cli_ops, "build_dataset", boom)
    logs: list[str] = []
    code, out = cli_ops.run_build(
        settings,
        build_opts(pipeline, tmp_path, "o"),
        logs.append,
        tracker=Down(settings),
        analyzer=lambda t: [],  # the data extra is not what this test is about
    )
    assert code == 3 and "needs an MLflow run" in out["error"], out
    assert not (settings.cxv_runs_dir / "freeze").exists()
    # a build that would not freeze (pilot) still builds without tracking
    opts_pilot = build_opts(
        pipeline, tmp_path, "o2", label_all=False, label_limit=3, freeze_unscored_eval=False
    )
    monkeypatch.undo()
    patch_loaders(monkeypatch)
    fake_variants(monkeypatch)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: ("abc1234", False))
    code, out = cli_ops.run_build(
        settings, opts_pilot, logs.append, tracker=Down(settings), analyzer=lambda t: [],
        label_judge=_judge(settings, pipeline),
    )  # fmt: skip
    assert code == 0 and any("without a tracking run" in m for m in logs), out


def test_an_unreadable_index_refuses_before_the_pipeline(
    settings: Settings, pipeline: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = settings.cxv_runs_dir / "freeze" / "grounded-eval" / "t" / "eval-grounded-v1.json"
    key.parent.mkdir(parents=True)
    key.write_text("{")

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("the pipeline started")

    monkeypatch.setattr(cli_ops, "build_dataset", boom)
    code, out = cli_ops.run_build(settings, build_opts(pipeline, tmp_path, "o"), print)
    assert code == 3 and "freeze key file" in out["error"], out


def _judge(settings: Settings, path: Path) -> _StoreWriter:
    cfg = load_data_config(path, env=cli_ops.config_env(settings, no_score=True))
    return _StoreWriter(settings.cxv_runs_dir / "label" / lb.label_run_name(cfg.score), cfg)


def test_a_build_freezes_into_the_index_and_tracks_it(
    settings: Settings, pipeline: Path, tmp_path: Path, tracker: Tracker
) -> None:
    judge = _judge(settings, pipeline)
    code, out = cli_ops.run_build(
        settings, build_opts(pipeline, tmp_path, "a"), print,
        tracker=tracker, analyzer=lambda t: [], label_judge=judge,
    )  # fmt: skip
    assert code == 0 and out["status"] == "built_local", out
    gm = json.loads((tmp_path / "a" / "grounded" / "manifest.json").read_text())
    ef = gm["eval_freeze"]
    assert gm["provisional"] is True and ef["state"] == "new" and ef["scored"] is False
    plain = json.loads((tmp_path / "a" / "manifest.json").read_text())
    variants = plain["build"]["grounded"]["variants"]
    assert variants["eval_freeze"] == ef and variants["provisional"] is True
    assert plain["build"]["freeze_unscored_eval"] is True
    assert plain["build"]["replace_provisional_eval"] is False
    index = fz.FreezeIndex(settings.cxv_runs_dir)
    key = index.key_for_eval(1)
    assert key is not None and key.current.sha256 == ef["sha256"]
    run = tracker.client.get_run(key.current.mlflow_run_id)
    assert run.data.tags["cxv.eval_grounded_state"] == "new"
    assert run.data.tags["cxv.eval_provisional"] == "true"
    assert run.data.params["eval_grounded_sha256"] == ef["sha256"]
    names = {a.path for a in tracker.client.list_artifacts(run.info.run_id, "eval_freeze")}
    assert names == {"eval_freeze/eval-grounded-v1.json"}
    # the same build in another directory adopts the frozen bytes and writes nothing new
    code, out = cli_ops.run_build(
        settings, build_opts(pipeline, tmp_path, "b"), print,
        tracker=tracker, analyzer=lambda t: [], label_judge=judge,
    )  # fmt: skip
    assert code == 0 and "warnings" not in out
    gm2 = json.loads((tmp_path / "b" / "grounded" / "manifest.json").read_text())
    assert gm2["eval_freeze"]["state"] == "adopted" and gm2["eval_freeze"]["sha256"] == ef["sha256"]
    # without the flag an unscored build writes no grounded eval and leaves the index alone
    code, out = cli_ops.run_build(
        settings, build_opts(pipeline, tmp_path, "c", freeze_unscored_eval=False), print,
        tracker=tracker, analyzer=lambda t: [], label_judge=judge,
    )  # fmt: skip
    assert code == 0
    gm3 = json.loads((tmp_path / "c" / "grounded" / "manifest.json").read_text())
    assert gm3["skipped_files"] == {fz.grounded_path(1): "unscored_not_frozen"}
    assert not (tmp_path / "c" / fz.grounded_path(1)).exists()
    assert index.key_for_eval(1) == key


def test_a_partial_build_records_scored_false_and_never_freezes(
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,  # noqa: F811
) -> None:
    """#59 stored-only path: the scorer is not None, yet a PARTIAL build is unscored (spec 2.4)."""
    patch_loaders(monkeypatch)
    seen: list[dict[str, Any]] = []
    fake_variants(monkeypatch, seen)
    run_dir = tmp_path / "store"
    fill_store(run_dir, tmp_path, keep=0.5)
    cfg = grounded_cfg()
    c = fz.FreezeContext(
        index=fz.FreezeIndex(tmp_path / "runs"),
        provenance=fz.Provenance("", "cfg", "run1", "a" * 40, False),
        freeze_unscored_eval=True,
    )
    res = build_dataset(
        cfg, tmp_path / "out", eval_version=1, scorer=make_stored_only_judge(cfg.score, run_dir),
        stored_only=True, label_judge=_judge(settings, grounded_config(tmp_path)),
        label_all=True, label_splits=ALL, analyzer=lambda t: [], persona_path=PERSONA,
        freeze=c,
    )  # fmt: skip
    assert res.partial and res.scored is True  # the plain flag keeps its meaning
    assert seen == [{"scored": False, "partial": True, "pilot": False}]
    gm = json.loads((tmp_path / "out" / "grounded" / "manifest.json").read_text())
    assert gm["scored"] is False and gm["provisional"] is None
    assert gm["skipped_files"] == {fz.grounded_path(1): "partial_not_frozen"}
    assert gm["eval_freeze"]["state"] == "skipped"
    assert fz.FreezeIndex(tmp_path / "runs").all_keys() == []
    assert res.manifest["build"]["freeze_unscored_eval"] is True


# --- CLI wiring ------------------------------------------------------------------------------


def _options(*path: str) -> set[str]:
    """Option names of a command, read from the click command (not from rendered help text,
    which rich truncates by terminal width)."""
    cmd: Any = typer.main.get_command(cli.app)
    for name in path:
        cmd = cmd.commands[name]
    return {opt for param in cmd.params for opt in param.opts}


def test_cli_lists_the_flags_and_the_freeze_group() -> None:
    build = _options("data", "build")
    assert {"--replace-provisional-eval", "--allow-provisional", "--card-note"} <= build
    assert "--allow-provisional" in _options("eval", "grounded")
    group: Any = typer.main.get_command(cli.app).commands["data"].commands["freeze"]  # type: ignore[attr-defined]
    assert {"list", "register", "mark-published"} <= set(group.commands)


def test_cli_freeze_list_reads_the_runs_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CXV_RUNS_DIR", str(tmp_path / "runs"))
    res = CliRunner().invoke(cli.app, ["data", "freeze", "list"])
    assert res.exit_code == 0 and json.loads(res.output)["keys"] == []
    key = tmp_path / "runs" / "freeze" / "grounded-eval" / "t" / "eval-grounded-v1.json"
    key.parent.mkdir(parents=True)
    key.write_text("{")
    res = CliRunner().invoke(cli.app, ["data", "freeze", "list"])
    assert res.exit_code == 3 and json.loads(res.output)["status"] == "refused"

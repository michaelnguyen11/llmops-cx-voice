"""``cxv train run|finish`` wiring: options reach the logic, JSON on stdout, spec exit codes."""

from __future__ import annotations

import json

import pytest
from train_fakes import REPO, SECRET, complete_job
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.cli import app
from cx_voice.train import swift_compat
from cx_voice.train.run import RunDeps

runner = CliRunner()
SFT = str(REPO / "configs/swift/sft-qwen35-4b.yaml")
OPSD = str(REPO / "configs/swift/opsd-qwen35-4b.yaml")


@pytest.fixture(autouse=True)
def _wire(deps: RunDeps, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_settings", lambda: deps.settings)
    monkeypatch.setattr(cli, "_train_deps", lambda _s: deps)


def test_dry_run_json_and_exit_zero() -> None:
    result = runner.invoke(app, ["train", "run", SFT, "--data", "v1", "--dry-run"])
    out = json.loads(result.stdout)
    assert result.exit_code == 0 and out["status"] == "dry_run" and SECRET not in result.stdout


def test_refusal_exit_three_and_bad_flag_exit_two() -> None:
    result = runner.invoke(app, ["train", "run", SFT, "--data", "v9", "--dry-run"])
    assert result.exit_code == 3 and json.loads(result.stdout)["status"] == "refused"
    assert (
        runner.invoke(app, ["train", "run", SFT, "--data", "v1", "--max-steps", "0"]).exit_code == 2
    )


def test_no_wait_then_finish_with_session_env(
    deps: RunDeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CXV_SESSION", "envsession")
    args = ["train", "run", SFT, "--data", "v1", "--no-wait", "--no-push", "--pr", "7"]
    result = runner.invoke(app, args)
    out = json.loads(result.stdout)
    assert result.exit_code == 0 and out["status"] == "submitted"
    tags = deps.tracker.get_run_tags(out["parent_run_id"])
    assert tags["cxv.session"] == "envsession" and tags["cxv.pr"] == "7"
    early = runner.invoke(app, ["train", "finish", out["run_id"]])
    assert early.exit_code == 1 and json.loads(early.stdout)["status"] == "not_finished"
    complete_job(deps, deps.settings.cxv_runs_dir / out["run_id"], out["job_id"])
    done = runner.invoke(app, ["train", "finish", out["run_id"]])
    assert done.exit_code == 0 and json.loads(done.stdout)["status"] == "finished"


def test_no_base_flag_reaches_the_run(base_rows_allowed: None) -> None:
    args = ["train", "run", OPSD, "--data", "v1", "--adapter", "runs/sft-prev", "--dry-run"]
    on = json.loads(runner.invoke(app, args).stdout)
    off = json.loads(runner.invoke(app, [*args, "--no-base"]).stdout)
    assert on["opsd_base"] == "on" and "opsd/base.jsonl" in on["train_files"]
    assert off["opsd_base"] == "off" and off["train_files"] == ["opsd/voice.jsonl"]
    refused = runner.invoke(app, ["train", "run", SFT, "--data", "v1", "--no-base", "--dry-run"])
    assert refused.exit_code == 3


def test_plain_opsd_with_base_is_refused_with_exit_3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(swift_compat, "MIXED_BASE_BROKEN", frozenset({swift_compat.MSWIFT_PIN}))
    args = ["train", "run", OPSD, "--data", "v1", "--adapter", "runs/sft-prev", "--dry-run"]
    result = runner.invoke(app, args)
    assert result.exit_code == 3 and "--no-base" in json.loads(result.stdout)["error"]
    assert runner.invoke(app, [*args, "--no-base"]).exit_code == 0

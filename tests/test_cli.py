"""The CLI exposes exactly the command tree of spec section 1 [R.2]."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from cx_voice import __version__
from cx_voice.cli import app

runner = CliRunner()

SPEC_COMMANDS = [
    ["data", "build", "--config", "x.yaml"],
    ["data", "approve", "v1"],
    ["train", "run", "configs/swift/sft-qwen35-4b.yaml", "--data", "v1"],
    ["eval", "l1", "--candidate", "c"],
    ["eval", "l2", "--candidate", "c", "--baseline", "b"],
    ["eval", "calibrate", "--labels", "l.jsonl"],
    ["gate", "run", "--candidate", "c"],
    ["publish"],
    ["serve", "set-stage", "uat", "v1"],
    ["feedback", "export", "--since", "2026-12-01"],
    ["queue", "submit", "--image", "swift", "--", "swift", "sft", "x.yaml"],
    ["train", "run", "x.yaml", "--data", "v1", "--adapter", "r", "--dry-run"],
    ["queue", "submit", "--", "nvidia-smi"],
    ["queue", "status", "j1"],
    ["queue", "list"],
    ["queue", "cancel", "j1"],
    ["queue", "worker"],
]


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


@pytest.mark.parametrize("argv", SPEC_COMMANDS, ids=lambda a: " ".join(a[:2]))
def test_stub_reports_task_as_json(argv: list[str]) -> None:
    result = runner.invoke(app, argv)
    assert result.exit_code == 1, result.output
    out = json.loads(result.stdout)
    assert out["status"] == "not_implemented"
    assert out["task"]


def test_submit_rejects_unknown_image() -> None:
    assert runner.invoke(app, ["queue", "submit", "--image", "sft", "--", "x"]).exit_code == 2


def test_set_stage_rejects_unknown_stage() -> None:
    assert runner.invoke(app, ["serve", "set-stage", "prod", "v1"]).exit_code == 2

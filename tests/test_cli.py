"""The CLI exposes exactly the command tree of spec section 1 [R.2]."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from cx_voice import __version__
from cx_voice.cli import app

runner = CliRunner()

# Queue commands (tests/ops/test_cli_queue.py) and data build/approve (tests/data/test_publish.py)
# and publish (tests/publish/) are implemented; the rest are stubs.
SPEC_COMMANDS = [
    ["eval", "l1", "--candidate", "c"],
    ["eval", "l2", "--candidate", "c", "--baseline", "b"],
    ["eval", "calibrate", "--labels", "l.jsonl"],
    ["gate", "run", "--candidate", "c"],
    ["serve", "set-stage", "uat", "v1"],
    ["feedback", "export", "--since", "2026-12-01"],
]


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_data_commands_exist() -> None:
    for name in ("build", "approve"):
        assert runner.invoke(app, ["data", name, "--help"]).exit_code == 0


def test_publish_command_exists() -> None:
    result = runner.invoke(app, ["publish", "--help"])
    assert result.exit_code == 0
    assert "--no-wait" in result.stdout and "--session" in result.stdout


def test_train_commands_exist() -> None:
    for name in ("run", "finish"):
        assert runner.invoke(app, ["train", name, "--help"]).exit_code == 0


def test_queue_commands_exist() -> None:
    for name in ("submit", "status", "list", "cancel", "worker"):
        assert runner.invoke(app, ["queue", name, "--help"]).exit_code == 0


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

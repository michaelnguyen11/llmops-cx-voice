"""The CLI exposes exactly the command tree of spec section 1 [R.2]."""

from __future__ import annotations

import json
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from cx_voice import __version__
from cx_voice.cli import app

runner = CliRunner()

# Queue commands (tests/ops/test_cli_queue.py) and data build/approve (tests/data/test_publish.py)
# publish (tests/publish/), serve set-stage (tests/ops/test_serve_stage.py), eval l2
# (tests/train/test_cli_eval_l2.py) and eval calibrate are implemented;
# the rest are stubs.
SPEC_COMMANDS = [
    ["eval", "l1", "--candidate", "c"],
    ["feedback", "export", "--since", "2026-12-01"],
]


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_data_commands_exist() -> None:
    for name in ("build", "approve"):
        assert runner.invoke(app, ["data", name, "--help"]).exit_code == 0


def _option_names(*path: str) -> set[str]:
    """Option flags of a command, read from click (help text is ANSI-styled on CI)."""
    cmd: Any = typer.main.get_command(app)  # typer vendors click: no isinstance on click types
    for name in path:
        cmd = cmd.commands[name]
    return {opt for param in cmd.params for opt in (*param.opts, *param.secondary_opts)}


def test_publish_command_exists() -> None:
    assert runner.invoke(app, ["publish", "--help"]).exit_code == 0
    assert {"--no-wait", "--session"} <= _option_names("publish")


def test_serve_set_stage_command_exists() -> None:
    assert runner.invoke(app, ["serve", "set-stage", "--help"]).exit_code == 0
    assert {"--ready-timeout", "--pr"} <= _option_names("serve", "set-stage")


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


def test_gate_run_options_are_explicit_evidence_pointers() -> None:
    assert runner.invoke(app, ["gate", "run", "--help"]).exit_code == 0
    opts = _option_names("gate", "run")
    assert {
        "--candidate",
        "--champion",
        "--brand-swap-report",
        "--drift-report",
        "--frozen-gen-dir",
        "--champion-frozen-gen-dir",
        "--l2-run",
        "--calibration-run",
    } <= opts
    assert not any("threshold" in o for o in opts)  # thresholds come only from thresholds.yaml
    assert runner.invoke(app, ["gate", "run", "--candidate", "c"]).exit_code == 2  # usage error

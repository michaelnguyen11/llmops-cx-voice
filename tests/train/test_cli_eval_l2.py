"""``cxv eval l2`` wiring (task 4.2): options reach the logic, JSON on stdout, spec exit codes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_eval_gate_l2 import CAND, make_run, voice
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.cli import app
from cx_voice.common.tracking import Tracker
from cx_voice.eval import gate_l2
from cx_voice.train.run import RunDeps

runner = CliRunner()


@pytest.fixture(autouse=True)
def _wire(deps: RunDeps, tracker: Tracker, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_settings", lambda: deps.settings)
    monkeypatch.setattr(cli, "_train_deps", lambda _s: deps)
    monkeypatch.setattr(cli, "_mem_gate", lambda *a, **k: None)

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("the CLI reached the real judge client")

    monkeypatch.setattr(gate_l2, "make_client", boom)
    make_run(deps, tracker, CAND)


@pytest.fixture
def eval_file(tmp_path: Path) -> Path:
    path = tmp_path / "eval-v3.jsonl"
    path.write_text("".join(json.dumps(voice("abcd", i)) + "\n" for i in range(8)))
    return path


def invoke(*args: str) -> tuple[int, dict[str, Any]]:
    res = runner.invoke(app, ["eval", "l2", *args])
    return res.exit_code, json.loads(res.stdout.strip().splitlines()[-1])


def test_judge_without_max_calls_is_refused_with_the_estimate(
    eval_file: Path, deps: RunDeps
) -> None:
    code, out = invoke("--candidate", CAND, "--baseline", "base", "--eval", str(eval_file),
                       "--n", "6")  # fmt: skip
    assert code == 3 and "--max-calls" in out["error"]
    assert out["estimate"]["new_calls"] == 36 and out["sample"]["n_sampled"] == 6
    assert list(deps.queue.list()) == []


def test_dry_run_and_options_reach_the_run(eval_file: Path, deps: RunDeps) -> None:
    code, out = invoke("--candidate", CAND, "--baseline", "base", "--eval", str(eval_file),
                       "--n", "6", "--seed", "7", "--sync", "--dry-run",
                       "--no-stock-superiority", "--no-drop-rule-vs-stock")  # fmt: skip
    assert code == 0 and out["status"] == "dry_run"
    assert out["sample"]["sample_seed"] == 7 and out["estimate"]["batch"] is False
    assert out["rules"]["stock_superiority"] is False
    assert out["rules"]["drop_rule_vs_stock"] is False
    assert out["baseline_kind"] == "stock" and out["baseline"] == "base:Qwen/Qwen3.5-4B@abc"
    assert list(deps.queue.list()) == []


def test_stock_report_dry_run(eval_file: Path) -> None:
    code, out = invoke("--candidate", "base", "--base-of", CAND, "--eval", str(eval_file),
                       "--n", "6", "--dry-run")  # fmt: skip
    assert code == 0 and out["baseline"] is None and out["baseline_kind"] is None
    assert out["estimate"]["new_calls"] == 18


def test_refusals_and_bad_flags(eval_file: Path) -> None:
    code, out = invoke(
        "--candidate", CAND, "--eval", str(eval_file), "--max-calls", "5", "--n", "6"
    )
    assert code == 3 and "--baseline" in out["error"]
    bad = runner.invoke(app, ["eval", "l2", "--candidate", CAND, "--baseline", "base",
                              "--eval", str(eval_file), "--max-calls", "0"])  # fmt: skip
    assert bad.exit_code == 2  # a usage error (typer), never a judge call
    code, out = invoke(
        "--candidate", CAND, "--baseline", "base", "--eval", str(eval_file), "--max-calls", "5",
        "--n", "6", "--extra-calls", "100",
    )  # fmt: skip
    assert code == 3 and "--extra-calls 100" in out["error"]  # above one side ceiling (20)
    neg = runner.invoke(app, ["eval", "l2", "--candidate", CAND, "--baseline", "base",
                              "--eval", str(eval_file), "--extra-calls", "-1"])  # fmt: skip
    assert neg.exit_code == 2
    view = runner.invoke(app, ["eval", "l2", "--candidate", CAND, "--baseline", "base",
                               "--eval", str(eval_file), "--reply-view", "served"])  # fmt: skip
    assert view.exit_code == 2

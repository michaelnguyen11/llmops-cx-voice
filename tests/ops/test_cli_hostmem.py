"""Covered commands refuse under memory pressure and honour --force-mem (R.11)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.common.env import Settings
from cx_voice.eval import drift
from cx_voice.ops import hostmem
from cx_voice.ops.queue import RUNNING, Job

runner = CliRunner()


@pytest.fixture
def pressure(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """A running queue job and 20 GiB available: below the floor for every budget."""
    job = Job(job_id="0007-sft", command=["x"], status=RUNNING)
    monkeypatch.setattr(hostmem, "running_job", lambda root, alive=None: job)
    monkeypatch.setattr(hostmem, "available_gb", lambda: 20.0)
    monkeypatch.setattr(cli, "_settings", lambda: settings)
    monkeypatch.setattr("cx_voice.common.env.load_settings", lambda: settings)


def _stderr_json(text: str) -> dict[str, str]:
    return json.loads(text.strip().splitlines()[-1])  # type: ignore[no-any-return]


@pytest.mark.usefixtures("pressure")
def test_data_build_is_refused_with_the_job_named() -> None:
    res = runner.invoke(cli.app, ["data", "build", "--config", "c.yaml"])
    assert res.exit_code == cli.EXIT_REFUSED
    out = json.loads(res.stdout)
    assert (
        out["status"] == "refused" and "0007-sft" in out["error"] and "--force-mem" in out["error"]
    )


@pytest.mark.usefixtures("pressure")
def test_eval_select_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hostmem, "available_gb", lambda: 19.0)  # 19 - 3 < 18
    args = ["eval", "select", "--candidate", "c", "--reference", "r", "--selection", "s.jsonl"]
    res = runner.invoke(cli.app, args)
    assert res.exit_code == cli.EXIT_REFUSED and "eval select" in res.stdout


@pytest.mark.usefixtures("pressure")
def test_force_mem_passes_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from cx_voice.data import cli_ops

    seen: list[object] = []
    monkeypatch.setattr(cli_ops, "run_build", lambda s, o, e: seen.append(o) or (0, {"ok": 1}))
    res = runner.invoke(cli.app, ["data", "build", "--config", "c.yaml", "--force-mem"])
    assert res.exit_code == 0 and len(seen) == 1
    assert "--force-mem given" in res.stderr


@pytest.mark.usefixtures("pressure")
def test_drift_score_is_refused_and_forced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["score", "--input", str(tmp_path), "--eval", str(tmp_path / "e.jsonl"),
            "--replies", f"sft={tmp_path / 'r.jsonl'}", "--name", "t", "--no-mlflow"]  # fmt: skip
    assert drift.main(argv) == 3
    assert "refused" in capsys.readouterr().err
    # forced: gets past the gate and fails later on the missing input (still exit 3, other reason)
    assert drift.main([*argv, "--force-mem"]) == 3
    assert "--force-mem given" in capsys.readouterr().err

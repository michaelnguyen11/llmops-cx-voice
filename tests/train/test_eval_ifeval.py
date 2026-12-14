"""``cxv eval ifeval``: pinned data, the queued ``swift eval`` argv, report parsing (task 4.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from train_fakes import complete_job

from cx_voice.common.tracking import Tracker
from cx_voice.eval import ifeval
from cx_voice.ops.launcher import check_image_command
from cx_voice.ops.queue import FAILED
from cx_voice.train.run import RunDeps

RUN = "sft-20261214T000000Z-aaaaaa"
ROWS = [
    {"key": i, "prompt": f"p{i}", "instruction_id_list": ["x"], "kwargs": [{}]} for i in range(3)
]
N_FAKE = len(ROWS)


class Download:
    def __init__(self, tmp: Path, rows: list[dict[str, Any]] = ROWS) -> None:
        self.calls: list[tuple[str, str, str, str]] = []
        self.src = tmp / "src" / ifeval.FILENAME
        self.src.parent.mkdir(parents=True, exist_ok=True)
        self.src.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def __call__(self, repo_id: str, filename: str, *, repo_type: str, revision: str) -> str:
        self.calls.append((repo_id, filename, repo_type, revision))
        return str(self.src)


def test_fetch_pins_the_revision_and_downloads_once(tmp_path: Path) -> None:
    dl = Download(tmp_path)
    m = ifeval.fetch(tmp_path / "runs", dl)
    assert dl.calls == [(ifeval.REPO_ID, ifeval.FILENAME, "dataset", ifeval.REVISION)]
    assert m["n"] == 3 and m["revision"] == ifeval.REVISION
    data = ifeval.data_dir(tmp_path / "runs") / "default_train.jsonl"
    assert data.is_file()
    assert ifeval.fetch(tmp_path / "runs", dl) == m and len(dl.calls) == 1
    data.write_text("tampered\n")
    with pytest.raises(ifeval.IfevalError, match="does not match"):
        ifeval.fetch(tmp_path / "runs", dl)


def test_fetch_refuses_another_format(tmp_path: Path) -> None:
    with pytest.raises(ifeval.IfevalError, match="input format"):
        ifeval.fetch(tmp_path / "runs", Download(tmp_path, [{"prompt": "x"}]))


def test_eval_argv_is_local_data_thinking_off_and_eval_image_only(tmp_path: Path) -> None:
    data, out = tmp_path / "d", tmp_path / "o"
    base = ifeval.eval_argv("Qwen/Qwen3.5-4B", "rev", None, data, out)
    lora = ifeval.eval_argv("Qwen/Qwen3.5-4B", "rev", tmp_path / "ckpt", data, out, 8)
    assert "--adapters" not in base and lora[lora.index("--adapters") + 1] == str(tmp_path / "ckpt")
    assert lora[lora.index("--vllm_max_lora_rank") + 1] == "16"
    for argv in (base, lora):
        assert argv[:2] == ["swift", "eval"]
        assert argv[argv.index("--enable_thinking") + 1] == "false"
        assert argv[argv.index("--use_hf") + 1] == "true"
        args = json.loads(argv[argv.index("--eval_dataset_args") + 1])
        assert args == {"ifeval": {"local_path": str(data)}}
        assert argv[argv.index("--eval_output_dir") + 1].startswith(str(out))
        check_image_command("eval", argv)  # accepted by the eval image


def write_report(out: Path, prompt_strict: float, n: int = 541) -> None:
    rep = out / "evalscope" / "20261214_000000" / "reports" / "model" / "ifeval.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    metrics = [
        {
            "identity": {"name": m, "aggregation": "weighted_mean", "dimensions": {}},
            "legacy_name": m,
            "score": prompt_strict,
        }
        for m in ifeval.METRICS
    ]
    per_subset = {
        "identity": {
            "name": "prompt_level_strict",
            "aggregation": "weighted_mean",
            "dimensions": {"subset": "default"},
        },
        "score": 0.0,
    }
    rep.write_text(json.dumps({"name": "ifeval", "num": n, "metrics": [*metrics, per_subset]}))


def test_read_report_and_compare(tmp_path: Path) -> None:
    with pytest.raises(ifeval.IfevalError, match="no evalscope"):
        ifeval.read_report(tmp_path)
    write_report(tmp_path, 0.80)
    r = ifeval.read_report(tmp_path)
    assert r["scores"]["prompt_level_strict"] == 0.80 and r["n"] == 541
    base = {"scores": {"prompt_level_strict": 0.81}}
    assert ifeval.compare(r, base, 0.02)["pass"]
    c = ifeval.compare(r, {"scores": {"prompt_level_strict": 0.83}}, 0.02)
    assert not c["pass"] and c["drop"] == pytest.approx(0.03)


def test_drop_max_reads_the_gate_thresholds() -> None:
    assert ifeval.drop_max(Path(__file__).resolve().parents[2]) == 0.02


def out_of(deps: RunDeps, name: str) -> Path:
    base = ifeval.ifeval_dir(deps.settings.cxv_runs_dir, name)
    return base / f"{ifeval.REVISION[:12]}-t{ifeval.MAX_TOKENS}"


@pytest.fixture
def run_dir(deps: RunDeps, tracker: Tracker) -> Path:
    d = deps.settings.cxv_runs_dir / RUN
    (d / "output" / "checkpoint-20").mkdir(parents=True)
    (d / "resolved.yaml").write_text(
        yaml.safe_dump({"model": "Qwen/Qwen3.5-4B", "model_revision": "abcdef12", "lora_rank": 64})
    )
    parent = tracker.create_child_run(f"train-{RUN}", tags={"cxv.kind": "train"})
    (d / "train_run.json").write_text(
        json.dumps({"run_id": RUN, "parent_run_id": parent, "job_id": "t", "finished": True})
    )
    return d


@pytest.fixture
def fake_hf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Download:
    dl = Download(tmp_path)
    monkeypatch.setattr(ifeval, "_hf_download", lambda _deps: dl)
    return dl


def test_run_submits_then_reads_the_report(
    deps: RunDeps, run_dir: Path, tracker: Tracker, fake_hf: Download
) -> None:
    o = ifeval.IfevalOptions(RUN, wait=False)
    code, res = ifeval.run_ifeval(deps, o, lambda _m: None)
    assert code == 0 and res["status"] == "submitted"
    (job,) = deps.queue.list()
    assert job.image == "eval" and job.command[:2] == ["swift", "eval"]
    assert job.command[job.command.index("--adapters") + 1].endswith("checkpoint-20")
    code, res = ifeval.run_ifeval(deps, o, lambda _m: None)  # still queued: no second job
    assert res["status"] == "submitted" and len(deps.queue.list()) == 1
    complete_job(deps, run_dir, job.job_id, write_output=False)
    write_report(out_of(deps, RUN), 0.7, n=N_FAKE)
    code, res = ifeval.run_ifeval(deps, o, lambda _m: None)
    assert code == 0 and res["status"] == "finished" and res["scores"]["prompt_level_strict"] == 0.7
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.info.status == "FINISHED" and r.data.metrics["ifeval.prompt_level_strict"] == 0.7
    assert r.data.tags["cxv.kind"] == "eval" and r.data.params["ifeval_revision"] == ifeval.REVISION
    code, again = ifeval.run_ifeval(deps, o, lambda _m: None)
    assert again["already_finished"] and len(fake_hf.calls) == 1


def test_base_has_no_adapter_and_failed_jobs_are_resubmitted(
    deps: RunDeps, run_dir: Path, fake_hf: Download, tracker: Tracker
) -> None:
    o = ifeval.IfevalOptions(RUN, base=True, wait=False)
    code, res = ifeval.run_ifeval(deps, o, lambda _m: None)
    assert res["name"] == "base-qwen3.5-4b-abcdef12"
    (job,) = deps.queue.list()
    assert "--adapters" not in job.command
    first = json.loads((out_of(deps, res["name"]) / "state.json").read_text())["mlflow_run_id"]
    complete_job(deps, run_dir, job.job_id, FAILED, write_output=False)
    code, res = ifeval.run_ifeval(deps, o, lambda _m: None)
    assert res["status"] == "submitted" and len(deps.queue.list()) == 2
    # the failed job's run is closed before the new run starts, never left RUNNING
    assert tracker.client.get_run(first).info.status == "FAILED"
    # a job cancelled while nobody waited: its run is KILLED before the resubmit
    from cx_voice.ops.queue import CANCELLED

    second = json.loads((out_of(deps, res["name"]) / "state.json").read_text())["mlflow_run_id"]
    job2 = [j for j in deps.queue.list() if j.job_id != job.job_id][0]
    complete_job(deps, run_dir, job2.job_id, CANCELLED, write_output=False)
    ifeval.run_ifeval(deps, o, lambda _m: None)
    assert len(deps.queue.list()) == 3
    assert tracker.client.get_run(second).info.status == "KILLED"


def test_cli_help_lists_ifeval() -> None:
    from typer.testing import CliRunner

    from cx_voice.cli import app

    # independent of the terminal: CI runners force colour and wrap narrow
    env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200", "FORCE_COLOR": None}
    res = CliRunner().invoke(app, ["eval", "ifeval", "--help"], env=env)
    out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", res.output)
    assert res.exit_code == 0 and "--base" in out and "--no-wait" in out, out


def test_v1_report_shape_is_read() -> None:
    raw = {"metrics": [{"name": "prompt_level_strict", "score": 0.5}, {"name": "x", "score": 1}]}
    assert ifeval._metric_scores(raw) == {"prompt_level_strict": 0.5}


def test_failed_while_waiting_then_resubmitted_gets_a_new_run(
    deps: RunDeps, run_dir: Path, tracker: Tracker, fake_hf: Download
) -> None:
    import dataclasses

    o = ifeval.IfevalOptions(RUN, wait=False)
    ifeval.run_ifeval(deps, o, lambda _m: None)
    (job,) = deps.queue.list()
    first = json.loads((out_of(deps, RUN) / "state.json").read_text())["mlflow_run_id"]

    def fail(_s: float) -> None:
        complete_job(deps, run_dir, job.job_id, FAILED, write_output=False)

    code, res = ifeval.run_ifeval(
        dataclasses.replace(deps, sleep=fail), ifeval.IfevalOptions(RUN), lambda _m: None
    )
    assert code == 1 and res["status"] == FAILED
    assert tracker.client.get_run(first).info.status == "FAILED"
    ifeval.run_ifeval(deps, o, lambda _m: None)
    job2 = [j for j in deps.queue.list() if j.job_id != job.job_id][0]
    complete_job(deps, run_dir, job2.job_id, write_output=False)
    write_report(out_of(deps, RUN), 0.6, n=N_FAKE)
    code, res = ifeval.run_ifeval(deps, o, lambda _m: None)
    assert code == 0 and res["mlflow_run_id"] != first
    assert res["attempts"] == [{"mlflow_run_id": first, "job_id": job.job_id}]
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.info.status == "FINISHED" and r.data.tags["cxv.ifeval.previous_run"] == first
    assert r.data.metrics["ifeval.n"] == N_FAKE


def test_wrong_report_count_fails_the_run(
    deps: RunDeps, run_dir: Path, tracker: Tracker, fake_hf: Download
) -> None:
    o = ifeval.IfevalOptions(RUN, wait=False)
    ifeval.run_ifeval(deps, o, lambda _m: None)
    (job,) = deps.queue.list()
    complete_job(deps, run_dir, job.job_id, write_output=False)
    write_report(out_of(deps, RUN), 0.7, n=N_FAKE + 1)
    code, res = ifeval.run_ifeval(deps, o, lambda _m: None)  # wrong count
    assert code == 1 and "the data has" in res["error"]
    run_id = json.loads((out_of(deps, RUN) / "state.json").read_text())["mlflow_run_id"]
    assert tracker.client.get_run(run_id).info.status == "FAILED"


def test_cancelled_job_kills_the_run(
    deps: RunDeps, run_dir: Path, tracker: Tracker, fake_hf: Download
) -> None:
    import dataclasses

    from cx_voice.ops.queue import CANCELLED

    o = ifeval.IfevalOptions(RUN, wait=False)
    ifeval.run_ifeval(deps, o, lambda _m: None)
    (job,) = deps.queue.list()
    run_id = json.loads((out_of(deps, RUN) / "state.json").read_text())["mlflow_run_id"]

    def cancel(_s: float) -> None:  # cancelled while waiting (an earlier cancel is resubmitted)
        complete_job(deps, run_dir, job.job_id, CANCELLED, write_output=False)

    code, _ = ifeval.run_ifeval(
        dataclasses.replace(deps, sleep=cancel), ifeval.IfevalOptions(RUN), lambda _m: None
    )
    assert code == 1 and tracker.client.get_run(run_id).info.status == "KILLED"
    assert len(deps.queue.list()) == 1  # not resubmitted

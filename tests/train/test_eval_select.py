"""``cxv eval select`` (4.1/4.2): replies jobs, L1, drift ingest, L2, MLflow, summary.

Lives next to the train tests to reuse their fakes (queue on disk, sqlite MLflow, settings).
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from train_fakes import SECRET, complete_job

from cx_voice.common.judge import JudgeItem, Verdict
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import Tracker
from cx_voice.eval import select, select_set
from cx_voice.ops.queue import FAILED
from cx_voice.train.run import RunDeps

CAND = "sft-20261214T084545Z-00000b"
REF = "sft-20261211T104452Z-00000a"


def conv(i: int) -> dict[str, Any]:
    return {
        "id": f"abcd:{i}#2",
        "source": "abcd" if i % 3 else "twitter",
        "license": "x",
        "score": 1.0,
        "messages": [
            {"role": "system", "content": "You are Ozzy."},
            {"role": "user", "content": f"where is order {i}"},
            {"role": "assistant", "content": f"Let me check order {i} for you."},
        ],
    }


@pytest.fixture
def selection(tmp_path: Path) -> Path:
    test = tmp_path / "data" / "sft" / "test.jsonl"
    test.parent.mkdir(parents=True)
    test.write_text("".join(json.dumps(conv(i)) + "\n" for i in range(12)))
    manifest = select_set.build(test, tmp_path / "sel", "acme/data@v3", n=6, seed=1)
    return tmp_path / "sel" / str(manifest["file"])


def make_run(deps: RunDeps, tracker: Tracker, run_id: str) -> Path:
    run_dir = deps.settings.cxv_runs_dir / run_id
    (run_dir / "output" / "checkpoint-20").mkdir(parents=True)
    (run_dir / "resolved.yaml").write_text(
        yaml.safe_dump({"model": "Qwen/Qwen3.5-4B", "model_revision": "abc", "lora_rank": 64})
    )
    parent = tracker.create_child_run(f"train-{run_id}", tags={"cxv.kind": "train"})
    state = {
        "run_id": run_id,
        "parent_run_id": parent,
        "job_id": "train-job",
        "finished": True,
        "model_repo": "acme/cx-voice-qwen35-4b",
        "adapter_ref": f"runs/{run_id}@{'f' * 40}",
    }
    (run_dir / "train_run.json").write_text(json.dumps(state))
    return run_dir


@pytest.fixture
def runs(deps: RunDeps, tracker: Tracker) -> tuple[Path, Path]:
    return make_run(deps, tracker, CAND), make_run(deps, tracker, REF)


class Judge:
    """API-like fake: prefers the candidate's replies (they contain 'CAND')."""

    def __init__(self) -> None:
        self.calls = 0
        self.store = None
        self.observer: JudgeObserver | None = None

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        out = {}
        for it in items:
            self.calls += 1
            a = re.search(r"<a>\n(.*)\n</a>", it.user_text, re.S)
            assert a
            v = Verdict(
                it.custom_id, {"winner": "A" if "CAND" in a.group(1) else "B", "reason": "r"}, None
            )
            if self.observer is not None:
                self.observer.record(it, v, start_ns=0)
            out[it.custom_id] = v
        return out


class Sink:
    def __init__(self) -> None:
        self.n = 0

    def emit(self, name: str, **kw: object) -> None:
        self.n += 1


def jobs(deps: RunDeps) -> list[Any]:
    return sorted(deps.queue.list(), key=lambda j: j.submitted_at or 0)


def finish(deps: RunDeps, tag: str, status: str = "done") -> None:
    """Complete every queued job and write replies (``tag`` + reply index) for done ones."""
    for job in deps.queue.list():
        if job.status != "queued":
            continue
        complete_job(deps, Path("/nonexistent"), job.job_id, status, write_output=False)
        if status != "done":
            continue
        result = Path(job.command[job.command.index("--result_path") + 1])
        items = json.loads((result.parent / "items.json").read_text())["items"]
        who = "CAND" if CAND in str(result) else "ref"
        rows = []
        for i, it in enumerate(items):
            reply = f"{who} {tag} reply {i}."
            rows.append(
                {
                    "response": f"<think>\n\n</think>\n\n{reply}",
                    "messages": [*it["context"], {"role": "assistant", "content": reply}],
                }
            )
        result.write_text("".join(json.dumps(r) + "\n" for r in rows))


def opts(selection: Path, **kw: Any) -> select.SelectOptions:
    kw.setdefault("judge_backend", "anthropic")
    return select.SelectOptions(CAND, REF, selection, **kw)


def run(
    deps: RunDeps, o: select.SelectOptions, judge: Judge | None = None, sink: Sink | None = None
):  # type: ignore[no-untyped-def]
    return select.run_select(deps, o, lambda _m: None, scorer=judge or Judge(), sink=sink or Sink())


def test_no_wait_submits_two_infer_jobs_then_resumes(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    code, out = run(deps, opts(selection, wait=False))
    assert code == 0 and out["status"] == "submitted", out
    queued = jobs(deps)
    assert len(queued) == 2 and all(j.command[:2] == ["swift", "infer"] for j in queued)
    assert all(j.env["CXV_PARENT_RUN_ID"] == out["mlflow_run_id"] for j in queued)
    # re-running reuses the queued jobs, never duplicates them
    code, out2 = run(deps, opts(selection, wait=False))
    assert out2["status"] == "submitted" and len(jobs(deps)) == 2
    assert out2["mlflow_run_id"] == out["mlflow_run_id"]
    finish(deps, "x")
    judge, sink = Judge(), Sink()
    code, res = run(deps, opts(selection), judge, sink)
    assert code == 0 and res["status"] == "finished", res
    assert judge.calls == 12 and sink.n == 12  # 6 prompts x 2 orders, every call traced
    summary = Path(res["summary"]).read_text()
    assert "Win rate **100.0%**" in summary and "Not provided" in summary
    assert SECRET not in summary
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.kind"] == "eval" and r.data.tags["cxv.eval"] == "select"
    assert r.data.metrics["l2.win_rate"] == 1.0 and r.data.metrics["l1.cand.hard_pass"] == 1.0
    assert r.data.params["selection_n"] == "6"
    assert r.info.status == "FINISHED"
    # finished: a re-run is a no-op
    code, again = run(deps, opts(selection))
    assert again["already_finished"]


def test_reference_replies_are_reused_by_a_second_candidate(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    other = "sft-20261214T090000Z-00000c"
    make_run(deps, tracker, other)
    o = select.SelectOptions(other, REF, selection, "anthropic", wait=False)
    code, out = select.run_select(deps, o, lambda _m: None, scorer=Judge(), sink=Sink())
    assert out["status"] == "submitted"
    assert len(jobs(deps)) == 3  # only the new candidate's job


def test_failed_job_is_reported_and_resubmitted(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    run(deps, opts(selection, wait=False))
    finish(deps, "x", status=FAILED)
    code, out = run(deps, opts(selection, wait=False))
    assert out["status"] == "submitted" and len(jobs(deps)) == 4


def test_jobs_failed_while_waiting(deps: RunDeps, runs: tuple[Path, Path], selection: Path) -> None:
    run(deps, opts(selection, wait=False))

    def fail_all(_s: float) -> None:
        for j in deps.queue.list():
            if j.status == "queued":
                complete_job(deps, Path("/x"), j.job_id, FAILED, write_output=False)

    judge = Judge()
    code, out = run(dataclasses.replace(deps, sleep=fail_all), opts(selection), judge)
    assert code == 1 and out["status"] == "jobs_failed" and judge.calls == 0
    assert out["jobs"] == {"candidate": FAILED, "reference": FAILED}


def test_refusals(deps: RunDeps, runs: tuple[Path, Path], selection: Path) -> None:
    code, out = run(deps, select.SelectOptions(CAND, CAND, selection, "anthropic"))
    assert code == 3 and "same run" in out["error"]
    code, out = run(deps, select.SelectOptions(CAND, REF, selection, None))
    assert code == 3 and "--judge-backend" in out["error"]
    selection.write_text(selection.read_text() + "\n")
    code, out = run(deps, opts(selection))
    assert code == 3 and "sha256" in out["error"]


def test_no_judge_and_drift_ingest(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tmp_path: Path, tracker: Tracker
) -> None:
    cand_dir, _ = runs
    delta = {
        m: {"n": 10, "a": 0.9, "b": 0.5, "delta": -0.4, "lo": -0.5, "hi": -0.3}
        for m in select.DRIFT_METRICS
    }
    report = {
        "baseline": "base",
        "eval_sha256": "e",
        "counts": {"tool": 10},
        "models": {
            "base": {"adapter": None},
            "sft": {"adapter": str(cand_dir / "output" / "checkpoint-20"), "delta": delta},
        },
    }
    path = tmp_path / "drift.json"
    path.write_text(json.dumps(report))
    run(deps, opts(selection, wait=False, judge=False, drift_report=path))
    finish(deps, "x")
    judge = Judge()
    code, res = run(deps, opts(selection, judge=False, drift_report=path), judge)
    assert code == 0 and judge.calls == 0
    text = Path(res["summary"]).read_text()
    assert "Not run (`--no-judge`)" in text and "-40.0 pp [-50.0, -30.0]" in text
    m = tracker.client.get_run(res["mlflow_run_id"]).data.metrics
    assert m["drift.parsed.delta"] == pytest.approx(-0.4)
    bad = {**report, "baseline": "sft"}
    path.write_text(json.dumps(bad))
    with pytest.raises(select.Refused, match="not 'base'"):
        select.drift_summary(path, cand_dir)


def test_incomplete_l2_stays_open_and_resumes(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    ledger = deps.settings.cxv_runs_dir / "eval-select"
    ledger.mkdir(parents=True, exist_ok=True)
    ident = f"acme/cx-voice-qwen35-4b/runs/{CAND}@{'f' * 40}"
    (ledger / "calls.json").write_text(json.dumps({ident: {"calls": 654, "judges": []}}))
    judge = Judge()
    code, res = run(deps, opts(selection), judge)
    assert code == 1 and res["status"] == "incomplete" and judge.calls == 6
    assert tracker.client.get_run(res["mlflow_run_id"]).info.status == "RUNNING"
    assert "ceiling" in Path(res["summary"]).read_text()

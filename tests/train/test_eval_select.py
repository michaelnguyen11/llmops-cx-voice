"""``cxv eval select`` (4.1/4.2): replies jobs, L1, drift ingest, L2, MLflow, summary.

Lives next to the train tests to reuse their fakes (queue on disk, sqlite MLflow, settings).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml
from train_fakes import SECRET, complete_job

from cx_voice.common.judge import JudgeError, JudgeItem, Verdict
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import Tracker
from cx_voice.eval import select, select_set
from cx_voice.ops.queue import FAILED
from cx_voice.train.run import RunDeps

CAND = "sft-20261214T084545Z-00000b"
DATA_SHA = "d" * 40
DATASET = f"acme/data@{DATA_SHA} (v3)"
"""The selection set's dataset label; every fake train run records this dataset."""
REF = "sft-20261211T104452Z-00000a"


def conv(i: int) -> dict[str, Any]:
    return {
        "id": f"jira:{i}#2",
        "source": "jira" if i % 3 else "written",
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
    manifest = select_set.build(test, tmp_path / "sel", DATASET, n=6, seed=1)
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
        "dataset_repo": "acme/data",
        "data_sha": DATA_SHA,
        "data_tag": "v3",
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
    def __init__(self, fail: bool = False) -> None:
        self.n, self.fail, self.runs = 0, fail, []  # type: ignore[var-annotated]

    def emit(self, name: str, **kw: object) -> None:
        if self.fail:
            raise RuntimeError("trace export failed")
        self.n += 1


def backend_of(sink: Sink) -> Any:
    @contextmanager
    def backend(run_id: str) -> Iterator[Sink]:
        sink.runs.append(run_id)
        yield sink

    return backend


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
    kw.setdefault("judge_backend", "claude_cli")
    return select.SelectOptions(CAND, REF, selection, **kw)


def run(deps: RunDeps, o: select.SelectOptions, judge: Any = None, sink: Sink | None = None):  # type: ignore[no-untyped-def]
    return select.run_select(
        deps, o, lambda _m: None, scorer=judge or Judge(), backend=backend_of(sink or Sink())
    )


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
    o = select.SelectOptions(other, REF, selection, "claude_cli", wait=False)
    code, out = run(deps, o)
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
    code, out = run(deps, select.SelectOptions(CAND, CAND, selection, "claude_cli"))
    assert code == 3 and "same run" in out["error"]
    for backend in (None, "anthropic"):
        code, out = run(deps, select.SelectOptions(CAND, REF, selection, backend))
        assert code == 3 and "claude_cli is required" in out["error"]
    selection.write_text(selection.read_text() + "\n")
    code, out = run(deps, opts(selection))
    assert code == 3 and "sha256" in out["error"]


def drift_report(cand_dir: Path, path: Path) -> Path:
    def delta(b: float) -> dict[str, Any]:
        return {
            m: {"n": 10, "a": 0.9, "b": b, "delta": b - 0.9, "lo": b - 1.0, "hi": b - 0.8}
            for m in select.DRIFT_METRICS
        }

    report = {
        "baseline": "base",
        "eval_sha256": "e",
        "counts": {"tool": 10},
        "plan": {"adapters": {"base": None}},
        "models": {
            "base": {"adapter": None},
            "opsd-10": {"adapter": str(cand_dir / "output" / "checkpoint-10"), "delta": delta(0.1)},
            "opsd-20": {"adapter": str(cand_dir / "output" / "checkpoint-20"), "delta": delta(0.5)},
        },
    }
    path.write_text(json.dumps(report))
    return path


def test_no_judge_then_judge_and_drift_ingest(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tmp_path: Path, tracker: Tracker
) -> None:
    cand_dir, _ = runs
    (cand_dir / "output" / "checkpoint-10").mkdir()
    path = drift_report(cand_dir, tmp_path / "drift.json")
    run(deps, opts(selection, wait=False, judge=False, drift_report=path))
    finish(deps, "x")
    judge = Judge()
    code, res = run(deps, opts(selection, judge=False, drift_report=path), judge)
    assert code == 0 and judge.calls == 0
    text = Path(res["summary"]).read_text()
    # the replies' adapter is checkpoint-20, never the earlier opsd-10
    assert "Not run (`--no-judge`)" in text and "-40.0 pp [-50.0, -30.0]" in text
    m = tracker.client.get_run(res["mlflow_run_id"]).data.metrics
    assert m["drift.parsed.delta"] == pytest.approx(-0.4)
    # the same command with the judge is not "already finished": a new eval run judges
    code, res2 = run(deps, opts(selection, drift_report=path), judge)
    assert code == 0 and judge.calls == 12 and res2["mlflow_run_id"] != res["mlflow_run_id"]
    code, again = run(deps, opts(selection, drift_report=path), judge)
    assert again["already_finished"] and judge.calls == 12


def test_drift_report_must_have_a_planned_base_and_the_exact_adapter(
    runs: tuple[Path, Path], tmp_path: Path
) -> None:
    cand_dir, _ = runs
    path = drift_report(cand_dir, tmp_path / "drift.json")
    adapter = cand_dir / "output" / "checkpoint-20"
    assert select.drift_summary(path, adapter)["model"] == "opsd-20"
    with pytest.raises(select.Refused, match="no model with adapter"):
        select.drift_summary(path, cand_dir / "output" / "checkpoint-30")
    report = json.loads(path.read_text())
    for bad in ({**report, "baseline": "sft"}, {**report, "plan": {"adapters": {"base": "x"}}}):
        path.write_text(json.dumps(bad))
        with pytest.raises(select.Refused, match="planned base"):
            select.drift_summary(path, adapter)


def _ledger(deps: RunDeps, calls: int) -> None:
    root = deps.settings.cxv_runs_dir / "eval-select"
    root.mkdir(parents=True, exist_ok=True)
    ident = f"acme/cx-voice-qwen35-4b/runs/{CAND}@{'f' * 40} vs "
    ident += f"acme/cx-voice-qwen35-4b/runs/{REF}@{'f' * 40}"
    (root / "calls.json").write_text(json.dumps({ident: {"calls": calls, "judges": []}}))


def test_incomplete_l2_stays_open_then_finishes_with_tags_reset(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    run(deps, opts(selection, wait=False))
    for j in deps.queue.list():  # a failed first attempt leaves cxv.failure behind
        complete_job(deps, Path("/x"), j.job_id, FAILED, write_output=False)
    code, out = run(dataclasses.replace(deps, sleep=lambda _s: None), opts(selection, wait=False))
    finish(deps, "x")
    _ledger(deps, 654)
    judge = Judge()
    code, res = run(deps, opts(selection), judge)
    assert code == 1 and res["status"] == "incomplete" and judge.calls == 6
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.info.status == "RUNNING" and r.data.tags["cxv.select.complete"] == "false"
    assert "ceiling" in Path(res["summary"]).read_text()
    _ledger(deps, 0)  # e.g. a higher ceiling agreed later (this fake has no store: 12 again)
    code, res = run(deps, opts(selection), judge)
    assert code == 0 and res["status"] == "finished" and judge.calls == 18
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.info.status == "FINISHED" and r.data.tags["cxv.select.complete"] == "true"
    assert r.data.tags["cxv.failure"] == "none"
    assert r.data.tags["cxv.candidate.infer_job"] and r.data.tags["cxv.judge.model"]


def test_untraced_calls_keep_the_comparison_unusable(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    code, res = run(deps, opts(selection), Judge(), Sink(fail=True))
    assert code == 1 and "not traced" in res["error"]
    code, res = run(deps, opts(selection), Judge(), Sink())  # verdicts stored: no new calls
    assert code == 1 and res["status"] == "incomplete" and "not traced" in res["error"]


def test_judge_settings_change_is_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    _ledger(deps, 654)
    run(deps, opts(selection), Judge())
    other = dataclasses.replace(
        deps, settings=deps.settings.model_copy(update={"cxv_judge_model": "claude-other"})
    )
    code, out = run(other, opts(selection), Judge())
    assert code == 3 and "judge settings changed" in out["error"]


def test_unknown_or_short_jobs_are_resubmitted(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    gen = next((deps.settings.cxv_runs_dir / "eval-select").glob(f"sel-*/{CAND}"))
    (gen / "replies.jsonl").write_text("")  # done but short
    state = json.loads((gen.parent / REF / "select-gen.json").read_text())
    state["job_id"] = "gone"
    (gen.parent / REF / "select-gen.json").write_text(json.dumps(state))
    code, out = run(deps, opts(selection, wait=False))
    assert out["status"] == "submitted" and len(jobs(deps)) == 4


def test_claude_cli_worst_case_reserves_two_and_counts_real(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.eval import select_l2

    monkeypatch.setattr(select_l2, "ClaudeCliJudge", Judge)
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    _ledger(deps, 640)  # 20 left: worst case 2 per item -> 10 items, then 2 left -> 1 more...
    judge = Judge()
    code, res = run(deps, opts(selection), judge)
    calls = json.loads((deps.settings.cxv_runs_dir / "eval-select" / "calls.json").read_text())
    used = next(iter(calls.values()))["calls"]
    assert used <= 660 and judge.calls == 12 and used == 652


def test_incomplete_then_no_judge_starts_a_new_run_and_kills_the_old(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    code, res = run(deps, opts(selection), Judge(), Sink(fail=True))
    assert code == 1
    old = res["mlflow_run_id"]
    code, res = run(deps, opts(selection, judge=False), Judge())
    assert code == 0 and res["mlflow_run_id"] != old and old in res["previous_eval_runs"]
    r_old = tracker.client.get_run(old)
    assert r_old.info.status == "KILLED" and r_old.data.tags["cxv.select.complete"] == "false"
    r_new = tracker.client.get_run(res["mlflow_run_id"])
    assert not any(k.startswith("l2.") for k in r_new.data.metrics)
    assert "cxv.judge.model" not in r_new.data.tags
    # the untraced count belongs to the pair: a later judged run is still unusable
    code, res = run(deps, opts(selection), Judge(), Sink())
    assert code == 1 and "not traced" in res["error"]


def test_untraced_calls_are_saved_when_the_judge_raises(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    class Boom(Judge):
        def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            out = super().run(items[:3], mode=mode)
            if len(items) > 3 or self.calls > 3:
                raise JudgeError("boom")
            return out

    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    code, _ = run(deps, opts(selection), Boom(), Sink(fail=True))
    assert code == 1
    state = next((deps.settings.cxv_runs_dir / "eval-select").glob("sel-*/select-*.json"))
    assert json.loads(state.read_text())["untraced_calls"] >= 1


def test_real_backend_traces_land_in_the_tracking_store(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    import mlflow

    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    code, res = select.run_select(deps, opts(selection), lambda _m: None, scorer=Judge())
    assert code == 0, res
    mlflow.set_tracking_uri(deps.settings.mlflow_tracking_uri)
    traces = mlflow.search_traces(
        locations=[tracker.experiment_id()],
        filter_string=f"metadata.mlflow.sourceRun = '{res['mlflow_run_id']}'",
        return_type="list",
    )
    assert len(traces) == 12


def _trace_backend_probe(
    deps: RunDeps, monkeypatch: pytest.MonkeyPatch, flush: Callable[[], None]
) -> list[str]:
    """Record set_tracking_uri / flush order, and whether the login is in the env at flush."""
    import contextlib

    import mlflow

    order: list[str] = []
    real_set = mlflow.set_tracking_uri

    @contextlib.contextmanager
    def creds() -> Iterator[None]:
        with monkeypatch.context() as m:
            m.setenv("CXV_TEST_LOGIN", "1")
            yield

    def flush_probe(*_a: object, **_k: object) -> None:
        order.append("flush+login" if os.environ.get("CXV_TEST_LOGIN") else "flush-no-login")
        flush()

    def set_uri(uri: str) -> None:
        order.append("set")
        real_set(uri)

    monkeypatch.setattr(deps.tracker, "credentials_in_env", creds)
    monkeypatch.setattr("mlflow.flush_trace_async_logging", flush_probe)
    monkeypatch.setattr("mlflow.set_tracking_uri", set_uri)
    return order


def test_real_backend_flushes_traces_when_the_judge_stops_mid_run(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A judge that raises (usage limit) still flushes, with the login still in the env, before
    the tracking URI is restored."""
    order = _trace_backend_probe(deps, monkeypatch, lambda: None)
    with pytest.raises(RuntimeError, match="usage limit"), select.real_backend(deps)("run-x"):
        raise RuntimeError("usage limit")
    assert order == ["set", "flush+login", "set"]
    assert "CXV_TEST_LOGIN" not in os.environ


def test_real_backend_flush_error_keeps_the_judge_error_and_restores_the_uri(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlflow

    def boom() -> None:
        raise OSError("exporter down")

    previous = mlflow.get_tracking_uri()
    order = _trace_backend_probe(deps, monkeypatch, boom)
    with pytest.raises(RuntimeError, match="usage limit"), select.real_backend(deps)("run-x"):
        raise RuntimeError("usage limit")
    assert order == ["set", "flush+login", "set"]
    assert mlflow.get_tracking_uri() == previous
    with select.real_backend(deps)("run-y"):  # a normal exit with a failing flush does not raise
        pass


def test_base_reference_runs_the_base_model_with_no_adapter(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    _ledger(deps, 650)  # the candidate's ceiling against pilot A does not limit this comparison
    o = dataclasses.replace(opts(selection), reference=select.BASE_REFERENCE, wait=False)
    code, out = run(deps, o)
    assert code == 0 and out["status"] == "submitted", out
    base_job = next(j for j in jobs(deps) if "/base-Qwen3.5-4B-abc/" in " ".join(j.command))
    assert "--adapters" not in base_job.command and "--vllm_max_lora_rank" not in base_job.command
    i = base_job.command.index
    assert base_job.command[i("--model") + 1] == "Qwen/Qwen3.5-4B"
    assert base_job.command[i("--model_revision") + 1] == "abc"
    assert base_job.command[i("--enable_thinking") + 1] == "false"
    # the base replies are shared: a second candidate against base queues only its own job
    other = "sft-20261214T090000Z-00000c"
    make_run(deps, tracker, other)
    o2 = select.SelectOptions(other, "base", selection, "claude_cli", wait=False)
    run(deps, o2)
    assert len(jobs(deps)) == 3
    finish(deps, "x")
    judge = Judge()
    code, res = run(deps, dataclasses.replace(o, wait=True), judge)
    assert code == 0 and res["status"] == "finished", res
    assert judge.calls == 12
    summary = Path(res["summary"]).read_text()
    assert "reference: the base model `Qwen/Qwen3.5-4B@abc`, no adapter." in summary
    assert "| reply_chars_median |" in summary and "identical replies 0 of 6" in summary
    calls = json.loads((deps.settings.cxv_runs_dir / "eval-select" / "calls.json").read_text())
    key = select.ledger_key(
        select.Side("c", CAND, {"model_repo": "acme/cx-voice-qwen35-4b",
                                "adapter_ref": f"runs/{CAND}@{'f' * 40}"}, Path()),
        select.Side("r", "b", {}, Path(), resolved={"model": "Qwen/Qwen3.5-4B",
                                                     "model_revision": "abc"}),
    )  # fmt: skip
    assert calls[key]["calls"] == 12
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.params["reference_adapter"] == "base:Qwen/Qwen3.5-4B@abc"
    assert r.data.tags["cxv.reference.run_id"] == "base-Qwen3.5-4B-abc"
    assert "l1.ref.reply_chars_median" in r.data.metrics


def test_human_reference_uses_the_gold_replies_with_no_job(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    _ledger(deps, 650)  # another comparison's count does not limit this one
    o = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE)
    code, out = run(deps, dataclasses.replace(o, wait=False))
    assert code == 0 and out["status"] == "submitted", out
    assert out["jobs"] == {"candidate": jobs(deps)[0].job_id} and len(jobs(deps)) == 1
    finish(deps, "x")
    texts: list[str] = []

    class Rec(Judge):
        def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            texts.extend(it.user_text for it in items)
            return super().run(items, mode=mode)

    judge = Rec()
    code, res = run(deps, o, judge)
    assert code == 0 and res["status"] == "finished", res
    assert judge.calls == 12
    assert all("Let me check order" in t for t in texts)  # the gold assistant turn is judged
    summary = Path(res["summary"]).read_text()
    assert f"reference: the human agent's gold reply (`{DATASET}/" in summary
    assert "| | candidate | human (informative) |" in summary
    assert "informative only, never a gate" in summary
    assert "Gold normalisation `v1`" in summary and "judge prompt version 2" in summary
    assert res["summary"].endswith(f"select-{CAND}-vs-human@gold-v1.md")
    calls = json.loads((deps.settings.cxv_runs_dir / "eval-select" / "calls.json").read_text())
    (key,) = [k for k in calls if k.endswith(f" vs human:{DATASET}/test.jsonl@gold-v1")]
    assert calls[key]["calls"] == 12
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.reference.run_id"] == "human"
    assert "cxv.reference.infer_job" not in r.data.tags
    assert r.data.params["reference_adapter"] == f"human:{DATASET}/test.jsonl@gold-v1"
    assert r.data.params["gold_norm"] == "v1" and r.data.params["judge_prompt_version"] == "2"
    assert r.data.tags["cxv.gold_norm"] == "v1" and r.data.tags["cxv.judge_prompt"] == "2"
    assert r.data.metrics["l2.gold_norm.excluded"] == 0.0


def test_reused_base_replies_must_be_of_the_candidate_base(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    o = dataclasses.replace(opts(selection), reference=select.BASE_REFERENCE, wait=False)
    run(deps, o)
    (gen,) = (deps.settings.cxv_runs_dir / "eval-select").glob("sel-*/base-Qwen3.5-4B-abc")
    state = json.loads((gen / "select-gen.json").read_text())
    state["params"]["revision"] = "abcdef-other"
    (gen / "select-gen.json").write_text(json.dumps(state))
    code, out = run(deps, o)
    assert code == 3 and "not the candidate's base Qwen/Qwen3.5-4B@abc" in out["error"], out


def test_human_reference_refuses_an_empty_gold_reply(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    o = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE)
    run(deps, dataclasses.replace(o, wait=False))
    finish(deps, "x")
    (items_file,) = (deps.settings.cxv_runs_dir / "eval-select").glob(f"sel-*/{CAND}/items.json")
    doc = json.loads(items_file.read_text())
    doc["items"][0]["reference"] = "  "
    items_file.write_text(json.dumps(doc))
    code, out = run(deps, o)
    assert code == 3 and "no gold human reply" in out["error"], out


def test_sampled_candidate_is_its_own_comparison(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    from cx_voice.eval.decoding import Decoding

    d = Decoding(0.7, 0.9, 42)
    o = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE, decoding=d)
    run(deps, dataclasses.replace(o, wait=False))
    (job,) = jobs(deps)
    i = job.command.index
    assert job.command[i("--temperature") + 1] == "0.7"
    assert job.command[i("--top_p") + 1] == "0.9" and job.command[i("--seed") + 1] == "42"
    assert f"/{CAND}@t0.7-p0.9-s42/" in job.command[i("--result_path") + 1]
    # the greedy candidate is a separate comparison with its own replies
    run(deps, dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE, wait=False))
    greedy = [j for j in jobs(deps) if j.job_id != job.job_id]
    assert (
        len(greedy) == 1 and greedy[0].command[greedy[0].command.index("--temperature") + 1] == "0"
    )
    assert "--top_p" not in greedy[0].command and "--seed" not in greedy[0].command
    finish(deps, "x")
    code, res = run(deps, o)
    assert code == 0 and res["status"] == "finished", res
    assert res["summary"].endswith(f"select-{CAND}@t0.7-p0.9-s42-vs-human@gold-v1.md")
    summary = Path(res["summary"]).read_text()
    assert "Candidate decoding: sampled, temperature 0.7, top_p 0.9, seed 42" in summary
    calls = json.loads((deps.settings.cxv_runs_dir / "eval-select" / "calls.json").read_text())
    assert [k for k in calls if "@t0.7-p0.9-s42 vs human:" in k and k.endswith("@gold-v1")]
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.decoding"] == "t0.7-p0.9-s42"
    assert r.data.params["candidate_decoding"] == "t0.7-p0.9-s42"


def test_decoding_validation() -> None:
    from cx_voice.eval.decoding import GREEDY, Decoding

    assert GREEDY.greedy and GREEDY.tag == ""
    with pytest.raises(ValueError, match="fixed seed"):
        Decoding(0.7)
    with pytest.raises(ValueError, match="top_p"):
        Decoding(0.7, 1.5, 1)
    # greedy ignores top_p and seed: a tag would start a new comparison that is greedy anyway
    for kw in ({"top_p": 0.9}, {"seed": 42}):
        with pytest.raises(ValueError, match="only to sampling"):
            Decoding(0.0, **kw)  # type: ignore[arg-type]
    assert Decoding(0.7, None, 42).tag == "t0.7-s42"
    for bad in (
        (float("nan"), None, 1),
        (float("inf"), None, 1),
        (0.7, float("nan"), 1),
        (0.7, None, -1),
    ):
        with pytest.raises(ValueError):
            Decoding(*bad)  # type: ignore[arg-type]


def test_sampled_candidate_vs_its_own_greedy_replies(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    from cx_voice.eval.decoding import Decoding

    same = dataclasses.replace(opts(selection, wait=False), reference=CAND)
    code, out = run(deps, same)
    assert code == 3 and "same run" in out["error"], out
    o = dataclasses.replace(same, decoding=Decoding(0.7, 0.9, 42))
    run(deps, o)
    temps = sorted(j.command[j.command.index("--temperature") + 1] for j in jobs(deps))
    assert temps == ["0", "0.7"]  # one sampled job, one greedy job for the reference
    finish(deps, "x")
    (sampled,) = (deps.settings.cxv_runs_dir / "eval-select").glob(
        f"sel-*/{CAND}@t0.7-p0.9-s42/replies.jsonl"
    )
    sampled.write_text(sampled.read_text().replace("CAND x", "CAND sampled"))  # differ: judged
    code, res = run(deps, dataclasses.replace(o, wait=True))
    assert code == 0 and res["status"] == "finished", res
    assert res["summary"].endswith(f"select-{CAND}@t0.7-p0.9-s42-vs-{CAND}.md")
    calls = json.loads((deps.settings.cxv_runs_dir / "eval-select" / "calls.json").read_text())
    (key,) = [k for k in calls if "@t0.7-p0.9-s42 vs " in k]
    assert key.split(" vs ")[1].endswith(f"/runs/{CAND}@" + key.split("@")[1].split(" ")[0])
    assert "best-effort reproducible" in Path(res["summary"]).read_text()


def _gold(deps: RunDeps, replace: dict[int, str]) -> None:
    (items_file,) = (deps.settings.cxv_runs_dir / "eval-select").glob(f"sel-*/{CAND}/items.json")
    doc = json.loads(items_file.read_text())
    for i, text in replace.items():
        doc["items"][i]["reference"] = text
    items_file.write_text(json.dumps(doc))


class Rec(Judge):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        self.texts.extend(it.user_text for it in items)
        return super().run(items, mode=mode)


def test_normalised_gold_is_judged_and_excluded_items_are_left_out(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    o = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE)
    run(deps, dataclasses.replace(o, wait=False))
    finish(deps, "x")
    _gold(deps, {0: "card &amp; address\\", 1: "chat with us here:."})
    judge = Rec()
    code, res = run(deps, o, judge)
    assert code == 0 and res["status"] == "finished", res
    assert judge.calls == 10  # 5 of 6 prompts: the stripped-link gold is not judged
    assert all("here:." not in t for t in judge.texts)
    assert any("\ncard & address\n</" in t for t in judge.texts)  # unescaped, junk gone
    summary = Path(res["summary"]).read_text()
    assert "1 replies changed (junk 1, unescape 1), 1 prompts left out of L2 (stripped_link 1)" in (
        summary
    )
    m = tracker.client.get_run(res["mlflow_run_id"]).data.metrics
    assert m["l2.gold_norm.excluded"] == 1.0 and m["l2.gold_norm.excluded.stripped_link"] == 1.0
    assert m["l2.gold_norm.changed"] == 1.0 and m["l2.n"] == 5.0


def test_a_comparison_judged_on_the_raw_gold_keeps_it_and_its_prompt(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    raw = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE, gold_norm="off")
    run(deps, dataclasses.replace(raw, wait=False))
    (state,) = (deps.settings.cxv_runs_dir / "eval-select").glob(
        f"sel-*/select-{CAND}-vs-human.json"
    )
    doc = json.loads(state.read_text())
    assert doc["judge_prompt"] == 2
    del doc["judge_prompt"]  # state written before task 4.3, by a judged comparison
    doc["judge"] = {
        "backend": "claude_cli",
        "model": deps.settings.cxv_judge_model or "none",
        "system_sha256": select.select_l2.system_sha256(),
    }
    state.write_text(json.dumps(doc))
    finish(deps, "x")
    _gold(deps, {0: "a & b"})
    judge = Rec()
    code, res = run(deps, dataclasses.replace(raw, gold_norm=None), judge)  # default: auto
    assert code == 0 and res["summary"].endswith(f"select-{CAND}-vs-human.md"), res
    assert any("\na &amp; b\n</" in t for t in judge.texts)  # pinned to prompt version 1
    summary = Path(res["summary"]).read_text()
    assert "Gold replies as written" in summary and "judge prompt version 1" in summary
    assert json.loads(state.read_text())["judge_prompt"] == 1
    # asking for the normalised gold on the same candidate is a separate comparison
    again = Rec()
    code, res = run(deps, dataclasses.replace(raw, gold_norm="v1"), again)
    assert code == 0 and res["summary"].endswith(f"select-{CAND}-vs-human@gold-v1.md"), res
    assert again.calls == 12 and any("\na & b\n</" in t for t in again.texts)


def test_ledger_calls_on_the_raw_gold_keep_it(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    root = deps.settings.cxv_runs_dir / "eval-select"
    root.mkdir(parents=True, exist_ok=True)
    key = f"acme/cx-voice-qwen35-4b/runs/{CAND}@{'f' * 40} vs human:{DATASET}/test.jsonl"
    (root / "calls.json").write_text(json.dumps({key: {"calls": 4, "judges": []}}))
    o = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE, wait=False)
    code, out = run(deps, o)
    assert code == 0, out
    (state,) = root.glob(f"sel-*/select-{CAND}-vs-human.json")
    assert json.loads(state.read_text())["judge_prompt"] == 1  # its verdicts were version 1
    assert not list(root.glob("sel-*/*@gold-v1.json"))


def test_a_raw_gold_state_never_judged_does_not_block_the_normalised_default(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    raw = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE, gold_norm="off")
    run(deps, dataclasses.replace(raw, wait=False))  # state written, nothing judged
    code, out = run(deps, dataclasses.replace(raw, gold_norm=None, wait=False))
    assert code == 0, out
    root = deps.settings.cxv_runs_dir / "eval-select"
    assert list(root.glob(f"sel-*/select-{CAND}-vs-human@gold-v1.json"))


def test_human_reference_refuses_replies_claude_wrote(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tmp_path: Path
) -> None:
    row = {**json.loads(selection.read_text().splitlines()[0]), "source": "opswat_docs"}
    test = tmp_path / "ai" / "test.jsonl"
    test.parent.mkdir()
    test.write_text(json.dumps(row) + "\n")
    m = select_set.build(test, tmp_path / "sel-ai", DATASET, n=1, ai_written=True)
    o = opts(tmp_path / "sel-ai" / m["file"])
    code, out = run(deps, dataclasses.replace(o, reference=select.HUMAN_REFERENCE))
    assert code == 3 and "Claude wrote 1 of" in out["error"], out
    assert not jobs(deps)


def test_gold_norm_refusals(deps: RunDeps, runs: tuple[Path, Path], selection: Path) -> None:
    code, out = run(deps, opts(selection, gold_norm="v1"))
    assert code == 3 and "--reference human only" in out["error"], out
    o = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE, gold_norm="v9")
    code, out = run(deps, o)
    assert code == 3 and "use v1 or off" in out["error"], out


def test_a_report_from_before_4_3_still_renders(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    o = dataclasses.replace(opts(selection), reference=select.HUMAN_REFERENCE)
    run(deps, dataclasses.replace(o, wait=False))
    finish(deps, "x")
    code, res = run(deps, o)
    assert code == 0, res
    report = tracker.load_json_artifact(res["mlflow_run_id"], "select/report.json")
    for key in ("judge_prompt", "gold_norm", "rendering"):
        del report[key]
    for key in ("position_a_share", "position_decisive_answers", "position_warnings"):
        del report["l2"][key]
    del report["reference"]["gold_norm"]
    md = select.summary_md(report)
    assert "judge prompt version 1" in md and "slot A takes n/a" in md
    assert "Gold normalisation" not in md and "position-bias warning" not in md
    assert "Prompt rendering" not in md


# --- prompt rendering: candidate dataset vs selection set (4.3) -------------------------------


def _retrain(deps: RunDeps, run_id: str, **state: Any) -> None:
    """Rewrite the fake train run's dataset fields (``None`` removes one)."""
    path = deps.settings.cxv_runs_dir / run_id / "train_run.json"
    doc = json.loads(path.read_text())
    for k, v in state.items():
        if v is None:
            doc.pop(k, None)
        else:
            doc[k] = v
    path.write_text(json.dumps(doc))


def _system_shas(
    hub: Any, by_sha: dict[str, str], test_files: dict[str, bytes] | None = None
) -> None:
    """Dataset manifests whose ``student_system_sha256`` depends on the revision read, and the
    ``sft/test.jsonl`` bytes of each revision in ``test_files`` (others unreadable)."""
    plain = hub.read_file
    tests = test_files or {}

    def read_file(repo_id: str, repo_type: str, path: str, revision: str) -> bytes:
        if repo_type == "dataset" and path == "manifest.json":
            if revision not in by_sha:
                raise FileNotFoundError(revision)
            return json.dumps({"student_system_sha256": by_sha[revision]}).encode()
        if repo_type == "dataset" and path == "sft/test.jsonl":
            if revision not in tests:
                raise FileNotFoundError(revision)
            return tests[revision]
        return plain(repo_id, repo_type, path, revision)

    hub.read_file = read_file


def test_same_dataset_runs_and_records_both_system_prompt_hashes(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    _system_shas(deps.hub, {DATA_SHA: "a" * 64})
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    code, res = run(deps, opts(selection))
    assert code == 0 and res["status"] == "finished", res
    summary = Path(res["summary"]).read_text()
    assert (
        f"candidate trained on acme/data@{'d' * 12} (v3), student_system_sha256 `{'a' * 12}`"
        in summary
    )
    assert "Same dataset: the candidate sees the prompts it trained on." in summary
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.rendering_match"] == "true"
    assert r.data.params["candidate_student_system_sha256"] == "a" * 64
    assert r.data.params["selection_student_system_sha256"] == "a" * 64
    assert r.data.params["candidate_dataset"] == f"acme/data@{DATA_SHA} (v3)"
    report = tracker.load_json_artifact(res["mlflow_run_id"], "select/report.json")
    assert report["rendering"]["match"] is True and report["rendering"]["problems"] == []


def test_candidate_from_another_dataset_is_refused_before_any_job(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    other = "e" * 40
    _retrain(deps, CAND, data_sha=other, data_tag="v3b")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, other: "b" * 64})
    code, out = run(deps, opts(selection, wait=False))
    assert code == 3, out
    assert f"candidate trained on acme/data@{'e' * 12} (v3b)" in out["error"]
    assert f"student_system_sha256 {'b' * 12} (candidate) != {'a' * 12} (selection)" in out["error"]
    assert "--allow-cross-dataset" in out["error"]
    assert jobs(deps) == []  # nothing queued, no eval run state written
    assert not list((deps.settings.cxv_runs_dir / "eval-select").glob("sel-*/select-*.json"))


def test_unreadable_manifest_on_another_dataset_is_still_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    _retrain(deps, CAND, data_sha="e" * 40)
    _system_shas(deps.hub, {})
    code, out = run(deps, opts(selection, wait=False))
    assert code == 3 and "student_system_sha256 unknown" in out["error"], out


def test_candidate_without_a_recorded_dataset_is_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    _retrain(deps, CAND, data_sha=None, dataset_repo=None)
    code, out = run(deps, opts(selection, wait=False))
    assert code == 3 and f"candidate {CAND} records no training dataset" in out["error"], out


def test_selection_label_without_a_commit_is_refused(
    deps: RunDeps, runs: tuple[Path, Path], tmp_path: Path
) -> None:
    test = tmp_path / "data2" / "sft" / "test.jsonl"
    test.parent.mkdir(parents=True)
    test.write_text("".join(json.dumps(conv(i)) + "\n" for i in range(12)))
    manifest = select_set.build(test, tmp_path / "sel2", "acme/data@v3", n=6, seed=1)
    code, out = run(deps, opts(tmp_path / "sel2" / str(manifest["file"]), wait=False))
    assert code == 3 and "names no repo@commit" in out["error"], out


def test_allow_cross_dataset_runs_and_flags_the_mismatch(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    other = "e" * 40
    _retrain(deps, CAND, data_sha=other, data_tag="v3b")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, other: "b" * 64})
    o = opts(selection, allow_cross_dataset=True)
    run(deps, dataclasses.replace(o, wait=False))
    finish(deps, "x")
    code, res = run(deps, o)
    assert code == 0 and res["status"] == "finished", res
    summary = Path(res["summary"]).read_text()
    assert "**MISMATCH, run with --allow-cross-dataset**" in summary
    assert (
        f"selection set from acme/data@{'d' * 12} (v3), student_system_sha256 `{'a' * 12}`"
        in summary
    )
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.rendering_match"] == "overridden"
    assert r.data.params["candidate_student_system_sha256"] == "b" * 64


def test_reference_from_another_dataset_is_not_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    """Only the candidate is checked: past comparisons against pilot A (trained on v1) on a v3
    set stay runnable."""
    _retrain(deps, REF, data_sha="e" * 40, data_tag="v1")
    code, out = run(deps, opts(selection, wait=False))
    assert code == 0 and out["status"] == "submitted", out


def test_rendering_line_says_unknown_for_an_unreadable_hash() -> None:
    from cx_voice.eval.select import _rendering_text

    line = _rendering_text(
        {
            "match": True,
            "overridden": False,
            "problems": [],
            "candidate": {
                "dataset_repo": "r",
                "dataset_sha": "s",
                "data_tag": "v3",
                "student_system_sha256": None,
            },
            "selection": {
                "dataset_repo": "r",
                "dataset_sha": "s",
                "data_tag": "v3",
                "student_system_sha256": None,
            },
        }
    )
    assert "student_system_sha256 unknown" in line and "Same dataset" in line


def test_same_dataset_with_an_unreadable_hub_still_runs(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    _system_shas(deps.hub, {})  # every manifest read fails
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    code, res = run(deps, opts(selection))
    assert code == 0 and res["status"] == "finished", res
    summary = Path(res["summary"]).read_text()
    assert "student_system_sha256 unknown" in summary and "Same dataset" in summary
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.rendering_match"] == "true"


def test_toggling_the_flag_keeps_the_same_eval_run(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    code, out = run(deps, opts(selection, wait=False))
    assert code == 0, out
    code, out2 = run(deps, opts(selection, wait=False, allow_cross_dataset=True))
    assert code == 0 and out2["mlflow_run_id"] == out["mlflow_run_id"], out2
    assert len(jobs(deps)) == 2


def test_resumed_eval_run_from_before_the_check_gets_the_rendering_params(
    deps: RunDeps,
    runs: tuple[Path, Path],
    selection: Path,
    tracker: Tracker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _system_shas(deps.hub, {DATA_SHA: "a" * 64})
    params = select._rendering_params
    monkeypatch.setattr(select, "_rendering_params", lambda _r: {})  # an eval run from before
    code, out = run(deps, opts(selection, wait=False))
    assert code == 0, out
    run_id = out["mlflow_run_id"]
    assert "candidate_dataset" not in tracker.client.get_run(run_id).data.params
    monkeypatch.setattr(select, "_rendering_params", params)
    finish(deps, "x")
    code, res = run(deps, opts(selection))
    assert code == 0 and res["mlflow_run_id"] == run_id, res
    got = tracker.client.get_run(run_id).data.params
    assert got["candidate_student_system_sha256"] == "a" * 64
    assert got["candidate_dataset"] == DATASET


# --- equivalent dataset (v3c on a v3b set) ----------------------------------------------------

V3C = "c" * 40


def _source_bytes(selection: Path) -> bytes:
    """The test file the ``selection`` fixture was built from."""
    return (selection.parent.parent / "data" / "sft" / "test.jsonl").read_bytes()


def test_equivalent_dataset_runs_and_is_tagged_equivalent(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    """Same system prompts and a byte-identical sft/test.jsonl: accepted without the flag."""
    src = _source_bytes(selection)
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, V3C: "a" * 64}, {V3C: src})
    run(deps, opts(selection, wait=False))
    finish(deps, "x")
    code, res = run(deps, opts(selection))
    assert code == 0 and res["status"] == "finished", res
    digest = hashlib.sha256(src).hexdigest()
    summary = Path(res["summary"]).read_text()
    assert "Equivalent dataset: same system prompts" in summary
    assert f"sha256 `{digest[:12]}` equals the selection source's `{digest[:12]}`" in summary
    assert "MISMATCH" not in summary
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.rendering_match"] == "equivalent"
    assert r.data.params["candidate_test_sha256"] == digest
    assert r.data.params["selection_source_sha256"] == digest
    report = tracker.load_json_artifact(res["mlflow_run_id"], "select/report.json")
    rendering = report["rendering"]
    assert rendering["equivalent"] is True and rendering["match"] is False
    assert rendering["overridden"] is False and rendering["problems"] == []


def test_equivalent_hashes_but_another_test_file_is_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, V3C: "a" * 64}, {V3C: b"another test split"})
    code, out = run(deps, opts(selection, wait=False))
    assert code == 3, out
    assert "sft/test.jsonl sha256" in out["error"] and "(selection source)" in out["error"]
    assert jobs(deps) == []


def test_same_test_file_but_another_system_hash_is_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, V3C: "b" * 64}, {V3C: _source_bytes(selection)})
    code, out = run(deps, opts(selection, wait=False))
    assert code == 3, out
    assert f"student_system_sha256 {'b' * 12} (candidate) != {'a' * 12}" in out["error"]
    assert jobs(deps) == []


@pytest.mark.parametrize("unknown", ["system_hash", "test_file"])
def test_unknown_hash_or_test_file_is_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, unknown: str
) -> None:
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    if unknown == "system_hash":  # the candidate manifest is unreadable, the test file matches
        _system_shas(deps.hub, {DATA_SHA: "a" * 64}, {V3C: _source_bytes(selection)})
        expected = "student_system_sha256 unknown"
    else:  # hashes match, the candidate's test file is unreadable
        _system_shas(deps.hub, {DATA_SHA: "a" * 64, V3C: "a" * 64})
        expected = "test file sha256 unknown"
    code, out = run(deps, opts(selection, wait=False))
    assert code == 3 and expected in out["error"], out
    assert jobs(deps) == []


def test_selection_manifest_without_a_source_sha_is_refused(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    manifest_path = selection.with_suffix(".json")
    doc = json.loads(manifest_path.read_text())
    doc.pop("source_sha256")
    manifest_path.write_text(json.dumps(doc))
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, V3C: "a" * 64}, {V3C: _source_bytes(selection)})
    code, out = run(deps, opts(selection, wait=False))
    assert code == 3 and "test file sha256 unknown" in out["error"], out
    assert jobs(deps) == []


def test_equivalent_dataset_with_the_flag_is_still_equivalent(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    """``--allow-cross-dataset`` overrides nothing on an equivalent dataset."""
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, V3C: "a" * 64}, {V3C: _source_bytes(selection)})
    code, out = run(deps, opts(selection, wait=False, allow_cross_dataset=True))
    assert code == 0, out
    r = tracker.client.get_run(out["mlflow_run_id"])
    assert r.data.tags["cxv.rendering_match"] == "equivalent"


def test_another_test_file_with_the_flag_runs_overridden_and_says_why(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    _system_shas(deps.hub, {DATA_SHA: "a" * 64, V3C: "a" * 64}, {V3C: b"another test split"})
    o = opts(selection, allow_cross_dataset=True)
    run(deps, dataclasses.replace(o, wait=False))
    finish(deps, "x")
    code, res = run(deps, o)
    assert code == 0 and res["status"] == "finished", res
    summary = Path(res["summary"]).read_text()
    assert "**MISMATCH, run with --allow-cross-dataset**" in summary
    assert "sft/test.jsonl sha256" in summary and "(selection source)" in summary
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.rendering_match"] == "overridden"
    other = hashlib.sha256(b"another test split").hexdigest()
    assert r.data.params["candidate_test_sha256"] == other


def test_unreadable_values_on_another_dataset_are_logged_as_unknown(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    """Not ``None`` and not "same dataset": a cross-dataset run whose Hub reads all failed."""
    _retrain(deps, CAND, data_sha=V3C, data_tag="v3c")
    _system_shas(deps.hub, {})
    code, out = run(deps, opts(selection, wait=False, allow_cross_dataset=True))
    assert code == 0, out
    params = tracker.client.get_run(out["mlflow_run_id"]).data.params
    assert params["candidate_test_sha256"] == "unknown"
    assert params["candidate_student_system_sha256"] == "unknown"
    assert params["selection_student_system_sha256"] == "unknown"


def test_a_conflicting_old_param_does_not_drop_the_new_ones(
    deps: RunDeps,
    runs: tuple[Path, Path],
    selection: Path,
    tracker: Tracker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run from #128 logged the system hash as ``None`` during a Hub outage; resumed now, that
    param keeps its value and the test-file params are still added."""
    params = select._rendering_params
    monkeypatch.setattr(
        select,
        "_rendering_params",
        lambda r: {"candidate_student_system_sha256": "None"},
    )
    _system_shas(deps.hub, {DATA_SHA: "a" * 64})
    code, out = run(deps, opts(selection, wait=False))
    assert code == 0, out
    run_id = out["mlflow_run_id"]
    monkeypatch.setattr(select, "_rendering_params", params)
    finish(deps, "x")
    code, res = run(deps, opts(selection))
    assert code == 0 and res["mlflow_run_id"] == run_id, res
    got = tracker.client.get_run(run_id).data.params
    assert got["candidate_student_system_sha256"] == "None"  # MLflow keeps the first value
    assert got["candidate_test_sha256"] == "not checked (same dataset)"
    assert got["selection_source_sha256"] == hashlib.sha256(_source_bytes(selection)).hexdigest()


def test_same_dataset_records_the_test_sha_as_not_checked(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    _system_shas(deps.hub, {DATA_SHA: "a" * 64})
    code, out = run(deps, opts(selection, wait=False))
    assert code == 0, out
    params = tracker.client.get_run(out["mlflow_run_id"]).data.params
    assert params["candidate_test_sha256"] == "not checked (same dataset)"
    assert params["selection_source_sha256"] == hashlib.sha256(_source_bytes(selection)).hexdigest()


# --- checkpoint choice (3.7) ------------------------------------------------------------------


def test_candidate_checkpoint_is_its_own_comparison(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    cand_dir = runs[0]
    (cand_dir / "output" / "checkpoint-10").mkdir()
    mid = dataclasses.replace(opts(selection), candidate_checkpoint="checkpoint-10")
    code, out = run(deps, dataclasses.replace(mid, wait=False))
    assert code == 0 and out["status"] == "submitted", out
    cand_job, ref_job = sorted(jobs(deps), key=lambda j: CAND not in str(j.command))
    i = cand_job.command.index
    assert cand_job.command[i("--adapters") + 1] == str(cand_dir / "output" / "checkpoint-10")
    assert f"/{CAND}@checkpoint-10/" in cand_job.command[i("--result_path") + 1]
    assert ref_job.command[ref_job.command.index("--adapters") + 1].endswith("checkpoint-20")
    # no option: the plain comparison is a different eval run with its own replies job
    code, plain = run(deps, opts(selection, wait=False))
    assert plain["mlflow_run_id"] != out["mlflow_run_id"]
    assert len(jobs(deps)) == 3  # the reference replies are shared, the candidate's are not
    plain_job = [j for j in jobs(deps) if j.job_id not in (cand_job.job_id, ref_job.job_id)][0]
    assert plain_job.command[plain_job.command.index("--adapters") + 1].endswith("checkpoint-20")
    assert f"/{CAND}/" in plain_job.command[plain_job.command.index("--result_path") + 1]
    # the final checkpoint named explicitly is the plain comparison, not a third one
    final = dataclasses.replace(opts(selection), candidate_checkpoint="checkpoint-20", wait=False)
    code, again = run(deps, final)
    assert again["mlflow_run_id"] == plain["mlflow_run_id"] and len(jobs(deps)) == 3
    finish(deps, "x")
    code, res = run(deps, mid)
    assert code == 0 and res["status"] == "finished", res
    assert res["summary"].endswith(f"select-{CAND}@checkpoint-10-vs-{REF}.md")
    assert "Candidate checkpoint: `checkpoint-10`" in Path(res["summary"]).read_text()
    r = tracker.client.get_run(res["mlflow_run_id"])
    assert r.data.tags["cxv.checkpoint"] == "checkpoint-10"
    assert r.data.tags["mlflow.runName"] == f"select-{CAND}@checkpoint-10-vs-{REF}"
    assert r.data.params["candidate_checkpoint"] == "checkpoint-10"
    assert r.data.params["candidate_adapter"].endswith("@checkpoint-10")
    calls = json.loads((deps.settings.cxv_runs_dir / "eval-select" / "calls.json").read_text())
    assert [k for k in calls if f"{CAND}@checkpoint-10 vs" in k or "@checkpoint-10 vs" in k]
    # the plain comparison has no checkpoint tag and its own ceiling
    code, res2 = run(deps, opts(selection))
    assert res2["mlflow_run_id"] == plain["mlflow_run_id"]
    assert "cxv.checkpoint" not in tracker.client.get_run(res2["mlflow_run_id"]).data.tags
    assert (
        len(
            [
                k
                for k in json.loads(
                    (deps.settings.cxv_runs_dir / "eval-select" / "calls.json").read_text()
                )
                if "@checkpoint-10" not in k
            ]
        )
        == 1
    )


def test_candidate_checkpoint_refusals(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path
) -> None:
    for bad in ("checkpoint-99", "../output", "final"):
        o = dataclasses.replace(opts(selection), candidate_checkpoint=bad)
        code, out = run(deps, o)
        assert code == 3 and out["status"] == "refused", out
    assert jobs(deps) == []
    # the candidate's checkpoint against the same run's final one is a real comparison
    (runs[0] / "output" / "checkpoint-10").mkdir()
    o = dataclasses.replace(opts(selection), reference=CAND, candidate_checkpoint="checkpoint-10")
    assert run(deps, dataclasses.replace(o, wait=False))[0] == 0
    # ... but naming the final checkpoint against itself is not
    same = dataclasses.replace(o, candidate_checkpoint="checkpoint-20")
    code, out = run(deps, same)
    assert code == 3 and "same run" in out["error"]


def test_cli_select_declares_the_candidate_checkpoint_option() -> None:
    """The command's parameters, not its rendered help (Rich wraps it by terminal width)."""
    import typer.main

    from cx_voice.cli import app

    group: Any = typer.main.get_command(app)
    cmd = group.commands["eval"].commands["select"]
    assert "--candidate-checkpoint" in {o for p in cmd.params for o in p.opts}


def test_mid_run_candidate_checkpoint_is_refused_without_an_orphan_run(
    deps: RunDeps, runs: tuple[Path, Path], selection: Path, tracker: Tracker
) -> None:
    (runs[0] / "output" / "checkpoint-10").mkdir()
    path = runs[0] / "train_run.json"
    state = json.loads(path.read_text())
    state.update(finished=False, job_id="running-job")
    path.write_text(json.dumps(state))
    job = deps.queue.submit(["swift", "sft", "x"], "swift", {})
    state["job_id"] = job.job_id
    path.write_text(json.dumps(state))
    before = len(tracker.client.search_runs([tracker.experiment_id()]))
    o = dataclasses.replace(opts(selection), candidate_checkpoint="checkpoint-10")
    code, out = run(deps, o)
    assert code == 3 and "not done" in out["error"], out
    assert len(tracker.client.search_runs([tracker.experiment_id()])) == before
    assert len(jobs(deps)) == 1  # only the train job

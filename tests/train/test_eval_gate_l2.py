"""``cxv eval l2`` (task 4.2) end to end with fakes: queue on disk, sqlite MLflow, a fake judge.

No network and no ``claude``: ``select_l2.make_judge`` is patched to fail if a test reaches it.
Lives next to the train tests for their fixtures.
"""

from __future__ import annotations

import dataclasses
import json
import re
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml
from train_fakes import SECRET, complete_job

from cx_voice.common.config import L2Thresholds
from cx_voice.common.judge import JudgeItem, JudgeSpec, JudgeStore, Verdict
from cx_voice.common.judge_cli import JudgeAuthError, JudgeLimitReached
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import Tracker
from cx_voice.eval import gate_l2, select_l2
from cx_voice.eval.select_l2 import PairwiseVerdict
from cx_voice.ops.queue import JobQueue
from cx_voice.train.run import RunDeps

CAND = "sft-20261214T084545Z-00000b"
REF = "sft-20261211T104452Z-00000a"
N = 12
REPORT_KEYS = {
    "format", "candidate", "baseline", "eval", "judge", "n_paired", "complete", "checks",
    "pass", "usage",
}  # fmt: skip


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("a test reached the real judge")

    monkeypatch.setattr(select_l2, "make_judge", boom)


def voice(source: str, conv: int) -> dict[str, Any]:
    return {
        "id": f"{source}:{conv}#2",
        "source": source,
        "license": "x",
        "kind": "voice",
        "context": [
            {"role": "system", "content": "You are Ozzy."},
            {"role": "user", "content": f"where is order {conv}"},
        ],
        "reference": f"Let me check order {conv} for you.",
    }


@pytest.fixture
def eval_file(tmp_path: Path) -> Path:
    rows = [voice("jira", i) for i in range(10)] + [voice("written", i) for i in range(6)]
    path = tmp_path / "eval" / "eval-v4.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def make_run(deps: RunDeps, tracker: Tracker, run_id: str) -> str:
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
    return parent


@pytest.fixture
def runs(deps: RunDeps, tracker: Tracker) -> dict[str, str]:
    return {CAND: make_run(deps, tracker, CAND), REF: make_run(deps, tracker, REF)}


def finish(deps: RunDeps, status: str = "done") -> None:
    """Complete every queued job; done ones get replies: the candidate's read as human."""
    for job in deps.queue.list():
        if job.status != "queued":
            continue
        complete_job(deps, Path("/nonexistent"), job.job_id, status, write_output=False)
        if status != "done":
            continue
        result = Path(job.command[job.command.index("--result_path") + 1])
        items = json.loads((result.parent / "items.json").read_text())["items"]
        who = "CAND" if CAND in str(result) else ("ref" if REF in str(result) else "stock")
        rows = [
            {
                "response": f"<think>\n\n</think>\n\n{who} reply {i}.",
                "messages": [*it["context"], {"role": "assistant", "content": "x"}],
            }
            for i, it in enumerate(items)
        ]
        result.write_text("".join(json.dumps(r) + "\n" for r in rows))


class FakeCli:
    """Claude CLI-like judge: one observer record per real call, verdicts kept in the store.

    Pairwise: a reply with ``CAND`` reads as human, every other model reply loses to the gold.
    Scores: correctness 4, policy 5 (``cp`` overrides)."""

    backend = "claude_cli"

    def __init__(
        self,
        spec: JudgeSpec,
        store: JudgeStore,
        log: list[str],
        cp: Callable[[str], Verdict | None] | None = None,
    ) -> None:
        self.spec, self.store, self.log, self.cp = spec, store, log, cp
        self.observer: JudgeObserver | None = None

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for it in items:
            if (hit := self.store.get(it)) is not None:
                out[it.custom_id] = hit
                continue
            self.log.append(mode)
            if self.spec.output_model is PairwiseVerdict:
                a = re.search(r"<a>\n(.*)\n</a>", it.user_text, re.S)
                assert a
                model_slot, gold_slot = ("B", "A") if "Let me check" in a.group(1) else ("A", "B")
                winner = model_slot if "CAND reply" in it.user_text else gold_slot
                v = Verdict(it.custom_id, {"winner": winner, "reason": "r"})
            else:
                reply = it.user_text.rsplit("<reply>\n", 1)[1]
                got = self.cp(reply) if self.cp else None
                v = got or Verdict(
                    it.custom_id, {"correctness": 4, "policy": 5, "violations": [], "reason": "r"}
                )
            v = dataclasses.replace(v, custom_id=it.custom_id, backend=self.backend)
            if not v.retryable:
                self.store.put(it.content_sha, v)
            if self.observer is not None:
                self.observer.record(it, v, start_ns=0)
            out[it.custom_id] = v
        return out


class Factory:
    def __init__(self, cp: Callable[[str], Verdict | None] | None = None) -> None:
        self.calls: list[str] = []
        self.made = 0
        self.cp = cp

    def __call__(self, spec: JudgeSpec, store: JudgeStore) -> FakeCli:
        self.made += 1
        assert isinstance(store, gate_l2.GateJudgeStore)
        assert store.root.parent.name == "eval-gate"
        return FakeCli(spec, store, self.calls, self.cp)


class Sink:
    def __init__(self, fail: bool = False) -> None:
        self.n, self.fail = 0, fail
        self.server: set[str] = set()

    def emit(self, name: str, **kw: object) -> str:
        if self.fail:
            raise RuntimeError("trace export failed")
        self.n += 1
        self.server.add(tid := uuid.uuid4().hex)
        return tid

    def on_server(self, trace_ids: dict[str, str]) -> set[str]:
        return {cid for cid, tid in trace_ids.items() if tid in self.server}


def backend_of(sink: Sink) -> Any:
    @contextmanager
    def backend(run_id: str) -> Iterator[Sink]:
        yield sink

    return backend


def thresholds(**kw: Any) -> L2Thresholds:
    base = {
        "judge": {"backend": "claude_cli", "model": "claude-opus-5-5"},
        "human_likeness_ci": 0.95,
        "correctness_drop_max": 0.0,
        "policy_drop_max": 0.0,
        "min_pairs": 10,
    }
    return L2Thresholds.model_validate({**base, **kw})


def opts(eval_file: Path, **kw: Any) -> gate_l2.GateL2Options:
    kw.setdefault("candidate", CAND)
    kw.setdefault("baseline", REF)
    kw.setdefault("n", N)
    return gate_l2.GateL2Options(eval_file=eval_file, **kw)


def run(
    deps: RunDeps,
    o: gate_l2.GateL2Options,
    factory: Any = None,
    sink: Sink | None = None,
    l2: L2Thresholds | None = None,
) -> tuple[int, dict[str, Any]]:
    return gate_l2.run_gate_l2(
        deps,
        o,
        lambda _m: None,
        scorer_factory=factory if factory is not None else Factory(),
        backend=backend_of(sink or Sink()),
        thresholds=l2 or thresholds(),
        resamples=300,
    )


def jobs(deps: RunDeps) -> list[Any]:
    return list(deps.queue.list())


def eval_runs(tracker: Tracker) -> list[Any]:
    exp = tracker.experiment_id()
    return [r for r in tracker.client.search_runs([exp]) if r.data.tags.get("cxv.eval") == "l2"]


# --- refusals and the spend guard ---------------------------------------------------------------


def test_judge_without_max_calls_is_refused_before_any_job_or_call(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker
) -> None:
    messages: list[str] = []
    code, out = gate_l2.run_gate_l2(
        deps, opts(eval_file), messages.append, thresholds=thresholds()
    )  # default scorer factory: it must not be reached
    assert code == 3 and "--max-calls" in out["error"]
    assert out["estimate"]["new_calls"] == 3 * N * 2 and not out["estimate"]["known"]
    assert any("estimate" in m for m in messages)  # printed before the refusal
    assert jobs(deps) == [] and eval_runs(tracker) == []
    assert not (deps.settings.cxv_runs_dir / "eval-gate").exists()


def test_dry_run_samples_and_estimates_only(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker
) -> None:
    factory = Factory()
    code, out = run(deps, opts(eval_file, dry_run=True), factory)
    assert code == 0 and out["status"] == "dry_run"
    assert out["sample"]["n_sampled"] == N and out["sample"]["strata"] == {"jira": 8, "written": 4}
    assert out["estimate"]["max_calls_needed"] == 3 * N * 2 + 1
    assert out["estimate"]["ceiling_per_side"] == 40
    assert factory.made == 0 and jobs(deps) == [] and eval_runs(tracker) == []


def test_refusals(deps: RunDeps, runs: dict[str, str], eval_file: Path) -> None:
    for o, msg in (
        (opts(eval_file, baseline=None, max_calls=9), "needs --baseline"),
        (opts(eval_file, baseline=CAND, max_calls=9), "same run"),
        (opts(eval_file, candidate="base", baseline=None, max_calls=9), "--base-of"),
        (opts(eval_file, candidate="base", base_of=CAND, max_calls=9), "no --baseline"),
        (opts(eval_file, base_of=CAND, max_calls=9), "only for --candidate base"),
        (opts(eval_file, eval_sha256="0" * 64, max_calls=9), "pinned"),
        (opts(eval_file, n=40, max_calls=9), "only 16 conversations"),
        (opts(eval_file, baseline="nope", max_calls=9), "not a train run id"),
    ):
        code, out = run(deps, o)
        assert code == 3 and msg in out["error"], (msg, out)
    assert jobs(deps) == []


# --- the gate ---------------------------------------------------------------------------------


def test_gate_end_to_end_contract(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker
) -> None:
    code, out = run(deps, opts(eval_file, wait=False, max_calls=200))
    assert code == 0 and out["status"] == "submitted", out
    queued = jobs(deps)
    assert len(queued) == 2 and all(j.command[:2] == ["swift", "infer"] for j in queued)
    assert all(j.env["CXV_PARENT_RUN_ID"] == out["mlflow_run_id"] for j in queued)
    assert all(j.env.get("CXV_TASK", "4.2") == "4.2" for j in queued)
    assert all("--temperature" in j.command for j in queued)
    finish(deps)
    factory, sink = Factory(), Sink()
    code, res = run(deps, opts(eval_file, max_calls=200), factory, sink)
    assert code == 0 and res["status"] == "passed" and res["pass"] is True, res
    assert len(factory.calls) == 2 * (2 * N + N)
    assert sink.n == len(factory.calls)  # every call traced
    rid = res["mlflow_run_id"]
    r = tracker.client.get_run(rid)
    tags = r.data.tags
    assert tags["cxv.kind"] == "eval" and tags["cxv.eval"] == "l2"
    assert tags["cxv.train.run_id"] == CAND and tags["mlflow.parentRunId"] == runs[CAND]
    assert tags["cxv.l2.complete"] == "true" and tags["cxv.l2.pass"] == "true"
    assert (
        tags["cxv.judge.backend"] == "claude_cli" and tags["cxv.judge.model"] == "claude-opus-5-5"
    )
    assert len(tags["cxv.judge.hl_system_sha256"]) == 64
    assert tags["cxv.judge.cp_system_sha256"] == gate_l2.cp_system_sha256()
    assert tags["cxv.eval_sha256"] == gate_l2.load_eval(eval_file)[1]
    assert tags["cxv.decoding"] == "greedy" and tags["cxv.l2.reply_view"] == "raw"
    assert r.info.status == "FINISHED" and r.info.run_name == f"l2-{CAND}-vs-{REF}"
    report = tracker.load_json_artifact(rid, "gate-l2/report.json")
    assert set(report) >= REPORT_KEYS
    assert report["format"] == "cx-voice/gate-l2/v1" and report["complete"] is True
    assert report["candidate"]["run_id"] == CAND and report["candidate"]["replies_sha256"]
    assert report["baseline"]["kind"] == "run" and report["baseline"]["replies_sha256"]
    assert set(report["eval"]) >= {"file", "sha256", "sample_seed", "sample_sha256", "n_sampled",
                                   "exclusions"}  # fmt: skip
    assert set(report["judge"]) >= {"backend", "model", "effort", "hl_system_sha256",
                                    "cp_system_sha256", "prompt_version"}  # fmt: skip
    assert report["n_paired"] == N
    for name in ("human_likeness", "correctness", "policy"):
        c = report["checks"][name]
        assert {"pass", "rule", "point", "ci95"} <= set(c) and c["pass"] is True
    assert report["checks"]["human_likeness"]["ci95"] == [-1.0, -1.0]  # cand always wins
    assert report["human_likeness"]["cand"]["win_rate"] == 1.0
    m = r.data.metrics
    assert m["l2.hl.drop"] == -1.0 and m["l2.pass.overall"] == 1.0 and m["l2.n_paired"] == N
    summary = Path(res["summary"]).read_text()
    assert "Decision: **PASS**" in summary and SECRET not in summary
    assert tracker.load_json_artifact(rid, "gate-l2/exemplars.json")["human_likeness"] == []
    # a finished gate is a no-op; replies and verdicts are never redone
    factory2 = Factory()
    code, again = run(deps, opts(eval_file, max_calls=200), factory2)
    assert code == 0 and again["already_finished"] and factory2.calls == []


def test_replies_are_never_regenerated_and_verdicts_are_reused(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker, tmp_path: Path
) -> None:
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    assert run(deps, opts(eval_file, max_calls=200))[0] == 0
    # the queue forgets every job (another cache dir): present replies are still used as they are
    fresh = dataclasses.replace(deps, queue=JobQueue(tmp_path / "other-cache"))
    factory = Factory()
    code, out = run(fresh, opts(eval_file, max_calls=200, drop_rule_vs_stock=False), factory)
    assert code == 0 and jobs(fresh) == [] and factory.calls == [], out
    assert len(eval_runs(tracker)) == 2  # other rules: a new eval run


def test_stock_report_then_gate_vs_base_reuses_the_stock_half(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker
) -> None:
    stock = opts(eval_file, candidate="base", baseline=None, base_of=CAND, max_calls=100)
    code, out = run(deps, dataclasses.replace(stock, wait=False))
    assert code == 0 and out["status"] == "submitted" and len(jobs(deps)) == 1
    finish(deps)
    factory = Factory()
    code, res = run(deps, stock, factory)
    assert code == 0 and res["status"] == "finished" and res["pass"] is None, res
    assert len(factory.calls) == 3 * N
    r = tracker.client.get_run(res["mlflow_run_id"])
    sha8 = gate_l2.load_eval(eval_file)[1][:8]
    assert r.info.run_name == f"baseline-stock-qwen35-4b-{sha8}"
    assert (
        r.data.tags["cxv.kind"] == "eval_baseline" and r.data.tags["cxv.l2.pass"] == "not_evaluated"
    )
    assert "mlflow.parentRunId" not in r.data.tags and "cxv.train.run_id" not in r.data.tags
    report = tracker.load_json_artifact(res["mlflow_run_id"], "gate-l2/report.json")
    assert report["baseline"] is None and report["candidate"]["kind"] == "stock"
    assert report["candidate"]["identity"] == "base:Qwen/Qwen3.5-4B@abc"
    assert report["checks"]["human_likeness"]["point"] == 0.0  # stock never passes for human
    # the gate vs base: one new job (the candidate), the stock verdicts are reused
    gate = opts(eval_file, baseline="base", wait=False, max_calls=100)
    code, out = run(deps, gate)
    assert out["status"] == "submitted" and len(jobs(deps)) == 2
    finish(deps)
    factory = Factory()
    code, res = run(deps, dataclasses.replace(gate, wait=True), factory)
    assert code == 0 and res["pass"] is True, res
    assert len(factory.calls) == 3 * N  # the candidate half only
    report = tracker.load_json_artifact(res["mlflow_run_id"], "gate-l2/report.json")
    assert report["baseline"]["kind"] == "stock" and report["rules"]["baseline_is_stock"]
    assert report["checks"]["human_likeness"]["superiority_required"] is True
    assert any("stock model" in w for w in report["warnings"])


def test_a_verdict_of_another_backend_in_the_gate_store_is_never_a_hit(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    """Traced but rewritten as anthropic: every item is a miss, so re-judging all of them
    would pass the ledger ceilings: refused before any call."""
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    assert run(deps, opts(eval_file, max_calls=200))[0] == 0
    for store in (deps.settings.cxv_runs_dir / "eval-gate").glob("judge-*/verdicts.jsonl"):
        store.write_text(store.read_text().replace('"claude_cli"', '"anthropic"'))
    factory = Factory()
    code, out = run(deps, opts(eval_file, max_calls=200, drop_rule_vs_stock=False), factory)
    assert code == 3 and factory.calls == [] and out["extra_calls_needed"] > 0, out
    assert out["sides"]["candidate"]["new"] == 3 * N


def test_max_calls_below_the_need_is_refused_before_any_call(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    run(deps, opts(eval_file, wait=False, max_calls=5))
    finish(deps)
    factory = Factory()
    code, out = run(deps, opts(eval_file, max_calls=5), factory)
    assert code == 3 and "72 new judge calls need --max-calls 73" in out["error"]
    assert factory.calls == [] and out["estimate"]["known"] is True


def test_traces_the_server_lacks_keep_the_gate_incomplete(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    """Every ``emit`` succeeds, but the server has all traces except one."""

    class OneLost(Sink):
        def on_server(self, trace_ids: dict[str, str]) -> set[str]:
            return set(sorted(trace_ids)[1:])

    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    code, res = run(deps, opts(eval_file, max_calls=200), sink=OneLost())
    assert code == 1 and res["status"] == "incomplete" and res["pass"] is None, res
    root = deps.settings.cxv_runs_dir / "eval-gate"
    traced = sum(len(json.loads(f.read_text())) for f in root.glob("judge-*/traced.json"))
    stored = {
        json.loads(line)["id"]
        for f in root.glob("judge-*/verdicts.jsonl")
        for line in f.read_text().splitlines()
    }
    assert traced == len(stored) - 1
    factory = Factory()
    code, res = run(deps, opts(eval_file, max_calls=200), factory)
    assert code != 1 and len(factory.calls) == 1, res  # only the lost one is judged again


def test_traces_a_failed_look_up_missed_are_found_by_the_next_run(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    """The look-ups of the first run find 5 traces; the next run may make one call and needs
    none: the server vouches for the rest."""

    class FirstPage(Sink):
        def on_server(self, trace_ids: dict[str, str]) -> set[str]:
            return set(sorted(trace_ids)[:5])

    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    sink = FirstPage()
    code, res = run(deps, opts(eval_file, max_calls=200), sink=sink)
    assert code == 1 and res["status"] == "incomplete", res
    healthy, factory = Sink(), Factory()
    healthy.server = sink.server
    code, res = run(deps, opts(eval_file, max_calls=1), factory, healthy)
    assert code == 0 and res["complete"] is True and factory.calls == [], res


def test_untraced_calls_keep_the_gate_incomplete(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker
) -> None:
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    code, res = run(deps, opts(eval_file, max_calls=200), sink=Sink(fail=True))
    assert code == 1 and res["status"] == "incomplete" and res["pass"] is None, res
    tags = tracker.client.get_run(res["mlflow_run_id"]).data.tags
    assert tags["cxv.l2.complete"] == "false" and tags["cxv.l2.pass"] == "not_evaluated"
    assert "cxv.failure" not in tags  # "none" only on a complete run
    root = deps.settings.cxv_runs_dir / "eval-gate"
    # the trace export failed on the first call: nothing was recorded as traced
    assert not any(json.loads(f.read_text()) for f in root.glob("judge-*/traced.json"))
    # the stored-but-untraced verdicts read as misses. Re-judging them would take the candidate
    # side past its ledger ceiling: refused before any call, with the exact count and the flag
    led = gate_l2.ledger(deps.settings.cxv_runs_dir)
    ceiling = gate_l2.side_ceiling(N)
    made = max(e["calls"] for e in json.loads(led.path.read_text()).values())
    need = made + 3 * N + 1 - ceiling  # every candidate item again, and room for one retry
    assert 0 < need <= ceiling
    factory = Factory()
    code, out = run(deps, opts(eval_file, max_calls=200), factory)
    assert code == 3 and out["extra_calls_needed"] == need and factory.calls == [], out
    assert out["flag"] == f"--extra-calls {need}" and f"--extra-calls {need}" in out["error"]
    assert out["sides"]["candidate"]["new"] == 3 * N
    code, out = run(deps, opts(eval_file, max_calls=200, extra_calls=need - 1), factory)
    assert code == 3 and out["extra_calls_needed"] == need and factory.calls == [], out
    tags = tracker.client.get_run(res["mlflow_run_id"]).data
    assert "cxv.l2.extra_calls" not in tags.tags and "extra_calls" not in tags.params
    # --extra-calls never bypasses --max-calls, which still caps the invocation
    code, out = run(deps, opts(eval_file, max_calls=need, extra_calls=need), factory)
    assert code == 3 and "--max-calls" in out["error"] and factory.calls == [], out
    # --extra-calls N (owner-approved) lets exactly N calls over the ceiling through
    factory, sink = Factory(), Sink()
    code, res = run(deps, opts(eval_file, max_calls=200, extra_calls=need), factory, sink)
    assert code == 0 and res["complete"] is True and res["pass"] is True, res
    assert len(factory.calls) == 2 * 3 * N and sink.n == len(factory.calls)
    cand_key = next(k for k in json.loads(led.path.read_text()) if CAND in k)
    assert led.made(cand_key) == ceiling + need - 1  # no retry was used
    for d in root.glob("judge-*"):  # every stored verdict is now recorded as traced
        ids = {json.loads(line)["id"] for line in (d / "verdicts.jsonl").read_text().splitlines()}
        assert ids == set(json.loads((d / "traced.json").read_text()))
    data = tracker.client.get_run(res["mlflow_run_id"]).data
    assert data.tags["cxv.failure"] == "none"
    assert data.tags["cxv.l2.extra_calls"] == str(need) and data.params["extra_calls"] == str(need)


def test_retryable_failures_are_incomplete_and_resume(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)

    def flaky(reply: str) -> Verdict | None:
        return Verdict("x", None, "rate_limited", retryable=True) if "reply 3." in reply else None

    code, res = run(deps, opts(eval_file, max_calls=200), Factory(cp=flaky))
    assert code == 1 and res["status"] == "incomplete" and res["n_paired"] == N - 1
    factory = Factory()
    code, res = run(deps, opts(eval_file, max_calls=200), factory)
    assert code == 0 and res["pass"] is True and len(factory.calls) == 2  # the two retried items


def test_judge_failures_below_min_pairs_fail_the_gate(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)

    def refuse(reply: str) -> Verdict | None:
        bad = any(f"reply {i}." in reply for i in (1, 2, 3))
        return Verdict("x", None, "refusal:none") if bad else None

    code, res = run(deps, opts(eval_file, max_calls=200), Factory(cp=refuse))
    assert code == 2 and res["pass"] is False and res["reasons"] == ["insufficient_pairs"]


@pytest.mark.parametrize("error", ["limit", "auth"])
def test_a_usage_limit_pauses_and_the_same_command_resumes(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker, error: str
) -> None:
    """Never a pass: the finished, traced verdicts are kept and the rest is judged by a re-run."""
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)

    def stop(reply: str) -> Verdict | None:
        if "reply 3." not in reply:
            return None
        if error == "auth":
            raise JudgeAuthError("claude is not logged in")
        raise JudgeLimitReached("usage limit", reset="3pm")

    first, sink = Factory(cp=stop), Sink()
    code, res = run(deps, opts(eval_file, max_calls=200), first, sink)
    if error == "auth":
        assert code == 3 and "logged in" in res["error"], res
        eval_run = eval_runs(tracker)[0].info.run_id
    else:
        assert code == 1 and res["status"] == "paused_usage_limit" and res["reset"] == "3pm", res
        assert res["pass"] is None and "re-run" in res["hint"]
        eval_run = res["mlflow_run_id"]
        assert tracker.get_run_tags(eval_run)["cxv.l2.status"] == "paused_usage_limit"
    tags = tracker.get_run_tags(eval_run)
    assert tags.get("cxv.l2.complete") != "true" and tags.get("cxv.l2.pass") != "true"
    assert 0 < sink.n < 6 * N
    second = Factory()
    code, res = run(deps, opts(eval_file, max_calls=200), second)
    assert code == 0 and res["pass"] is True and res["mlflow_run_id"] == eval_run, res
    assert sink.n + len(second.calls) == 6 * N  # nothing finished was asked twice


def test_no_judge_generates_replies_only_without_max_calls(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    code, out = run(deps, opts(eval_file, judge=False, wait=False))
    assert code == 0 and out["status"] == "submitted"
    finish(deps)
    factory = Factory()
    code, out = run(deps, opts(eval_file, judge=False), factory)
    assert code == 0 and out["status"] == "replies_ready" and factory.made == 0


def test_eval_runs_ignore_the_env_parent(
    deps: RunDeps,
    runs: dict[str, str],
    eval_file: Path,
    tracker: Tracker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stock report is top level and a gate's run is a child of the candidate's own training
    parent (train_run.json), whatever $CXV_PARENT_RUN_ID holds (here: the baseline's parent)."""
    monkeypatch.setenv("CXV_PARENT_RUN_ID", runs[REF])
    stock = opts(eval_file, candidate="base", baseline=None, base_of=CAND, max_calls=100)
    code, out = run(deps, dataclasses.replace(stock, wait=False))
    assert code == 0, out
    assert "mlflow.parentRunId" not in tracker.client.get_run(out["mlflow_run_id"]).data.tags
    code, out = run(deps, opts(eval_file, wait=False, max_calls=200))
    assert code == 0, out
    tags = tracker.client.get_run(out["mlflow_run_id"]).data.tags
    assert tags["mlflow.parentRunId"] == runs[CAND] != runs[REF]


def test_candidate_without_a_training_parent_is_refused(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker
) -> None:
    path = deps.settings.cxv_runs_dir / CAND / "train_run.json"
    state = json.loads(path.read_text())
    del state["parent_run_id"]
    path.write_text(json.dumps(state))
    code, out = run(deps, opts(eval_file, wait=False, max_calls=200))
    assert code == 3 and "no parent_run_id" in out["error"]
    assert eval_runs(tracker) == [] and jobs(deps) == []


def test_ledger_key_carries_the_judge_digest(
    deps: RunDeps, runs: dict[str, str], eval_file: Path, tracker: Tracker
) -> None:
    """Same judge: the side's cap holds across runs (an exhausted key fails the eval run).
    Another judge (model or rubric): a fresh allowance under its own key."""
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    assert run(deps, opts(eval_file, max_calls=200))[0] == 0
    led = gate_l2.ledger(deps.settings.cxv_runs_dir)
    keys = json.loads(led.path.read_text())
    assert len(keys) == 2 and all(" judge-" in k for k in keys)
    cand_key = next(k for k in keys if CAND in k)
    assert keys[cand_key]["calls"] == 3 * N
    # same judge, verdicts gone, allowance used up: refused before any call, no automatic raise
    ceiling = gate_l2.side_ceiling(N)
    led.add(cand_key, ceiling)
    root = deps.settings.cxv_runs_dir / "eval-gate"
    for store in root.glob("judge-*/verdicts.jsonl"):
        store.unlink()
    factory = Factory()
    code, out = run(deps, opts(eval_file, max_calls=200, drop_rule_vs_stock=False), factory)
    need = 3 * N + ceiling + 3 * N + 1 - ceiling  # made (3N + ceiling) + new (3N, 1 retry)
    assert code == 3 and out["extra_calls_needed"] == need and factory.calls == [], out
    assert need > ceiling and "owner decision" in out["error"]
    # checked before a new MLflow run (the changed rules start one): only the side at its ceiling
    assert out["mlflow_run_id"] is None and list(out["sides"]) == ["candidate"], out
    # another judge model: its own key, a fresh allowance; the old key keeps its count
    for state in root.glob("sample-*/l2-*.json"):
        state.unlink()  # the judge settings are pinned per gate run
    other = thresholds(judge={"backend": "claude_cli", "model": "claude-other"})
    factory = Factory()
    code, res = run(deps, opts(eval_file, max_calls=200), factory, l2=other)
    assert code == 0 and res["pass"] is True and len(factory.calls) == 2 * 3 * N, res
    keys2 = json.loads(led.path.read_text())
    assert len(keys2) == 4 and keys2[cand_key]["calls"] == 3 * N + gate_l2.side_ceiling(N)
    assert res["mlflow_run_id"]


def test_extra_calls_above_one_side_ceiling_is_refused(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    ceiling = gate_l2.side_ceiling(N)
    code, out = run(deps, opts(eval_file, max_calls=200, extra_calls=ceiling + 1))
    assert code == 3 and f"--extra-calls {ceiling + 1}" in out["error"], out
    assert run(deps, opts(eval_file, dry_run=True, extra_calls=ceiling))[0] == 0


def test_a_ledger_overrun_mid_run_fails_the_eval_run(
    deps: RunDeps,
    runs: dict[str, str],
    eval_file: Path,
    tracker: Tracker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls over the ceiling the pre-check did not foresee (judge retries): the eval run ends
    FAILED with the reason, exit 3, and the next run starts a new eval run."""
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    led = gate_l2.ledger(deps.settings.cxv_runs_dir)
    monkeypatch.setattr(gate_l2, "_ledger_overrun", lambda *a, **k: {})
    real = gate_l2.GateSide.ledger_key

    def key(self: gate_l2.GateSide, sample: gate_l2.Sample, judge: str) -> str:
        k = real(self, sample, judge)
        if led.made(k) == 0:
            led.add(k, gate_l2.side_ceiling(N))  # used up between the pre-check and the calls
        return k

    monkeypatch.setattr(gate_l2.GateSide, "ledger_key", key)
    factory = Factory()
    code, out = run(deps, opts(eval_file, max_calls=200), factory)
    assert code == 3 and "ledger ceiling" in out["error"] and factory.calls == [], out
    r = tracker.client.get_run(out["mlflow_run_id"])
    assert r.info.status == "FAILED" and r.data.tags["cxv.l2.status"] == "ledger_ceiling"
    assert (
        r.data.tags["cxv.l2.complete"] == "false" and "ledger ceiling" in r.data.tags["cxv.failure"]
    )
    # a re-run with the side still at its ceiling is refused before any MLflow run
    monkeypatch.undo()
    exp = tracker.experiment_id()
    before = len(tracker.client.search_runs([exp]))
    code, again = run(deps, opts(eval_file, max_calls=200), factory)
    assert code == 3 and again["mlflow_run_id"] is None and factory.calls == [], again
    assert again["extra_calls_needed"] == 3 * N + 1
    assert again["flag"] == f"--extra-calls {3 * N + 1}"
    assert len(tracker.client.search_runs([exp])) == before
    code, res = run(deps, opts(eval_file, max_calls=200, extra_calls=3 * N + 1), factory)
    assert code == 0 and res["pass"] is True and len(factory.calls) == 2 * 3 * N, res


def test_verdicts_without_a_gate_trace_are_rejudged_then_reused(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    """Stored verdicts the gate never traced (as cxv eval calibrate leaves them) are misses:
    re-judged and counted against the ledger ceiling; once traced they are hits."""
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    assert run(deps, opts(eval_file, max_calls=200))[0] == 0
    root = deps.settings.cxv_runs_dir / "eval-gate"
    for f in root.glob("judge-*/traced.json"):
        f.unlink()
    code, out = run(deps, opts(eval_file, dry_run=True))
    assert code == 0 and out["estimate"]["new_calls"] == 2 * 3 * N, out["estimate"]
    for state in root.glob("sample-*/l2-*.json"):
        state.unlink()  # a new gate run on the same stores
    need = 3 * N + 3 * N + 1 - gate_l2.side_ceiling(N)
    code, out = run(deps, opts(eval_file, max_calls=200))
    assert code == 3 and out["extra_calls_needed"] == need, out
    factory = Factory()
    code, res = run(deps, opts(eval_file, max_calls=200, extra_calls=need), factory)
    assert code == 0 and res["complete"] is True and len(factory.calls) == 2 * 3 * N, res
    code, out = run(deps, opts(eval_file, dry_run=True))
    assert out["estimate"]["new_calls"] == 0


def test_a_retryable_rejudge_of_an_untraced_row_stays_a_miss(
    deps: RunDeps, runs: dict[str, str], eval_file: Path
) -> None:
    """Rows the gate never traced (as calibrate leaves them) are re-judged; a re-judge that
    fails retryably (its failure traced, nothing stored) never makes the old row a hit."""
    run(deps, opts(eval_file, wait=False, max_calls=200))
    finish(deps)
    assert run(deps, opts(eval_file, max_calls=200))[0] == 0
    root = deps.settings.cxv_runs_dir / "eval-gate"
    for f in root.glob("judge-*/traced.json"):
        f.unlink()
    for state in root.glob("sample-*/l2-*.json"):
        state.unlink()

    def flaky(reply: str) -> Verdict | None:
        return Verdict("x", None, "rate_limited", retryable=True) if "reply 3." in reply else None

    extra = gate_l2.side_ceiling(N)
    code, res = run(deps, opts(eval_file, max_calls=200, extra_calls=extra), Factory(cp=flaky))
    assert code == 1 and res["status"] == "incomplete" and res["n_paired"] == N - 1, res
    code, out = run(deps, opts(eval_file, dry_run=True))
    assert out["estimate"]["new_calls"] == 2, out["estimate"]  # the two failed CP items
    factory = Factory()
    code, res = run(deps, opts(eval_file, max_calls=200, extra_calls=extra), factory)
    assert code == 0 and res["complete"] is True and len(factory.calls) == 2, res

"""``cxv eval calibrate-labels`` (task 4.3): AI labels, their source, independence and call cap.

No network and no ``claude``: the labellers are fakes.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.common.env import Settings
from cx_voice.common.judge import JudgeItem, JudgeSpec, JudgeStore, Verdict
from cx_voice.common.judge_cli import JudgeLimitReached
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import Tracker
from cx_voice.eval import calibrate, gate_l2, select, select_l2
from cx_voice.eval import calibrate_labels as cl
from cx_voice.ops.queue import JobQueue
from cx_voice.train.run import RunDeps

JUDGE = "claude-opus-5-5"
MODELS = ("claude-opus-4-8", "claude-sonnet-5")
REPO = Path(__file__).resolve().parents[2]
ROWS = 110  # 100 pairs and 10 repeats


@pytest.fixture
def deps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunDeps:
    monkeypatch.chdir(tmp_path)
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID"):
        monkeypatch.delenv(var, raising=False)

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("a test reached the real judge")

    monkeypatch.setattr(select_l2, "make_judge", boom)
    settings = Settings.model_validate(
        {
            "hf_token": "hf_secret_test",
            "hf_org": "acme",
            "mlflow_tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
            "cxv_cache_dir": tmp_path / "cache",
            "cxv_runs_dir": tmp_path / "runs",
            "cxv_judge_model": JUDGE,
        }
    )
    return RunDeps(
        settings=settings,
        hub=None,  # type: ignore[arg-type]
        tracker=Tracker(settings, artifact_location=str(tmp_path / "artifacts")),
        queue=JobQueue(settings.cxv_cache_dir),
        repo=REPO,
        data_config=REPO / "configs" / "data" / "b2b-support.yaml",
        base_name="qwen35-4b",
    )


def replies_dir(deps: RunDeps, run: str = "run-a", n: int = 130) -> Path:
    """A replies dir as ``eval select`` leaves it. Item 0 is identical to the gold."""
    out = deps.settings.cxv_runs_dir / "eval-select" / "sel-abc" / run
    out.mkdir(parents=True)
    items, replies = [], []
    for i in range(n):
        gold = f"Please raise the heap size to {i} MB and restart the node."
        ctx = [{"role": "user", "content": f"The server {i} runs out of memory."}]
        items.append({"id": f"jira:{i}#1", "reference": gold, "context": ctx})
        text = gold if i == 0 else f"{run} reply {i}"
        replies.append({"response": text, "messages": [*ctx, {"role": "assistant", "content": ""}]})
    (out / "items.json").write_text(json.dumps({"eval_file": "sel.jsonl", "items": items}))
    (out / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replies))
    (out / select.STATE_FILE).write_text(json.dumps({"run_id": run}))
    return out


class Labeller:
    """Picks the model reply; ``stop_after`` raises a usage limit after that many calls."""

    backend = "claude_cli"

    def __init__(
        self, spec: JudgeSpec, store: JudgeStore, log: list[tuple[str, str]], stop_after: int | None
    ) -> None:
        self.spec, self.store, self.log, self.stop_after = spec, store, log, stop_after
        self.observer: JudgeObserver | None = None

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for it in items:
            if self.stop_after is not None and len(self.log) >= self.stop_after:
                raise JudgeLimitReached("usage limit", reset="3pm")
            self.log.append((self.spec.model, it.user_text))
            a = it.user_text.split("<a>\n", 1)[1].split("\n</a>", 1)[0]
            winner = "A" if " reply " in a else "B"
            v = Verdict(it.custom_id, {"winner": winner, "reason": "r"}, backend=self.backend)
            self.store.put(it.content_sha, v)
            if self.observer is not None:
                self.observer.record(it, v, start_ns=0)
            out[it.custom_id] = v
        return out


class Factory:
    def __init__(self, stop_after: int | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.stop_after = stop_after

    def __call__(self, spec: JudgeSpec, store: JudgeStore) -> Any:
        assert store.root.parent.name == "calibration"
        return Labeller(spec, store, self.calls, self.stop_after)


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


def run(
    deps: RunDeps, *dirs: Path, factory: Factory | None = None, sink: Sink | None = None, **kw: Any
) -> tuple[int, dict[str, Any]]:
    @contextmanager
    def backend(run_id: str) -> Iterator[Any]:
        yield sink or Sink()

    kw.setdefault("label_models", MODELS)
    kw.setdefault("max_calls", 300)
    return cl.run_labels(
        deps,
        cl.LabelOptions(tuple(dirs), **kw),
        lambda _m: None,
        scorer_factory=factory or Factory(),
        backend=backend,
    )


def test_label_file_has_the_schema_the_source_and_swapped_repeats(deps: RunDeps) -> None:
    factory, sink = Factory(), Sink()
    code, out = run(deps, replies_dir(deps), factory=factory, sink=sink)
    assert code == 0, out
    assert len(factory.calls) == sink.n == out["calls"] == 2 * ROWS
    labels = calibrate.load_labels(Path(out["labels"]))
    assert labels.sha256 == out["labels_sha256"]
    assert labels.kind == "ai" and labels.sources == {
        "a1": f"ai:claude_cli:{MODELS[0]}",
        "a2": f"ai:claude_cli:{MODELS[1]}",
    }
    assert len(labels.primary) == 100 and len(labels.repeats) == 10
    assert all(len(p.labels) == 2 and p.judge_prompt_version == 2 for p in labels.pairs)
    assert all((p.reference_ref or "").startswith("human:") for p in labels.primary)
    assert not any(p.item_id == "jira:0#1" for p in labels.pairs)  # identical: never judged
    # every labeller picked the model reply, whatever slot it sat in
    assert {calibrate.label_value(x) for p in labels.pairs for x in p.labels} == {calibrate.CAND}
    assert {x.shown_a for p in labels.primary for x in p.labels} == {"candidate", "reference"}
    by_id = {p.pair_id: p for p in labels.pairs}
    for rep in labels.repeats:
        first = {x.annotator: x.shown_a for x in by_id[str(rep.repeat_of)].labels}
        assert all(first[x.annotator] != x.shown_a for x in rep.labels)
    data = deps.tracker.client.get_run(out["mlflow_run_id"]).data  # type: ignore[attr-defined]
    source = f"ai:claude_cli:{MODELS[0]},ai:claude_cli:{MODELS[1]}"
    assert data.tags["cxv.calibrate.label_source"] == data.params["label_source"] == source
    assert data.tags["cxv.calibrate.label_kind"] == "ai"
    # the same command again: every label is stored, the same file
    again = Factory()
    code, res = run(deps, *[Path(p) for p in [data.params["replies_dirs"]]], factory=again)
    assert code == 0 and again.calls == [] and res["labels_sha256"] == out["labels_sha256"]


def test_labellers_never_touch_a_judge_store(deps: RunDeps) -> None:
    """Blind: a judge store of the same pairs is neither read nor written."""
    runs = deps.settings.cxv_runs_dir
    path = replies_dir(deps)
    code, _ = run(deps, path)
    assert code == 0
    assert not list(runs.glob("eval-*/**/judge-*")) and not (runs / "eval-gate").exists()
    assert sorted(p.name.split("-")[0] for p in (runs / "calibration").glob("labeller-*")) == [
        "labeller",
        "labeller",
    ]


@pytest.mark.parametrize(
    ("models", "why"),
    [
        ((MODELS[0],), "at least 2 times"),
        ((MODELS[0], JUDGE), "is the judge model"),
        ((MODELS[0], JUDGE + "-20260301"), "is the judge model"),
        ((MODELS[0], JUDGE + "[1m]"), "is the judge model"),
        ((MODELS[0], "claude-opus-5.5"), "is the judge model"),
        ((MODELS[0], MODELS[0]), "different model"),
        (("opus", MODELS[1]), "not an alias"),
    ],
)
def test_labellers_must_be_independent(deps: RunDeps, models: tuple[str, ...], why: str) -> None:
    factory = Factory()
    code, out = run(deps, replies_dir(deps), factory=factory, label_models=models)
    assert code == 3 and why in out["error"] and factory.calls == [], out


def test_calls_need_a_cap_that_covers_them(deps: RunDeps) -> None:
    path, factory = replies_dir(deps), Factory()
    code, out = run(deps, path, factory=factory, max_calls=None)
    assert code == 3 and f"({2 * ROWS + 1} is enough)" in out["error"]
    code, out = run(deps, path, factory=factory, max_calls=2 * ROWS)
    assert code == 3 and f"--max-calls must be at least {2 * ROWS + 1}" in out["error"]
    code, out = run(deps, path, factory=factory, max_calls=None, dry_run=True)
    assert code == 0 and out["calls_without_stored_labels"] == 2 * ROWS
    assert factory.calls == []
    code, _ = run(deps, path, factory=factory, max_calls=2 * ROWS + 1)
    assert code == 0 and len(factory.calls) == 2 * ROWS


def test_too_few_pairs_are_refused(deps: RunDeps) -> None:
    code, out = run(deps, replies_dir(deps, n=60))
    assert code == 3 and "59 usable items" in out["error"]
    code, out = run(deps, replies_dir(deps, "run-b"), n=99)
    assert code == 3 and "at least 100" in out["error"]
    code, out = run(deps, deps.settings.cxv_runs_dir)
    assert code == 3 and "not a replies dir" in out["error"]


def test_a_usage_limit_pauses_and_the_same_command_resumes(deps: RunDeps) -> None:
    path, first = replies_dir(deps), Factory(stop_after=150)
    code, out = run(deps, path, factory=first)
    assert code == 1 and out["status"] == "paused_usage_limit" and out["reset"] == "3pm", out
    assert not list((deps.settings.cxv_runs_dir / "calibration").glob("*.jsonl"))
    second = Factory()
    code, out = run(deps, path, factory=second)
    assert code == 0 and len(first.calls) == 150 and len(second.calls) == 2 * ROWS - 150, out


def test_untraced_labels_write_no_file_and_are_asked_again(deps: RunDeps) -> None:
    path = replies_dir(deps)
    code, out = run(deps, path, sink=Sink(fail=True))
    assert code == 1 and out["status"] == "incomplete" and "labels" not in out, out
    assert not list((deps.settings.cxv_runs_dir / "calibration").glob("*.jsonl"))
    code, out = run(deps, path, factory=Factory(), max_calls=0)  # stored, but not proven traced
    assert code == 3 and "220 new calls" in out["error"], out
    factory = Factory()
    code, out = run(deps, path, factory=factory)
    assert code == 0 and len(factory.calls) == 2 * ROWS, out


def test_one_labeller_does_not_vouch_for_the_other(deps: RunDeps) -> None:
    """Two labellers that see a pair in the same slot order share its ``custom_id``: the trace of
    the first must not count for the second."""

    class SecondLost(Sink):
        def emit(self, name: str, **kw: Any) -> str:
            super().emit(name)
            return str(kw["inputs"]["model"])

        def on_server(self, trace_ids: dict[str, str]) -> set[str]:
            return {cid for cid, model in trace_ids.items() if model == MODELS[0]}

    code, out = run(deps, replies_dir(deps), sink=SecondLost())
    assert code == 1 and out["status"] == "incomplete", out
    assert f"{ROWS} labels" in out["error"]


def test_labels_whose_look_up_failed_are_found_by_the_next_run(deps: RunDeps) -> None:
    class Down(Sink):
        def on_server(self, trace_ids: dict[str, str]) -> set[str]:
            return set()

    path, sink = replies_dir(deps), Down()
    code, out = run(deps, path, sink=sink)
    assert code == 1 and out["status"] == "incomplete", out
    healthy, factory = Sink(), Factory()
    healthy.server = sink.server
    code, out = run(deps, path, sink=healthy, factory=factory, max_calls=0)
    assert code == 0 and factory.calls == [] and out["pairs"] == 100, out


def test_a_labeller_failing_on_a_third_of_the_pairs_writes_no_file(deps: RunDeps) -> None:
    """A fault of the labeller, not of the pairs: stop, and ask them all again after the reset."""
    path = replies_dir(deps, n=160)
    drafts = cl.draw([cl.load_pairs(path)], 150, 10, cl.DEFAULT_SEED)
    bad = {d.candidate for d in drafts[::3]}

    class Failing(Labeller):
        def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            hit = [it for it in items if any(c + "\n" in it.user_text for c in bad)]
            out = {}
            for it in hit if self.spec.model == MODELS[0] else []:
                self.log.append((self.spec.model, it.user_text))
                v = Verdict(it.custom_id, None, "wrong_model", retryable=True, backend=self.backend)
                if self.observer is not None:
                    self.observer.record(it, v, start_ns=0)
                out[it.custom_id] = v
            return out | super().run([it for it in items if it.custom_id not in out], mode=mode)

    class FailingFactory(Factory):
        def __call__(self, spec: JudgeSpec, store: JudgeStore) -> Any:
            return Failing(spec, store, self.calls, None)

    root = deps.settings.cxv_runs_dir / "calibration"
    statuses = []
    for _ in range(cl.MAX_FAILED_RUNS):
        code, out = run(deps, path, factory=FailingFactory(), n=150, max_calls=400)
        assert code == 1 and "labels" not in out, out
        statuses.append(out["status"])
    assert statuses == ["incomplete", "incomplete", "labeller_fault"]
    assert f"{len(bad)} of 150 pairs" in out["error"] and "2%" in out["error"]
    # still stopped, before any call, until the counters are reset
    factory = Factory()
    code, out = run(deps, path, factory=factory, n=150, max_calls=400)
    assert code == 1 and out["status"] == "labeller_fault" and factory.calls == [], out
    assert not list(root.glob("*.jsonl"))
    (counters,) = [p for p in root.glob(f"*/{cl.FAILURES_FILE}") if str(p) in out["error"]]
    counters.unlink()
    code, out = run(deps, path, factory=factory, n=150, max_calls=400)
    assert code == 0 and out["pairs"] == 150 and out["excluded"] == 0, out
    asked_again = sum((d.candidate in bad) for d in drafts)
    assert len(factory.calls) == asked_again


@pytest.mark.parametrize(("reason", "blocks"), [("wrong_model", False), ("timeout", True)])
def test_a_pair_another_model_always_answers_is_excluded_after_three_runs(
    deps: RunDeps, reason: str, blocks: bool
) -> None:
    path = replies_dir(deps)
    bad = cl.draw([cl.load_pairs(path)], 101, 10, cl.DEFAULT_SEED)[50]

    class Failing(Labeller):
        def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            out = {}
            for it in [it for it in items if bad.candidate + "\n" in it.user_text]:
                self.log.append((self.spec.model, it.user_text))
                v = Verdict(it.custom_id, None, reason, retryable=True, backend=self.backend)
                if self.observer is not None:
                    self.observer.record(it, v, start_ns=0)
                out[it.custom_id] = v
            return out | super().run([it for it in items if it.custom_id not in out], mode=mode)

    class FailingFactory(Factory):
        def __call__(self, spec: JudgeSpec, store: JudgeStore) -> Any:
            return Failing(spec, store, self.calls, None)

    for _ in range(cl.MAX_FAILED_RUNS - 1):
        code, out = run(deps, path, factory=FailingFactory(), n=101)
        assert code == 1 and out["status"] == "incomplete", out
    code, out = run(deps, path, factory=FailingFactory(), n=101)
    if blocks:  # an outage says nothing about the pair
        assert code == 1 and out["status"] == "incomplete", out
        return
    assert code == 0 and out["excluded_by_reason"] == {"wrong_model": 1}, out
    (row,) = calibrate.load_labels(Path(out["labels"])).excluded
    assert row.pair_id == bad.pair_id and row.reason == "wrong_model"
    after = FailingFactory()
    code, again = run(deps, path, factory=after, n=101)  # not asked again
    assert code == 0 and after.calls == [] and again["labels_sha256"] == out["labels_sha256"]


def test_refused_pairs_are_named_in_the_file(deps: RunDeps) -> None:
    """The first pair (it has a repeat) and one more are refused by a labeller."""
    path = replies_dir(deps)
    drafts = cl.draw([cl.load_pairs(path)], 102, 10, cl.DEFAULT_SEED)
    first, other = drafts[0], drafts[50]

    class Refusing(Labeller):
        def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            hit = [it for it in items if any(d.candidate in it.user_text for d in (first, other))]
            for it in hit:
                v = Verdict(it.custom_id, None, "refused", backend=self.backend)
                self.store.put(it.content_sha, v)
                if self.observer is not None:
                    self.observer.record(it, v, start_ns=0)
            return super().run([it for it in items if it not in hit], mode=mode)

    class RefusingFactory(Factory):
        def __call__(self, spec: JudgeSpec, store: JudgeStore) -> Any:
            return Refusing(spec, store, self.calls, None)

    code, out = run(deps, path, factory=RefusingFactory(), n=102)
    assert code == 0 and out["pairs"] == 100 and out["excluded"] == 3, out
    labels = calibrate.load_labels(Path(out["labels"]))
    assert len(labels.primary) == 100 and len(labels.repeats) == 9
    assert {x.pair_id for x in labels.excluded} == {
        first.pair_id, first.pair_id + "-r", other.pair_id
    }  # fmt: skip
    assert {x.reason for x in labels.excluded} == {"refused"}


def test_pairs_come_from_every_replies_dir_in_turn(deps: RunDeps) -> None:
    code, out = run(deps, replies_dir(deps), replies_dir(deps, "run-b"))
    assert code == 0, out
    labels = calibrate.load_labels(Path(out["labels"]))
    refs = [p.candidate_ref for p in labels.primary]
    assert refs.count("run:run-a") == refs.count("run:run-b") == 50
    assert len({p.item_id for p in labels.primary}) == 100  # one pair per item


def test_the_file_calibrates_the_judge(deps: RunDeps) -> None:
    """End to end: AI labels, stored judge verdicts, a report that says what it shows."""
    code, out = run(deps, replies_dir(deps))
    assert code == 0
    labels = calibrate.load_labels(Path(out["labels"]))
    spec = select_l2.build_spec(calibrate.gate_judge(deps.settings, REPO))
    root = calibrate.store_dir(deps.settings.cxv_runs_dir, spec)
    store = gate_l2.GateJudgeStore(root, spec, "claude_cli")
    for p in labels.primary:
        items = calibrate.judge_items(p)
        assert items is not None
        for order, it in items.items():
            winner = "A" if order == "ab" else "B"
            verdict = Verdict(it.custom_id, {"winner": winner, "reason": "r"}, backend="claude_cli")
            store.put(it.content_sha, verdict)
            store.save_traced([it.custom_id])
    code, res = calibrate.run_calibrate(
        deps.settings,
        calibrate.CalibrateOptions(labels.path),
        lambda _m: None,
        repo=REPO,
        tracker=deps.tracker,  # type: ignore[arg-type]
        resamples=20,
    )
    assert code == 0 and res["n_pairs"] == 100 and res["n_missing"] == 0, res
    assert "not agreement with people" in Path(res["summary"]).read_text()


def test_cli_wiring(deps: RunDeps, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_settings", lambda: deps.settings)
    monkeypatch.setattr(cli, "_train_deps", lambda _s: deps)
    args = ["eval", "calibrate-labels", "--replies-dir", str(replies_dir(deps))]
    for m in MODELS:
        args += ["--label-model", m]
    res = CliRunner().invoke(cli.app, [*args, "--dry-run"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout.strip().splitlines()[-1])["label_models"] == list(MODELS)
    res = CliRunner().invoke(cli.app, args)
    assert res.exit_code == 3 and "--max-calls" in json.loads(res.stdout)["error"]

"""Judge calibration, pairwise human-likeness (task 4.3; design B.3 items 1-10)."""

from __future__ import annotations

import json
import random
import re
import socket
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.cli import app
from cx_voice.common import judge_trace
from cx_voice.common.config import JudgeConfig
from cx_voice.common.env import Settings
from cx_voice.common.judge import JudgeError, JudgeItem, JudgeSpec, JudgeStore, Verdict
from cx_voice.common.judge_cli import JudgeLimitReached
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import FAST_FAIL_ENV, Tracker, TrackingServerError
from cx_voice.eval import calibrate as cal
from cx_voice.eval import gate, gate_l2, select_l2
from cx_voice.eval.select_l2 import Answer, PairResult

CTX = [{"role": "user", "content": "my scan <is> stuck & slow"}]
MODEL = "claude-opus-5-5"
REPO = Path(__file__).resolve().parents[2]
AI = {"a1": "ai:claude_cli:claude-opus-4-8", "a2": "ai:claude_cli:claude-sonnet-5"}


# --- fixtures and helpers -------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    for var in ("CXV_ENV_FILE", "CXV_PARENT_RUN_ID", "MLFLOW_RUN_ID"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings.model_validate(
        {
            "hf_token": "hf_secret_test",
            "hf_org": "acme",
            "mlflow_tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
            "cxv_cache_dir": tmp_path / "cache",
            "cxv_runs_dir": tmp_path / "runs",
            "cxv_judge_model": MODEL,
        }
    )


@pytest.fixture
def tracker(settings: Settings, tmp_path: Path) -> Tracker:
    return Tracker(settings, artifact_location=str(tmp_path / "artifacts"))


def spec() -> JudgeSpec:
    return select_l2.build_spec(JudgeConfig(backend="claude_cli", model=MODEL))


def lab(annotator: str, shown_a: str, answer: str, **kw: Any) -> dict[str, Any]:
    return {
        "annotator": annotator, "source": "human", "shown_a": shown_a, "answer": answer, **kw,
    }  # fmt: skip


def ai_made(rows: Sequence[dict[str, Any]]) -> None:
    """Make every label an AI one, one model per annotator."""
    for r in rows:
        for x in r["labels"]:
            x["source"] = AI[x["annotator"]]


def pair(
    pair_id: str,
    labels: Sequence[dict[str, Any]],
    *,
    item: str | None = None,
    cand: str | None = None,
    ref: str = "human gold &amp; reply",
    version: int = 2,
    repeat_of: str | None = None,
    **kw: Any,
) -> dict[str, Any]:
    return {
        "task": "pairwise",
        "pair_id": pair_id,
        "item_id": item or f"jira:{pair_id}#1",
        "set": "sel-test",
        "context": CTX,
        "candidate": cand or f"CAND reply for {pair_id}",
        "reference": ref,
        "candidate_ref": "run:x@greedy",
        "reference_ref": "human:data/test.jsonl@gold-v1",
        "judge_prompt_version": version,
        "repeat_of": repeat_of,
        "labels": list(labels),
        **kw,
    }


def score_row(score_id: str = "s1") -> dict[str, Any]:
    return {
        "task": "score",
        "score_id": score_id,
        "item_id": "jira:9#1",
        "context": CTX,
        "reference": "gold",
        "reply": "reply",
        "reply_ref": "base:Qwen/Qwen3.5-4B@851bf6e8",
        "labels": [
            {"annotator": "a1", "source": "human", "correctness": 4, "policy": 5, "violations": []},
            {
                "annotator": "a2",
                "source": "human",
                "correctness": 3,
                "policy": 3,
                "violations": ["channel_move"],
            },
        ],
    }


def write(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def three(answer_in_frame: Sequence[str]) -> list[dict[str, Any]]:
    """Labels of a1..a3 given their frame answers (cand / ref / tie), alternating slot orders."""
    out = []
    for i, frame in enumerate(answer_in_frame):
        shown = "candidate" if i % 2 == 0 else "reference"
        if frame == "tie":
            answer = "TIE"
        else:
            answer = "A" if (frame == "cand") == (shown == "candidate") else "B"
        out.append(lab(f"a{i + 1}", shown, answer))
    return out


def put(
    store: JudgeStore,
    row: dict[str, Any],
    ab: str | None,
    ba: str | None,
    backend: str = "claude_cli",
) -> None:
    """Store the judge's slot answers for both orders (``None``: a stored refusal), recorded as
    traced when the store keeps that record."""
    items = cal.judge_items(cal.PairRow.model_validate(row))
    assert items is not None
    for order, winner in (("ab", ab), ("ba", ba)):
        it = items[order]  # type: ignore[index]
        payload = {"winner": winner, "reason": "r"} if winner else None
        store.put(
            it.content_sha,
            Verdict(it.custom_id, payload, None if winner else "refusal:x", backend=backend),
        )
        if isinstance(store, gate_l2.GateJudgeStore):
            store.save_traced([it.custom_id])


class RaisingScorer:
    """Any call is a failure of the zero-cost path."""

    store = None
    observer: JudgeObserver | None = None

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        raise AssertionError("the judge was called")


class CliScorer:
    """CLI-like fake: persists to its store, records every call; picks the CAND reply."""

    backend = "claude_cli"

    def __init__(self, store: JudgeStore, perfect_answers: bool = False) -> None:
        self.store, self.calls = store, 0
        self.perfect_answers = perfect_answers  # agree with the labels of ``perfect``
        self.observer: JudgeObserver | None = None
        self.spec = spec()

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for it in items:
            if (hit := self.store.get(it)) is not None:
                out[it.custom_id] = hit
                continue
            self.calls += 1
            a = re.search(r"<a>\n(.*)\n</a>", it.user_text, re.S)
            assert a
            winner = "A" if "CAND" in a.group(1) else "B"
            if self.perfect_answers:
                n = re.search(r"CAND reply for p(\d+)", it.user_text)
                assert n
                if int(n.group(1)) % 2 == 0:
                    winner = "B" if winner == "A" else "A"
            v = Verdict(it.custom_id, {"winner": winner, "reason": "r"}, backend=self.backend)
            self.store.put(it.content_sha, v)
            if self.observer is not None:
                self.observer.record(it, v, start_ns=0)
            out[it.custom_id] = v
        return out


class Sink:
    def __init__(self) -> None:
        self.n = 0
        self.runs: list[str] = []
        self.server: set[str] = set()

    def emit(self, name: str, **kw: object) -> str:
        self.n += 1
        self.server.add(tid := uuid.uuid4().hex)
        return tid

    def on_server(self, trace_ids: dict[str, str]) -> set[str]:
        return {cid for cid, tid in trace_ids.items() if tid in self.server}


def backend_of(sink: Sink) -> Any:
    @contextmanager
    def backend(run_id: str) -> Iterator[Sink]:
        sink.runs.append(run_id)
        yield sink

    return backend


def run(
    settings: Settings,
    tracker: Tracker,
    labels: Path,
    *,
    scorer: Any = None,
    sink: Sink | None = None,
    resamples: int = 200,
    **kw: Any,
) -> tuple[int, dict[str, Any]]:
    opts = cal.CalibrateOptions(labels, **kw)
    judge = scorer or RaisingScorer()

    def factory(_spec: JudgeSpec, store: JudgeStore) -> Any:
        judge.store = store  # calls always go to the run's own store
        return judge

    return cal.run_calibrate(
        settings, opts, lambda _m: None, repo=REPO, tracker=tracker,
        scorer_factory=factory, trace_backend=backend_of(sink or Sink()),
        resamples=resamples,
    )  # fmt: skip


def report_of(out: dict[str, Any]) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(out["report"]).read_text())
    return data


# A small agreeing set: 6 pairs, 3 annotators, the judge agrees with the consensus on 5.
FRAMES = [
    (["cand", "cand", "ref"], ("A", "B")),  # consensus cand, judge win
    (["ref", "ref", "ref"], ("B", "A")),  # ref, loss
    (["ref", "ref", "tie"], ("B", "A")),  # ref, loss
    (["tie", "cand", "ref"], ("A", "A")),  # tie (all differ), judge disagree -> tie
    (["cand", "cand", "cand"], ("A", "B")),  # cand, win
    (["ref", "cand", "ref"], ("TIE", "A")),  # ref, judge_tie -> tie (the one disagreement)
]


def agreeing(tmp_path: Path, store: JudgeStore | None = None) -> tuple[Path, list[dict[str, Any]]]:
    rows = [pair(f"p{i}", three(h)) for i, (h, _) in enumerate(FRAMES)]
    if store is not None:
        for r, (_, (ab, ba)) in zip(rows, FRAMES, strict=True):
            put(store, r, ab, ba)
    return write(tmp_path / "labels.jsonl", rows), rows


def own_store(settings: Settings) -> gate_l2.GateJudgeStore:
    path = cal.store_dir(settings.cxv_runs_dir, spec())
    return gate_l2.GateJudgeStore(path, spec(), "claude_cli")


# --- 1. kappa and alpha --------------------------------------------------------------------


def test_kappa_hand_computed_and_degenerate() -> None:
    x, y = [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.5, 0.0]
    # marginals x: ref .5, cand .5; y: ref .5, tie .25, cand .25
    assert cal.cohen_kappa(x, y, "linear") == pytest.approx((0.875 - 0.5) / 0.5)  # 0.75
    assert cal.cohen_kappa(x, y, "none") == pytest.approx((0.75 - 0.375) / 0.625)  # 0.6
    assert cal.cohen_kappa(x, y, "quadratic") == pytest.approx(6 / 7)
    assert cal.cohen_kappa(x, x) == pytest.approx(1.0)
    assert cal.cohen_kappa([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) is None  # one category
    assert cal.cohen_kappa([], []) is None
    assert cal.kappa_from_table([[0, 0], [0, 0]]) is None
    rng = random.Random(7)
    a = [rng.choice(cal.FRAME) for _ in range(4000)]
    b = [rng.choice(cal.FRAME) for _ in range(4000)]
    for w in ("none", "linear", "quadratic"):
        k = cal.cohen_kappa(a, b, w)  # type: ignore[arg-type]
        assert k is not None and abs(k) < 0.05


def test_krippendorff_alpha_hand_computed_reference_and_degenerate() -> None:
    # 8 pairable values; Do = 2/8, De = 24/56 -> alpha = 1 - 0.25 / (24/56) = 5/12
    assert cal.krippendorff_alpha([[0, 0], [1, 1], [0, 1], [0.5, 0.5]]) == pytest.approx(5 / 12)
    n = None  # Krippendorff (2011) reliability data, 4 coders, missing values: interval 0.849
    a = [1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n]
    b = [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3]
    c = [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n]
    d = [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]
    alpha = cal.krippendorff_alpha(list(zip(a, b, c, d, strict=True)))
    assert alpha == pytest.approx(0.849, abs=5e-4)
    assert cal.krippendorff_alpha([[1, 1], [0, 0, 0], [0.5, 0.5]]) == pytest.approx(1.0)
    assert cal.krippendorff_alpha([[1, 1], [1, 1]]) is None  # one value: no disagreement expected
    assert cal.krippendorff_alpha([[1], [0, None]]) is None  # nothing pairable
    assert cal.krippendorff_alpha([]) is None


# --- 2. consensus ---------------------------------------------------------------------------


def test_majority_else_tie() -> None:
    assert cal.consensus([1.0, 1.0, 0.0]) == 1.0
    assert cal.consensus([0.0, 0.5, 0.0]) == 0.0
    assert cal.consensus([1.0, 0.5, 0.0]) == 0.5  # all three differ
    assert cal.consensus([1.0, 1.0]) == 1.0
    assert cal.consensus([1.0, 0.0]) == 0.5  # two that disagree
    assert cal.consensus([0.0]) == 0.0
    with pytest.raises(ValueError):
        cal.consensus([])


# --- 3. slot -> frame mapping ----------------------------------------------------------------


def test_human_slot_to_frame() -> None:
    v = cal.label_value
    assert v(cal.PairLabel(**lab("a1", "candidate", "A"))) == cal.CAND
    assert v(cal.PairLabel(**lab("a1", "reference", "B"))) == cal.CAND
    assert v(cal.PairLabel(**lab("a1", "candidate", "B"))) == cal.REF
    assert v(cal.PairLabel(**lab("a1", "reference", "A"))) == cal.REF
    assert v(cal.PairLabel(**lab("a1", "reference", "TIE"))) == cal.TIE


def test_judge_slot_to_frame() -> None:
    r = PairResult("i", Answer("A"), Answer("A"))  # ab: cand in A picked; ba: ref in A picked
    assert cal.judge_order_value(r, "ab") == cal.CAND
    assert cal.judge_order_value(r, "ba") == cal.REF
    assert cal.judge_order_value(PairResult("i", Answer(reason="x"), Answer("B")), "ab") is None


def test_swapped_slot_orders_give_identical_frame_labels(
    settings: Settings, tmp_path: Path
) -> None:
    """The same judgements written in the other slot order give the same analysis."""
    store = own_store(settings)
    rows = [pair(f"p{i}", three(h)) for i, (h, _) in enumerate(FRAMES)]
    for r, (_, (ab, ba)) in zip(rows, FRAMES, strict=True):
        put(store, r, ab, ba)
    swapped = json.loads(json.dumps(rows))
    for r in swapped:
        for label in r["labels"]:
            label["shown_a"] = "reference" if label["shown_a"] == "candidate" else "candidate"
            label["answer"] = {"A": "B", "B": "A", "TIE": "TIE"}[label["answer"]]
    a = cal.load_labels(write(tmp_path / "a.jsonl", rows))
    b = cal.load_labels(write(tmp_path / "b.jsonl", swapped))
    for la, lb in zip(a.primary, b.primary, strict=True):
        assert [cal.label_value(x) for x in la.labels] == [cal.label_value(x) for x in lb.labels]
    read = cal.read_verdicts(a.primary, store)
    ra = cal.analyse(a, read.results, seed="s", resamples=50)
    rb = cal.analyse(b, read.results, seed="s", resamples=50)
    assert ra["judge_vs_labels"]["kappa_w"] == rb["judge_vs_labels"]["kappa_w"]
    assert ra["judge_vs_labels"]["confusion"] == rb["judge_vs_labels"]["confusion"]


# --- 4. combined judge outcome = PairResult.kind -----------------------------------------------


@pytest.mark.parametrize(
    ("ab", "ba", "identical", "kind", "value"),
    [
        ("A", "B", False, "win", 1.0),
        ("B", "A", False, "loss", 0.0),
        ("TIE", "B", False, "judge_tie", 0.5),
        ("A", "A", False, "disagree", 0.5),
        (None, None, True, "identical", 0.5),
        ("A", None, False, "failed", None),
    ],
)
def test_combined_outcome_is_pair_result_kind(
    ab: str | None, ba: str | None, identical: bool, kind: str, value: float | None
) -> None:
    r = PairResult(
        "i",
        Answer(ab) if ab else Answer(reason="x"),
        Answer(ba) if ba else Answer(reason="x"),
        identical=identical,
    )
    assert r.kind == kind
    assert cal.judge_outcome(r) == value
    if value is not None:
        assert cal.judge_outcome(r) == r.outcome()


# --- 5. bootstrap ----------------------------------------------------------------------------


def test_item_bootstrap_is_deterministic_and_resamples_items() -> None:
    seen: list[Sequence[int]] = []

    def stat(idx: Sequence[int]) -> dict[str, float | None]:
        seen.append(idx)
        mean = sum(idx) / len(idx)
        return {"mean": mean, "odd": None if mean > 2.0 else mean}

    a = cal.item_bootstrap(5, stat, seed="calibrate|abc", resamples=300)
    assert all(len(i) == 5 and set(i) <= set(range(5)) for i in seen)  # items, not labels
    assert a == cal.item_bootstrap(5, stat, seed="calibrate|abc", resamples=300)
    assert a != cal.item_bootstrap(5, stat, seed="calibrate|xyz", resamples=300)
    assert a["odd"]["undefined"] > 0 and a["mean"]["undefined"] == 0
    assert cal.item_bootstrap(0, stat, seed="s") == {}


def test_analysis_bootstrap_moves_all_labels_of_an_item_together(tmp_path: Path) -> None:
    """Every annotator agrees on every item, so any item resample keeps alpha at 1: a
    label-level resample would mix labels across items and break it."""
    rows = [
        pair(f"p{i}", three([f] * 3))
        for i, f in enumerate(["cand", "ref", "tie", "ref", "cand", "ref"])
    ]
    labels = cal.load_labels(write(tmp_path / "l.jsonl", rows))
    results = {r.pair_id: PairResult(r.item_id, Answer("A"), Answer("B")) for r in labels.primary}
    out = cal.analyse(labels, results, seed="s", resamples=300)
    lo, hi = out["label_agreement"]["alpha_ci95"]
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    assert out["label_agreement"]["alpha_undefined_resamples"] >= 0


# --- 6. sign test ----------------------------------------------------------------------------


def test_sign_test_values_from_the_calibration_report() -> None:
    p1 = select_l2.sign_test_p(94, 24)
    p2 = select_l2.sign_test_p(17, 1)
    assert p1 is not None and 5e-11 < p1 < 7e-11
    assert p2 == pytest.approx(1.45e-4, rel=0.01)


def test_position_stats_on_labelled_pairs() -> None:
    results = [
        PairResult("1", Answer("A"), Answer("A")),  # both A: flip (cand vs ref), hard flip
        PairResult("2", Answer("A"), Answer("A")),
        PairResult("3", Answer("A"), Answer("B")),  # win
        PairResult("4", Answer("B"), Answer("B")),  # both B
        PairResult("5", Answer("TIE"), Answer("A")),  # soft flip
        PairResult("6", Answer(reason="x"), Answer("A")),  # failed: excluded
        PairResult("7", Answer(), Answer(), identical=True),  # excluded
    ]
    p = cal.position_stats(results)
    assert p["n"] == 5 and p["flips"] == 4 and p["hard_flips"] == 3
    assert (p["both_a"], p["both_b"]) == (2, 1)
    assert p["sign_test_p"] == select_l2.sign_test_p(2, 1)
    assert p["a_share"] == pytest.approx(6 / 9)
    assert any("A-share" in w for w in p["warnings"]) and any("flip" in w for w in p["warnings"])


# --- 7. zero cost ----------------------------------------------------------------------------


def test_zero_cost_full_store_makes_no_call_and_writes_the_contract(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CXV_PARENT_RUN_ID", "should-not-nest")
    store = own_store(settings)
    labels, _ = agreeing(tmp_path, store)
    with labels.open("a") as fh:
        fh.write(json.dumps(score_row()) + "\n")
    code, out = run(settings, tracker, labels)
    assert code == 0, out
    rep = report_of(out)
    assert rep["format"] == "cx-voice/calibrate/v2" and rep["status"] == "finished"
    assert rep["n_pairs"] == 6 and rep["n_missing"] == 0 and rep["usage"] is None
    assert rep["judge"]["backends"] == {"claude_cli": 12}
    assert rep["judge"]["backend"] == "claude_cli"
    assert rep["judge"]["hl_system_sha256"] == select_l2.system_sha256()
    assert rep["judge"]["model"] == MODEL and rep["judge"]["prompt_version"] == "2"
    assert rep["score"] == {"status": "deferred", "rows": 1, "reason": rep["score"]["reason"]}
    jv = rep["judge_vs_labels"]
    assert jv["raw_agreement"] == pytest.approx(5 / 6)
    assert jv["confusion"]["matrix"] == [[2, 0, 0], [1, 1, 0], [0, 0, 2]]
    want = cal.cohen_kappa([1, 0, 0, 0.5, 1, 0.5], [1, 0, 0, 0.5, 1, 0])
    assert jv["kappa_w"] == pytest.approx(want)
    assert rep["pass"] is False  # 6 pairs < MIN_CALIBRATION_PAIRS, whatever kappa says
    assert any("6 judged pairs < 100" in r for r in rep["fail_reasons"])
    assert any("no missing verdict" in r for r in rep["pass_reasons"])
    for key in ("label_agreement", "judge_vs_labels", "position"):
        assert key in rep
    json.dumps(rep, allow_nan=False)  # no NaN anywhere

    run_ = tracker.client.get_run(out["mlflow_run_id"])
    tags = run_.data.tags
    assert tags["cxv.kind"] == "eval" and tags["cxv.eval"] == "calibrate"
    assert tags["cxv.calibrate.pass"] == str(rep["pass"]).lower()
    assert tags["cxv.calibrate.scope"] == "pairwise"
    assert tags["cxv.judge.backend"] == "claude_cli" and tags["cxv.judge.model"] == MODEL
    assert tags["cxv.judge.hl_system_sha256"] == select_l2.system_sha256()
    assert tags["cxv.judge.prompt_version"] == "2"
    assert tags["cxv.labels_sha256"] == rep["labels"]["sha256"]
    assert tags["mlflow.runName"] == f"calibrate-{rep['labels']['sha256'][:8]}"
    assert "mlflow.parentRunId" not in tags  # top-level even with CXV_PARENT_RUN_ID set
    assert run_.info.status == "FINISHED"
    logged = tracker.load_json_artifact(out["mlflow_run_id"], "calibrate/report.json")
    assert logged["pass"] == rep["pass"] and logged["format"] == cal.FORMAT
    assert Path(out["summary"]).read_text().startswith("# Judge calibration")
    assert run_.data.metrics["calibrate.n_pairs"] == 6.0


def test_sha_mismatched_verdict_is_a_miss(settings: Settings, tmp_path: Path) -> None:
    store = own_store(settings)
    row = pair("p0", three(["cand", "cand", "cand"]))
    items = cal.judge_items(cal.PairRow.model_validate(row))
    assert items is not None
    for it in items.values():  # same custom_id, verdict given to other text
        store.put(
            "0" * 16, Verdict(it.custom_id, {"winner": "A", "reason": "r"}, backend="claude_cli")
        )
    read = cal.read_verdicts([cal.PairRow.model_validate(row)], store)
    assert read.results["p0"].failed and read.missing == {"not_stored": 2}
    assert not read.backends


def test_missing_verdicts_are_reported_never_judged(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    store = own_store(settings)
    labels, rows = agreeing(tmp_path)
    put(store, rows[0], "A", "B")
    put(store, rows[1], None, "A")  # a stored refusal: permanent, missing
    code, out = run(settings, tracker, labels)  # RaisingScorer: any call fails the test
    assert code == 0, out
    rep = report_of(out)
    assert rep["n_pairs"] == 1 and rep["n_missing"] == 5
    assert rep["missing_by_reason"] == {"not_stored": 8, "refusal": 1}
    assert rep["pass"] is False and rep["judge_vs_labels"]["kappa_w"] is None  # one item: undefined
    json.dumps(rep, allow_nan=False)


def test_absent_default_store_reports_all_missing(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    labels, _ = agreeing(tmp_path)
    code, out = run(settings, tracker, labels)
    assert code == 0, out
    rep = report_of(out)
    assert rep["n_pairs"] == 0 and rep["n_missing"] == 6 and rep["judge"]["backend"] == "none"
    assert rep["pass"] is False and any("does not exist" in n for n in rep["notes"])
    assert not list(settings.cxv_runs_dir.glob("**/judge-*"))  # read-only: nothing created


def test_explicit_missing_store_or_other_spec_is_refused(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    labels, _ = agreeing(tmp_path)
    code, out = run(settings, tracker, labels, store=tmp_path / "nope")
    assert code == 3 and "does not exist" in out["error"]
    other = select_l2.build_spec(JudgeConfig(backend="claude_cli", model="other-model"))
    JudgeStore(tmp_path / "other", other)
    code, out = run(settings, tracker, labels, store=tmp_path / "other")
    assert code == 3 and "different model" in out["error"]


# --- 8. backends -----------------------------------------------------------------------------


def test_a_gate_store_calibrates_at_no_cost_with_its_own_trace_record(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    path = gate_l2.store_dir(settings.cxv_runs_dir, spec())
    labels, _ = agreeing(tmp_path, gate_l2.GateJudgeStore(path, spec(), "claude_cli"))
    code, out = run(settings, tracker, labels, store=path)
    assert code == 0 and out["n_missing"] == 0, out
    assert report_of(out)["judge"]["backends"] == {"claude_cli": 12}


def test_an_eval_select_store_cannot_prove_its_traces(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    """100 perfect pairs in a store with no trace record: not complete, no pass, and it says so."""
    path = select_l2.store_dir(settings.cxv_runs_dir, spec())
    labels = perfect(100, tmp_path, JudgeStore(path, spec()))
    code, out = run(settings, tracker, labels, store=path)
    assert code == 1 and out["status"] == "incomplete" and out["pass"] is False, out
    rep = report_of(out)
    assert rep["n_untraced"] == 200 and rep["missing_by_reason"] == {"untraced": 200}
    assert any("no record of a trace" in r for r in rep["fail_reasons"])
    assert "without --store" in Path(out["summary"]).read_text()
    assert refused_by_gate(tracker, out)
    assert not (path / gate_l2.TRACED_FILE).exists()  # read-only


@pytest.mark.parametrize("select_store", [False, True])
def test_a_verdict_of_another_backend_is_refused(
    settings: Settings, tracker: Tracker, tmp_path: Path, select_store: bool
) -> None:
    root = select_l2.store_dir if select_store else cal.store_dir
    path = root(settings.cxv_runs_dir, spec())
    labels, rows = agreeing(tmp_path)
    put(JudgeStore(path, spec()), rows[3], "A", "A", backend="anthropic")
    code, out = run(settings, tracker, labels, store=path if select_store else None)
    assert code == 3 and "another backend" in out["error"], out


def test_calls_go_only_to_the_calibration_store(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    labels, _ = agreeing(tmp_path)
    other = tmp_path / "elsewhere"
    JudgeStore(other, spec())
    code, out = run(settings, tracker, labels, store=other, allow_judge_calls=5)
    assert code == 3 and "calibration store" in out["error"]


# --- label source ------------------------------------------------------------------------------


def two(rows: Sequence[dict[str, Any]]) -> None:
    for r in rows:
        r["labels"] = r["labels"][:2]


def test_ai_labels_are_named_everywhere_and_never_called_human(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    store = own_store(settings)
    _, rows = agreeing(tmp_path, store)
    two(rows)
    ai_made(rows)
    code, out = run(settings, tracker, write(tmp_path / "ai.jsonl", rows))
    assert code == 0, out
    rep = report_of(out)
    source = ",".join(sorted(AI.values()))
    assert rep["labels"]["kind"] == "ai" and rep["labels"]["sources"] == AI
    assert rep["labels"]["meaning"] == cal.AI_MEANING and out["label_source"] == source
    assert any("not agreement with people" in n for n in rep["notes"])
    data = tracker.client.get_run(out["mlflow_run_id"]).data
    assert data.tags["cxv.calibrate.label_kind"] == "ai"
    assert data.tags["cxv.calibrate.label_source"] == data.params["label_source"] == source
    assert not any("human" in k for k in data.metrics)
    summary = Path(out["summary"]).read_text()
    assert "## Judge-label agreement (AI labels)" in summary
    assert AI["a1"] in summary and "not agreement with people" in summary
    assert "judge-human" not in summary.lower() and "human labels" not in summary


def test_human_labels_are_still_accepted(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    labels, _ = agreeing(tmp_path, own_store(settings))
    code, out = run(settings, tracker, labels)
    assert code == 0 and out["label_source"] == "human"
    rep = report_of(out)
    assert rep["labels"]["kind"] == "human" and rep["labels"]["meaning"] is None
    assert "## Judge-human agreement (human labels)" in Path(out["summary"]).read_text()


@pytest.mark.parametrize(
    ("sources", "why"),
    [
        (("ai:claude_cli:claude-opus-5-5", "human"), "judge would agree with itself"),
        (("human", "ai:claude_cli:claude-opus-5-5-20260301"), "judge would agree with itself"),
        (("ai:claude_cli:claude-opus-5-5[1m]", "human"), "judge would agree with itself"),
        (("ai:claude_cli:claude-opus-5.5", "human"), "judge would agree with itself"),
        (("ai:claude_cli:claude-sonnet-5", "ai:claude_cli:claude-sonnet-5[1m]"), "the same model"),
        (("ai:claude_cli:opus", "human"), "not an alias"),
        (("ai:claude_cli:claude-opus-latest", "human"), "not an alias"),
        (("claude", "human"), "source"),
        ((None, "human"), "source"),
    ],
)
def test_label_sources_that_are_refused(
    settings: Settings, tracker: Tracker, tmp_path: Path, sources: tuple[Any, Any], why: str
) -> None:
    _, rows = agreeing(tmp_path, own_store(settings))
    two(rows)
    for r in rows:
        for x, s in zip(r["labels"], sources, strict=True):
            x["source"] = s
            if s is None:
                del x["source"]
    code, out = run(settings, tracker, write(tmp_path / "bad.jsonl", rows))
    assert code == 3 and why in out["error"], out


def test_one_source_per_annotator(tmp_path: Path) -> None:
    _, rows = agreeing(tmp_path)
    rows[2]["labels"][0]["source"] = AI["a1"]
    with pytest.raises(cal.LabelError, match="two label sources"):
        cal.load_labels(write(tmp_path / "mixed.jsonl", rows))


# --- judge calls -------------------------------------------------------------------------------


def test_allowed_calls_are_capped_traced_and_ledgered(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    store = own_store(settings)
    labels, rows = agreeing(tmp_path)
    put(store, rows[0], "A", "B")  # 10 orders missing
    scorer, sink = CliScorer(store), Sink()
    code, out = run(settings, tracker, labels, scorer=scorer, sink=sink, allow_judge_calls=5)
    assert code == 1 and out["status"] == "incomplete", out  # stopped at the ceiling
    rep = report_of(out)
    assert rep["usage"]["stopped_at_ceiling"] == 6 and rep["pass"] is False
    assert any("ceiling" in r for r in rep["fail_reasons"])
    tags = tracker.get_run_tags(out["mlflow_run_id"])
    assert tags["cxv.calibrate.complete"] == "false" and tags["cxv.calibrate.pass"] == "false"
    assert scorer.calls == 4 and sink.n == 4 and sink.runs == [out["mlflow_run_id"]]
    assert rep["usage"]["calls"] == 4 and rep["usage"]["traced"] == 4
    assert rep["n_pairs"] == 3 and rep["n_missing"] == 3
    ledger = json.loads((settings.cxv_runs_dir / "calibration" / "calls.json").read_text())
    assert list(ledger.values())[0]["calls"] == 4
    for other in ("eval-select", "eval-gate"):
        assert not (settings.cxv_runs_dir / other).exists()
    code, out = run(settings, tracker, labels, scorer=scorer, sink=sink, allow_judge_calls=100)
    assert code == 0 and scorer.calls == 10  # stored verdicts are reused, only the rest is called
    assert report_of(out)["n_missing"] == 0 and report_of(out)["judge"]["backend"] == "claude_cli"


class Lossy(Sink):
    """Accepts ``good`` traces, then every export fails (the observer stops tracing)."""

    def __init__(self, good: int = 0) -> None:
        super().__init__()
        self.good = good

    def emit(self, name: str, **kw: object) -> str:
        if self.n >= self.good:
            raise RuntimeError("export failed")
        return super().emit(name, **kw)


def refused_by_gate(tracker: Tracker, out: dict[str, Any]) -> bool:
    """``cxv gate run`` refuses this calibration (its L2 run used the same judge)."""
    keys = ("cxv.judge.model", "cxv.judge.hl_system_sha256", "cxv.judge.backend")
    l2_tags = {k: v for k, v in tracker.get_run_tags(out["mlflow_run_id"]).items() if k in keys}
    l2_tags["cxv.judge.backend"] = "claude_cli"
    opts: Any = SimpleNamespace(calibration_run=out["mlflow_run_id"])
    try:
        return gate.check_calibration(tracker, opts, l2_tags).passed is not True
    except gate.Refused:
        return True


@pytest.mark.parametrize("good", [0, 150])
def test_untraced_verdicts_never_pass_and_are_judged_again(
    settings: Settings, tracker: Tracker, tmp_path: Path, good: int
) -> None:
    """The review's reproduction: the trace export fails, the verdicts stay stored, and a re-run
    without calls must not turn them into a passing calibration."""
    labels = perfect(100, tmp_path, None)
    first = CliScorer(own_store(settings), perfect_answers=True)
    code, out = run(
        settings, tracker, labels, scorer=first, sink=Lossy(good), allow_judge_calls=300
    )
    assert code == 1 and out["status"] == "incomplete" and out["pass"] is False
    assert first.calls == 200 and out["n_untraced"] == 200 - good
    assert tracker.client.get_run(out["mlflow_run_id"]).info.status == "FAILED"
    assert refused_by_gate(tracker, out)

    code, out = run(settings, tracker, labels)  # RaisingScorer: no call
    assert code == 1 and out["status"] == "incomplete" and out["pass"] is False, out
    rep = report_of(out)
    assert rep["usage"] is None and rep["n_untraced"] == 200 - good
    assert rep["missing_by_reason"] == {"untraced": 200 - good}
    assert not any("run complete" in r for r in rep["pass_reasons"])
    assert tracker.get_run_tags(out["mlflow_run_id"])["cxv.calibrate.complete"] == "false"
    assert refused_by_gate(tracker, out)

    again, sink = CliScorer(own_store(settings), perfect_answers=True), Sink()
    code, out = run(settings, tracker, labels, scorer=again, sink=sink, allow_judge_calls=300)
    assert code == 0 and out["pass"] is True and out["n_untraced"] == 0, out
    assert again.calls == sink.n == 200 - good
    assert not refused_by_gate(tracker, out)
    code, out = run(settings, tracker, labels)  # traced verdicts are reused at no cost
    assert code == 0 and out["pass"] is True


@pytest.mark.parametrize("server", ["closed port", "real"])
def test_a_trace_counts_only_when_the_server_has_it(
    settings: Settings,
    tracker: Tracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server: str,
) -> None:
    """The real sink: MLflow exports in the background and only logs a failure, so against a
    closed port every ``emit`` succeeds. No verdict may count as traced then."""
    import mlflow

    monkeypatch.setattr(judge_trace, "LOOKUP_DELAYS_S", (0.0, 0.0))
    for k, v in FAST_FAIL_ENV.items():
        monkeypatch.setenv(k, v)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{s.getsockname()[1]}"
    uri = settings.mlflow_tracking_uri if server == "real" else closed
    sinks: list[_Counting] = []

    @contextmanager
    def backend(run_id: str) -> Iterator[Any]:
        previous = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(uri)
        try:
            sinks.append(_Counting(judge_trace.MlflowTraceSink(tracker.experiment_id(), run_id)))
            yield sinks[-1]
        finally:
            mlflow.set_tracking_uri(previous)

    labels = perfect(100, tmp_path, None)

    def go(calls: int) -> tuple[int, dict[str, Any]]:
        opts = cal.CalibrateOptions(labels, allow_judge_calls=calls)
        return cal.run_calibrate(
            settings, opts, lambda _m: None, repo=REPO, tracker=tracker,
            scorer_factory=lambda _s, store: CliScorer(store, perfect_answers=True),
            trace_backend=backend, resamples=20,
        )  # fmt: skip

    code, out = go(300)
    assert sinks[0].accepted == 200  # the sink raised nothing either way
    if server == "real":
        assert code == 0 and out["pass"] is True and not refused_by_gate(tracker, out), out
        return
    assert code == 1 and out["pass"] is False and out["n_untraced"] == 200, out
    assert refused_by_gate(tracker, out)
    code, out = go(0)
    assert code == 1 and out["pass"] is False and refused_by_gate(tracker, out), out


def test_traces_hidden_by_a_failing_page_are_found_by_the_next_run(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The review's case, with the real sink: page 2 of the look-up always fails, so half of the
    traces are not proven; a later run on a healthy server needs no call."""
    import mlflow

    monkeypatch.setattr(judge_trace, "LOOKUP_DELAYS_S", (0.0, 0.0))
    broken = True

    @contextmanager
    def backend(run_id: str) -> Iterator[Any]:
        previous = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        sink = judge_trace.MlflowTraceSink(tracker.experiment_id(), run_id)
        real = sink._client.search_traces

        def search(**kw: Any) -> Any:
            if broken and kw["page_token"]:
                raise ConnectionError("down")
            return real(**kw)

        monkeypatch.setattr(sink._client, "search_traces", search)
        try:
            yield sink
        finally:
            mlflow.set_tracking_uri(previous)

    labels = perfect(100, tmp_path, None)

    def go(factory: Any, calls: int) -> tuple[int, dict[str, Any]]:
        return cal.run_calibrate(
            settings, cal.CalibrateOptions(labels, allow_judge_calls=calls), lambda _m: None,
            repo=REPO, tracker=tracker, scorer_factory=factory,
            trace_backend=backend, resamples=20,
        )  # fmt: skip

    def no_call(_s: JudgeSpec, _store: JudgeStore) -> Any:
        return RaisingScorer()

    code, out = go(lambda _s, store: CliScorer(store, perfect_answers=True), 300)
    assert code == 1 and out["n_untraced"] == 100, out  # page 1 counts
    code, out = go(no_call, 0)  # still failing: a saved id proves nothing
    assert code == 1 and out["pass"] is False and out["n_untraced"] == 100, out
    broken = False
    code, out = go(no_call, 0)
    assert code == 0 and out["pass"] is True and out["n_untraced"] == 0, out
    # a run that may write records them; then the pending file is empty
    code, out = go(no_call, 1)
    root = cal.store_dir(settings.cxv_runs_dir, spec())
    assert code == 0 and json.loads((root / gate_l2.PENDING_FILE).read_text()) == {}
    assert len(json.loads((root / gate_l2.TRACED_FILE).read_text())) == 200


class _Counting:
    def __init__(self, inner: judge_trace.MlflowTraceSink) -> None:
        self.inner, self.accepted = inner, 0
        self.on_server = inner.on_server

    def emit(self, name: str, **kw: Any) -> str:
        trace_id = self.inner.emit(name, **kw)
        self.accepted += 1
        return trace_id


def test_the_gate_never_reads_calibration_verdicts(settings: Settings, tmp_path: Path) -> None:
    gate_dir = gate_l2.store_dir(settings.cxv_runs_dir, spec())
    assert cal.store_dir(settings.cxv_runs_dir, spec()) != gate_dir
    agreeing(tmp_path, own_store(settings))
    assert not gate_dir.exists()


def test_excluded_pairs_are_counted_in_the_report(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    _, rows = agreeing(tmp_path, own_store(settings))
    left_out = {"task": "excluded", "pair_id": "x1", "item_id": "jira:x#1", "reason": "refused"}
    labels = write(tmp_path / "ex.jsonl", [*rows, left_out])
    code, out = run(settings, tracker, labels)
    assert code == 0, out
    lab_ = report_of(out)["labels"]
    assert lab_["excluded_rows"] == 1 and lab_["excluded_by_reason"] == {"refused": 1}
    assert "gave no answer: 1 (refused 1)" in Path(out["summary"]).read_text()
    metrics = tracker.client.get_run(out["mlflow_run_id"]).data.metrics
    assert metrics["calibrate.labels.excluded_rows"] == 1.0
    left_out["pair_id"] = "p0"  # a pair is labelled or excluded, never both
    with pytest.raises(cal.LabelError, match="repeats line 1"):
        cal.load_labels(write(tmp_path / "both.jsonl", [*rows, left_out]))


def test_judge_error_mid_run_fails_the_run_and_never_passes(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    class Broken(CliScorer):
        def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            raise JudgeError("the judge rejected the request")

    labels, _ = agreeing(tmp_path)
    code, out = run(
        settings, tracker, labels, scorer=Broken(own_store(settings)), allow_judge_calls=5
    )
    assert code == 1 and out["status"] == "error" and "rejected" in out["error"]
    runs = tracker.client.search_runs([tracker.experiment_id()])
    assert len(runs) == 1 and runs[0].info.status == "FAILED"
    assert runs[0].data.tags["cxv.calibrate.pass"] == "false"
    assert runs[0].data.tags["cxv.calibrate.complete"] == "false"


# --- 9. label schema -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r.update(extra_field=1), "extra"),
        (lambda r: r["labels"].append(lab("a1", "candidate", "B")), "annotator"),
        (lambda r: r["labels"][0].update(answer="C"), "answer"),
        (lambda r: r["labels"][0].pop("shown_a"), "shown_a"),
        (lambda r: r["labels"][0].update(annotator="jane.doe@acme.com"), "annotator"),
        (lambda r: r.update(judge_prompt_version=7), "judge_prompt_version"),
        (lambda r: r.update(task="rank"), "task"),
        (lambda r: r.update(labels=[]), "labels"),
        (lambda r: r["labels"][0].update(confidence=9), "confidence"),
        (lambda r: r.update(context=[{"role": "bot", "content": "x"}]), "role"),
    ],
)
def test_bad_rows_are_rejected(tmp_path: Path, mutate: Any, message: str) -> None:
    row = pair("p0", three(["cand", "ref", "tie"]))
    mutate(row)
    with pytest.raises(cal.LabelError, match="line 1") as exc:
        cal.load_labels(write(tmp_path / "l.jsonl", [row]))
    assert message in str(exc.value)


def test_file_level_rules(tmp_path: Path) -> None:
    ok = pair("p0", three(["cand", "ref", "tie"]))
    with pytest.raises(cal.LabelError, match="pair_id 'p0' repeats line 1"):
        cal.load_labels(write(tmp_path / "a.jsonl", [ok, ok]))
    with pytest.raises(cal.LabelError, match="not a pair_id"):
        orphan = pair("r", three(["cand"]), repeat_of="x")
        cal.load_labels(write(tmp_path / "b.jsonl", [ok, orphan]))
    bad_repeat = pair("r", three(["cand"]), repeat_of="p0", cand="other text")
    with pytest.raises(cal.LabelError, match="same item"):
        cal.load_labels(write(tmp_path / "c.jsonl", [ok, bad_repeat]))
    with pytest.raises(cal.LabelError, match="no pairwise rows"):
        cal.load_labels(write(tmp_path / "d.jsonl", [score_row()]))
    with pytest.raises(cal.LabelError, match="score_id"):
        cal.load_labels(write(tmp_path / "e.jsonl", [ok, score_row(), score_row()]))
    bad_score = score_row()
    bad_score["labels"][0]["violations"] = ["channel_move", "channel_move"]
    with pytest.raises(cal.LabelError, match="unique"):
        cal.load_labels(write(tmp_path / "f.jsonl", [ok, bad_score]))
    with pytest.raises(cal.LabelError, match="not JSON"):
        (tmp_path / "g.jsonl").write_text("{nope\n")
        cal.load_labels(tmp_path / "g.jsonl")


def test_annotator_flip_rate_on_swapped_repeats(tmp_path: Path) -> None:
    orig = pair("p0", [lab("a1", "candidate", "A"), lab("a2", "candidate", "B")])
    rep = pair(
        "p0r",
        [lab("a1", "reference", "B"), lab("a2", "reference", "B"), lab("a3", "reference", "A")],
        item=orig["item_id"],
        cand=orig["candidate"],
        repeat_of="p0",
    )  # a1 consistent (cand, cand); a2 flips (ref -> cand); a3 has no original
    same = pair("p1", [lab("a1", "candidate", "A")])
    same_rep = pair(
        "p1r", [lab("a1", "candidate", "A")], item=same["item_id"], cand=same["candidate"],
        repeat_of="p1",
    )  # fmt: skip
    labels = cal.load_labels(write(tmp_path / "l.jsonl", [orig, rep, same, same_rep]))
    results = {r.pair_id: PairResult(r.item_id, Answer("A"), Answer("B")) for r in labels.primary}
    flip = cal.analyse(labels, results, seed="s", resamples=20)["label_agreement"]["flip"]
    assert flip == {"repeat_rows": 2, "n": 2, "flips": 1, "rate": 0.5, "same_order": 1}
    assert len(labels.primary) == 2  # repeats are not calibration items


# --- 10. the 0.61 boundary and the ceiling note ------------------------------------------------


def test_pass_boundary_is_inclusive() -> None:
    assert cal.passes(0.61) is True
    assert cal.passes(0.61 - 1e-15) is True  # 0.61 up to float rounding
    assert cal.passes(0.6099) is False
    assert cal.passes(None) is False
    assert cal.passes(0.95) is True


def test_low_annotator_alpha_is_reported_as_ceiling_limited(tmp_path: Path) -> None:
    rows = [
        pair("p0", three(["cand", "ref", "tie"])),
        pair("p1", three(["ref", "cand", "cand"])),
        pair("p2", three(["tie", "ref", "cand"])),
        pair("p3", three(["cand", "cand", "ref"])),
    ]
    labels = cal.load_labels(write(tmp_path / "l.jsonl", rows))
    results = {r.pair_id: PairResult(r.item_id, Answer("A"), Answer("B")) for r in labels.primary}
    h = cal.analyse(labels, results, seed="s", resamples=20)["label_agreement"]
    assert h["alpha"] is not None and h["alpha"] < 0.61
    assert h["ceiling_limited"] is True and "ceiling-limited" in h["note"]


# --- pass rule: kappa, no missing, minimum pairs ---------------------------------------------


def perfect(
    n: int,
    tmp_path: Path,
    store: JudgeStore | None,
    *,
    skip: int = 0,
    annotators: int = 3,
    reference_ref: str = "human:data/test.jsonl@gold-v1",
) -> Path:
    """``n`` pairs on which the judge and every annotator agree (kappa_w = 1); the last ``skip``
    pairs have no stored verdict."""
    rows = [
        pair(
            f"p{i}",
            three(["cand" if i % 2 else "ref"] * annotators),
            reference_ref=reference_ref,
        )
        for i in range(n)
    ]
    for i, r in enumerate(rows[: n - skip] if store is not None else []):
        assert store is not None
        put(store, r, *(("A", "B") if i % 2 else ("B", "A")))
    return write(tmp_path / f"perfect-{n}-{skip}-{annotators}.jsonl", rows)


def test_decide_rule() -> None:
    ok, why, bad = cal.decide(0.61, 100, 0)
    assert ok and not bad and len(why) == 6
    assert cal.decide(0.9, 100, 0, min_labels_seen=1)[0] is False
    assert cal.decide(0.9, 100, 0, alpha=None)[0] is False
    assert cal.decide(0.9, 100, 0, non_human_refs=1)[0] is False
    assert cal.decide(0.61, 99, 0)[0] is False
    assert cal.decide(0.95, 150, 1)[0] is False
    assert cal.decide(0.6099, 100, 0)[0] is False
    ok, _, bad = cal.decide(None, 0, 3, min_labels_seen=1, alpha=None, non_human_refs=2)
    assert not ok and len(bad) == 6 and "kappa_w undefined" in bad
    assert cal.MIN_CALIBRATION_PAIRS == 100


@pytest.mark.parametrize(
    ("n", "skip", "passed", "reason"),
    [
        (99, 0, False, "99 judged pairs < 100"),
        (100, 0, True, None),
        (101, 1, False, "1 pairs missing a judge verdict"),
    ],
)
def test_pass_boundary_on_pairs_and_missing(
    settings: Settings,
    tracker: Tracker,
    tmp_path: Path,
    n: int,
    skip: int,
    passed: bool,
    reason: str | None,
) -> None:
    labels = perfect(n, tmp_path, own_store(settings), skip=skip)
    code, out = run(settings, tracker, labels, resamples=50)
    assert code == 0, out
    rep = report_of(out)
    assert rep["judge_vs_labels"]["kappa_w"] == pytest.approx(1.0)
    assert rep["pass"] is passed and out["pass"] is passed
    assert rep["n_pairs"] == n - skip and rep["n_missing"] == skip
    assert rep["rule"]["min_pairs"] == 100 and rep["rule"]["n_missing_max"] == 0
    if reason is None:
        assert rep["fail_reasons"] == []
    else:
        assert any(reason in r for r in rep["fail_reasons"])
    r = tracker.client.get_run(out["mlflow_run_id"])
    assert r.data.tags["cxv.calibrate.pass"] == str(passed).lower()
    assert r.data.metrics["calibrate.n_pairs"] == float(n - skip)
    assert r.data.metrics["calibrate.n_missing"] == float(skip)


@pytest.mark.parametrize(
    ("annotators", "passed", "reason"),
    [(1, False, "1 annotator(s) < 2"), (2, True, None)],
)
def test_pass_needs_two_annotators_per_pair_and_alpha(
    settings: Settings,
    tracker: Tracker,
    tmp_path: Path,
    annotators: int,
    passed: bool,
    reason: str | None,
) -> None:
    labels = perfect(100, tmp_path, own_store(settings), annotators=annotators)
    code, out = run(settings, tracker, labels, resamples=50)
    assert code == 0, out
    rep = report_of(out)
    assert rep["judge_vs_labels"]["kappa_w"] == pytest.approx(1.0) and rep["n_pairs"] == 100
    assert rep["pass"] is passed and rep["rule"]["min_labels_per_pair"] == 2
    if reason is None:
        assert rep["label_agreement"]["alpha"] == pytest.approx(1.0) and rep["fail_reasons"] == []
    else:
        assert rep["label_agreement"]["alpha"] is None
        assert any(reason in r for r in rep["fail_reasons"])
        assert any("alpha undefined" in r for r in rep["fail_reasons"])


def test_pass_needs_human_references(settings: Settings, tracker: Tracker, tmp_path: Path) -> None:
    labels = perfect(100, tmp_path, own_store(settings), reference_ref="run:other@greedy")
    code, out = run(settings, tracker, labels, resamples=50)
    assert code == 0, out
    rep = report_of(out)
    assert rep["pass"] is False and rep["judge_vs_labels"]["kappa_w"] == pytest.approx(1.0)
    assert any("100 pairs have a reference_ref" in r for r in rep["fail_reasons"])


def test_duplicate_primary_pairs_are_refused(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    """The review probe: the same pair under a new pair_id would inflate n_pairs."""
    a = pair("p0", three(["cand"] * 3), item="jira:1#1", cand="CAND same")
    b = pair("p1", three(["ref"] * 3), item="jira:2#1")
    dup = pair("p9", three(["cand"] * 3), item="jira:1#1", cand="CAND same")
    labels = write(tmp_path / "dup.jsonl", [a, b, dup])
    with pytest.raises(cal.LabelError, match="line 3: pair 'p9' duplicates the pair on line 1"):
        cal.load_labels(labels)
    code, out = run(settings, tracker, labels)
    assert code == 3 and "line 3" in out["error"] and "line 1" in out["error"]
    other_version = pair("p9", three(["cand"] * 3), item="jira:1#1", cand="CAND same", version=1)
    assert len(cal.load_labels(write(tmp_path / "v.jsonl", [a, other_version])).primary) == 2


def test_unreachable_mlflow_is_refused(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(timeout_s: int = 10) -> None:
        raise TrackingServerError("tracking server not usable (ConnectionError)")

    monkeypatch.setattr(tracker, "check_server", down)
    labels, _ = agreeing(tmp_path, own_store(settings))
    code, out = run(settings, tracker, labels)
    assert code == 3 and out["status"] == "refused"


def test_a_usage_limit_pauses_and_never_passes(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    class Limited(CliScorer):
        def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            super().run(items[:3], mode=mode)
            raise JudgeLimitReached("usage limit", reset="3pm")

    labels, _ = agreeing(tmp_path)
    store = own_store(settings)
    first = Limited(store)
    code, out = run(settings, tracker, labels, scorer=first, allow_judge_calls=50)
    assert code == 1 and out["status"] == "paused_usage_limit" and out["reset"] == "3pm", out
    assert out["pass"] is None
    (r,) = tracker.client.search_runs([tracker.experiment_id()])
    assert r.data.tags["cxv.calibrate.complete"] == r.data.tags["cxv.calibrate.pass"] == "false"
    second = CliScorer(store)
    code, out = run(settings, tracker, labels, scorer=second, allow_judge_calls=50)
    assert code == 0 and first.calls == 3 and second.calls == 9, out


# --- CLI -------------------------------------------------------------------------------------


runner = CliRunner()


def test_cli_zero_cost_report_and_refusals(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_settings", lambda: settings)
    store = own_store(settings)
    labels, _ = agreeing(tmp_path, store)
    out_dir = tmp_path / "out"
    res = runner.invoke(
        app, ["eval", "calibrate", "--labels", str(labels), "--out-dir", str(out_dir)]
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["status"] == "finished" and payload["n_pairs"] == 6
    assert (out_dir / "report.json").is_file() and (out_dir / "summary.md").is_file()
    assert "hf_secret_test" not in res.output

    bad = write(tmp_path / "bad.jsonl", [{"task": "pairwise", "pair_id": "x"}])
    res = runner.invoke(app, ["eval", "calibrate", "--labels", str(bad)])
    assert res.exit_code == 3 and json.loads(res.stdout)["status"] == "refused"

"""L2 pairwise judge for sweep selection (task 4.2)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from cx_voice.common.config import JudgeConfig
from cx_voice.common.judge import JudgeError, JudgeItem, JudgeStore, Verdict
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.eval import select_l2 as l2

CTX = [{"role": "user", "content": "my order <is> late"}, {"role": "tool", "content": "lookup"}]
Rule = Callable[[str, str], str | None]


def _ab(text: str) -> tuple[str, str]:
    a = re.search(r"<a>\n(.*)\n</a>", text, re.S)
    b = re.search(r"<b>\n(.*)\n</b>", text, re.S)
    assert a and b
    return a.group(1), b.group(1)


@dataclass(frozen=True)
class Stats:
    calls: int = 0


class FakeScorer:
    """API-like scorer: one record per item; ``rule`` returning None is a final failure."""

    def __init__(self, rule: Rule, store: JudgeStore | None = None, *, raise_after: int = -1):
        self.rule, self.store, self.calls, self.raise_after = rule, store, 0, raise_after
        self.observer: JudgeObserver | None = None

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for it in items:
            if self.store is not None and (v := self.store.get(it)) is not None:
                out[it.custom_id] = v
                continue
            if self.calls == self.raise_after:
                raise JudgeError("usage limit")
            self.calls += 1
            w = self.rule(*_ab(it.user_text))
            v = Verdict(
                it.custom_id,
                {"winner": w, "reason": "r"} if w else None,
                None if w else "max_tokens",
            )
            if self.store is not None:
                self.store.put(it.content_sha, v)
            if self.observer is not None:
                self.observer.record(it, v, start_ns=0)
            out[it.custom_id] = v
        return out


class CliLikeScorer(FakeScorer):
    """Reports its own real calls (``call_stats``), e.g. two per item when retried."""

    def __init__(self, rule: Rule, per_item: int = 1, *, fail_ready: bool = False):
        super().__init__(rule)
        self.per_item, self.fail_ready, self._stats = per_item, fail_ready, Stats()

    def call_stats(self) -> Stats:
        return self._stats

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        if self.fail_ready:
            raise JudgeError("claude is not logged in")
        self._stats = Stats()
        out = super().run(items, mode=mode)
        self._stats = Stats(len(items) * self.per_item)
        return out


class ListSink:
    """Collects emitted traces."""

    def __init__(self) -> None:
        self.traces: list[str] = []

    def emit(self, name: str, **kw: object) -> None:
        self.traces.append(name)


def _obs(sink: ListSink | None = None) -> JudgeObserver:
    return JudgeObserver(
        model="m", backend="test", rubric_sha="s", sample=1.0, sink=sink or ListSink()
    )


def _pairs(n: int, cand: str = "cand", ref: str = "ref") -> list[l2.Pair]:
    return [l2.Pair(f"x:{i}#1", CTX, f"{cand} {i}", f"{ref} {i}") for i in range(n)]


def _cand_wins(a: str, b: str) -> str:
    return "A" if a.startswith("cand") else "B"


def _judge(pairs, scorer, ledger, cand="c", **kw):  # type: ignore[no-untyped-def]
    return l2.judge_pairs(pairs, scorer, ledger, cand, observer=_obs(), **kw)


def _run(pairs, scorer, ledger, cand="c", **kw):  # type: ignore[no-untyped-def]
    return _judge(pairs, scorer, ledger, cand, **kw).results


def test_system_is_the_pairwise_section_plus_format() -> None:
    system = l2.load_system()
    assert system.startswith("# Human-likeness (pairwise)")
    assert "Correctness" not in system and l2.ANSWER_FORMAT in system
    assert len(l2.system_sha256()) == 64


def test_prompt_escapes_and_maps_roles() -> None:
    text = l2.build_user_text(CTX, "a & <b>", "b")
    assert "[customer] my order &lt;is> late" in text and "[system action] lookup" in text
    assert "<a>\na & &lt;b>\n</a>" in text  # only '<' is escaped (version 2)


def test_gold_entity_reaches_the_judge_as_written() -> None:
    """4.3: version 1 escaped '&', so a gold '&amp;' reached the judge as '&amp;amp;'."""
    gold = "card &amp; postal address"
    assert _ab(l2.build_user_text(CTX, "cand", gold))[1] == gold
    assert (
        _ab(l2.build_user_text(CTX, "cand", gold, version=1))[1] == "card &amp;amp; postal address"
    )
    with pytest.raises(JudgeError, match="unknown judge prompt version"):
        l2.build_user_text(CTX, "a", "b", version=3)


def test_a_rendering_change_misses_the_store(tmp_path: Path) -> None:
    """Verdicts are reused only for the exact rendered prompt (``JudgeStore.get`` checks the
    sha256 of the user text): a pair whose rendering changed is judged again, others are not."""
    spec = l2.build_spec(JudgeConfig(backend="claude_cli", model="m"))
    store = JudgeStore(l2.store_dir(tmp_path, spec), spec)
    amp = l2.Pair("x:1#1", CTX, "cand & co", "ref")
    plain = l2.Pair("x:2#1", CTX, "cand", "ref")
    seed = FakeScorer(_cand_wins, store)
    _judge([amp, plain], seed, l2.CallLedger(tmp_path), prompt_version=1)
    assert seed.calls == 4
    old = FakeScorer(_cand_wins, store)
    _judge([amp, plain], old, l2.CallLedger(tmp_path), prompt_version=1)
    assert old.calls == 0  # a comparison pinned to version 1 reuses every verdict
    again = FakeScorer(_cand_wins, store)
    _judge([amp, plain], again, l2.CallLedger(tmp_path))
    assert again.calls == 2  # only the pair with '&' renders differently under version 2
    same = FakeScorer(_cand_wins, store)
    _judge([amp, plain], same, l2.CallLedger(tmp_path))
    assert same.calls == 0


def test_versions_never_overwrite_each_other_in_the_store(tmp_path: Path) -> None:
    """The store keeps the last verdict per id: a pair rendered differently under version 2
    has its own id, so judging it under 2 never re-opens the version-1 comparison."""
    spec = l2.build_spec(JudgeConfig(backend="claude_cli", model="m"))
    amp = l2.Pair("x:1#1", CTX, "cand & co", "ref")
    plain = l2.Pair("x:2#1", CTX, "cand", "ref")
    for version, calls in ((1, 4), (2, 2), (1, 0), (2, 0)):
        store = JudgeStore(l2.store_dir(tmp_path, spec), spec)  # reopened: last line wins
        scorer = FakeScorer(_cand_wins, store)
        _judge([amp, plain], scorer, l2.CallLedger(tmp_path), prompt_version=version)
        assert scorer.calls == calls, (version, scorer.calls)
    assert l2.custom_id("i", "a & b", "r", "ab", 2) != l2.custom_id("i", "a & b", "r", "ab")
    assert l2.custom_id("i", "a", "r", "ab", 2) == l2.custom_id("i", "a", "r", "ab")


def test_win_when_both_orders_pick_candidate(tmp_path: Path) -> None:
    scorer = FakeScorer(_cand_wins)
    rep = l2.l2_report(_run(_pairs(5), scorer, l2.CallLedger(tmp_path)))
    assert rep["win_rate"] == 1.0 and rep["wins"] == 5 and scorer.calls == 10
    assert rep["position_flip_rate"] == 0.0 and rep["both_a"] == rep["both_b"] == 0
    assert rep["win_rate_ci95"] == [1.0, 1.0] and rep["ci_excludes_half"]
    assert rep["complete"] and rep["selection_eligible"]
    assert rep["sign_test_p"] == pytest.approx(2 / 32)


def test_position_bias_gives_ties(tmp_path: Path) -> None:
    rep = l2.l2_report(_run(_pairs(4), FakeScorer(lambda a, b: "A"), l2.CallLedger(tmp_path)))
    assert rep["win_rate"] == 0.5 and rep["tie_kinds"]["disagree"] == 4
    assert rep["position_flip_rate"] == 1.0 and rep["both_a"] == 4 and rep["sign_test_p"] is None


def test_position_bias_fields_and_warnings(tmp_path: Path) -> None:
    always_a = l2.l2_report(_run(_pairs(4), FakeScorer(lambda a, b: "A"), l2.CallLedger(tmp_path)))
    assert always_a["position_a_share"] == 1.0 and always_a["position_decisive_answers"] == 8
    assert always_a["position_warnings"] == ["A-share 1.00 > 0.60", "flip rate 1.00 > 0.30"]
    m = l2.l2_metrics(always_a)
    assert m["l2.position_warning"] == 1.0 and m["l2.position_a_share"] == 1.0
    clean = l2.l2_report(_run(_pairs(4), FakeScorer(_cand_wins), l2.CallLedger(tmp_path / "c")))
    assert clean["position_a_share"] == 0.5 and clean["position_warnings"] == []
    assert l2.l2_metrics(clean)["l2.position_warning"] == 0.0
    ties = l2.l2_report(
        _run(_pairs(2), FakeScorer(lambda a, b: "TIE"), l2.CallLedger(tmp_path / "t"))
    )
    assert ties["position_a_share"] is None and ties["position_warnings"] == []


def test_judge_tie_flip_counts(tmp_path: Path) -> None:
    rule: Rule = lambda a, b: "TIE" if a.startswith("cand") else "A"  # noqa: E731
    rep = l2.l2_report(_run(_pairs(3), FakeScorer(rule), l2.CallLedger(tmp_path)))
    assert rep["tie_kinds"]["judge_tie"] == 3 and rep["position_flip_rate"] == 1.0


def test_failures_and_identical(tmp_path: Path) -> None:
    pairs = _pairs(2) + [l2.Pair("same:1#1", CTX, "same  reply", "same reply")]
    rule: Rule = lambda a, b: None if "0" in a + b else ("A" if a.startswith("ref") else "B")  # noqa: E731
    scorer = FakeScorer(rule)
    rep = l2.l2_report(_run(pairs, scorer, l2.CallLedger(tmp_path)))
    assert scorer.calls == 4  # whitespace-equal replies cost nothing
    assert rep["tie_kinds"] == {"judge_tie": 0, "disagree": 0, "identical": 1}
    assert rep["failed_verdicts_by_reason"] == {"max_tokens": 2} and rep["failed_prompts"] == 1
    assert rep["n_scored"] == 2 and rep["losses"] == 1 and rep["win_rate"] == pytest.approx(1 / 4)
    assert rep["win_rate_failed_as_loss"] == pytest.approx(1 / 6)
    assert rep["win_rate_failed_as_win"] == pytest.approx(1 / 2)
    assert not rep["complete"] and not rep["selection_eligible"]  # 1/3 > 2%


def test_retryable_failure_blocks_eligibility() -> None:
    bad = l2.Answer(reason="rate_limit", retryable=True)
    res = [l2.PairResult(f"{i}", l2.Answer("A"), l2.Answer("B")) for i in range(99)]
    rep = l2.l2_report([*res, l2.PairResult("x", bad, l2.Answer("B"))])
    assert rep["failed_prompts"] == 1 and rep["retryable_failures"] == 1
    assert not rep["selection_eligible"]
    rep = l2.l2_report([*res, l2.PairResult("x", l2.Answer(reason="max_tokens"), l2.Answer("B"))])
    assert rep["selection_eligible"]  # 1% final failures is under the 2% limit


def test_cap_refuses_before_any_call_and_ledger_persists(tmp_path: Path) -> None:
    spec = l2.build_spec(JudgeConfig(backend="anthropic", model="m"))
    store = JudgeStore(l2.store_dir(tmp_path, spec), spec)
    ledger = l2.CallLedger(tmp_path)
    scorer = FakeScorer(lambda a, b: "TIE", store)
    with pytest.raises(l2.CapExceeded, match="> item budget 9"):
        _run(_pairs(5), scorer, ledger, item_budget=9)
    assert scorer.calls == 0
    j = _judge(_pairs(5), scorer, ledger, ceiling=10)
    assert ledger.made("c") == 10 and scorer.calls == 10
    assert j.usage() == {
        "items": 10,
        "items_judged": 10,
        "items_stored": 0,
        "calls": 10,
        "retries": 0,
        "calls_total": 10,
        "stopped_at_ceiling": 0,
    }
    j = _judge(_pairs(5), scorer, ledger, ceiling=10)  # stored verdicts are free
    assert scorer.calls == 10 and l2.CallLedger(tmp_path).made("c") == 10
    assert j.items_stored == 10 and j.calls == 0
    ledger.add("c", 2)  # e.g. calls an earlier store spent
    with pytest.raises(l2.CapExceeded, match="12 real calls made"):
        _run(_pairs(6), scorer, ledger, ceiling=12)  # one new prompt, no room left
    assert scorer.calls == 10


def test_ledger_spans_judge_settings(tmp_path: Path) -> None:
    ledger = l2.CallLedger(tmp_path)
    for model in ("m1", "m2"):
        spec = l2.build_spec(JudgeConfig(backend="anthropic", model=model))
        store = JudgeStore(l2.store_dir(tmp_path, spec), spec)
        if model == "m1":
            _run(_pairs(5), FakeScorer(lambda a, b: "TIE", store), ledger, ceiling=10)
        else:
            with pytest.raises(l2.CapExceeded):
                _run(_pairs(5), FakeScorer(lambda a, b: "TIE", store), ledger, ceiling=10)
    assert ledger.made("c") == 10 and ledger.made("other") == 0


def test_partial_cap_leaves_items_unjudged(tmp_path: Path) -> None:
    ledger = l2.CallLedger(tmp_path)
    ledger.add("c", 6)
    scorer = FakeScorer(_cand_wins)
    j = _judge(_pairs(3), scorer, ledger, ceiling=10)
    rep = l2.l2_report(j.results, usage=j.usage())
    assert scorer.calls == 4 and ledger.made("c") == 10 and j.stopped_at_ceiling == 2
    assert rep["failed_verdicts_by_reason"] == {"ceiling": 2} and not rep["complete"]
    assert rep["n_scored"] == 2 and rep["usage"]["calls_total"] == 10


def test_cli_worst_case_reservation_and_real_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(l2, "ClaudeCliJudge", CliLikeScorer)
    ledger = l2.CallLedger(tmp_path)
    scorer = CliLikeScorer(_cand_wins, per_item=1)
    _run(_pairs(3), scorer, ledger, ceiling=10)  # 6 items x worst 2 = 12 > 10: two chunks
    assert scorer.calls == 6 and ledger.made("c") == 6
    retrying = CliLikeScorer(_cand_wins, per_item=2)
    j = _judge(_pairs(2), retrying, ledger, "d", ceiling=8)
    assert ledger.made("d") == 8 and j.retries == 4  # every retry counted
    # every item retried: the ceiling still holds, the rest is left unjudged
    j = _judge(_pairs(6), CliLikeScorer(_cand_wins, per_item=2), ledger, "e", ceiling=13)
    assert ledger.made("e") <= 13 and j.stopped_at_ceiling > 0


def test_failed_login_gives_back_the_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(l2, "ClaudeCliJudge", CliLikeScorer)
    ledger = l2.CallLedger(tmp_path)
    with pytest.raises(JudgeError, match="logged in"):
        _run(_pairs(3), CliLikeScorer(_cand_wins, fail_ready=True), ledger)
    assert ledger.made("c") == 0


def test_crash_mid_run_reconciles(tmp_path: Path) -> None:
    ledger = l2.CallLedger(tmp_path)
    with pytest.raises(JudgeError, match="usage limit"):
        _run(_pairs(5), FakeScorer(_cand_wins, raise_after=3), ledger)
    assert ledger.made("c") == 4  # 3 answered + the API call that raised


def test_ledger_lock_refuses_second_run(tmp_path: Path) -> None:
    ledger = l2.CallLedger(tmp_path)
    with ledger.hold(), pytest.raises(JudgeError, match="holds the call ledger"):
        _run(_pairs(1), FakeScorer(_cand_wins), l2.CallLedger(tmp_path))


def test_observer_is_set_restored_and_traces_every_call(tmp_path: Path) -> None:
    sink = ListSink()
    scorer, obs = FakeScorer(_cand_wins), _obs(sink)
    l2.judge_pairs(_pairs(2), scorer, l2.CallLedger(tmp_path), "c", observer=obs)
    assert obs.calls == 4 and len(sink.traces) == 4 and scorer.observer is None
    for bad in (
        JudgeObserver(model="m", backend="t", rubric_sha="s", sample=1.0),
        JudgeObserver(model="m", backend="t", rubric_sha="s", sample=0.5, sink=sink),
    ):
        with pytest.raises(JudgeError, match="traces every call"):
            l2.judge_pairs(_pairs(1), scorer, l2.CallLedger(tmp_path), "c", observer=bad)


def test_api_error_counts_one_call(tmp_path: Path) -> None:
    ledger = l2.CallLedger(tmp_path)
    with pytest.raises(JudgeError):
        _run(_pairs(2), FakeScorer(_cand_wins, raise_after=0), ledger)
    assert ledger.made("c") == 1


def test_bootstrap_and_sign_test() -> None:
    lo, hi = l2.bootstrap_mean([1.0, 0.0] * 150, seed="s")  # type: ignore[misc]
    assert lo < 0.5 < hi and hi - lo < 0.15
    assert l2.bootstrap_mean([1.0, 0.0] * 150, seed="s") == (lo, hi)
    assert l2.bootstrap_mean([], seed="s") is None
    assert l2.sign_test_p(5, 5) == 1.0 and l2.sign_test_p(0, 0) is None
    assert l2.sign_test_p(9, 1) == pytest.approx(22 / 1024)


def test_metrics_and_spec_guards() -> None:
    res = [
        l2.PairResult("a", l2.Answer("A"), l2.Answer("B")),
        l2.PairResult("b", l2.Answer("B"), l2.Answer("A")),
    ]
    m = l2.l2_metrics(l2.l2_report(res))
    assert m["l2.win_rate"] == 0.5 and "l2.win_rate_ci_lo" in m and m["l2.wins"] == 1.0
    assert m["l2.selection_eligible"] == 1.0 and m["l2.tie.identical"] == 0.0
    with pytest.raises(l2.JudgeError, match="real judge model"):
        l2.build_spec(JudgeConfig(backend="anthropic", model="none"))


def test_full_set_fits_ceiling_without_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(l2, "ClaudeCliJudge", CliLikeScorer)
    j = _judge(_pairs(300), CliLikeScorer(_cand_wins), l2.CallLedger(tmp_path))
    assert j.items == l2.ITEM_BUDGET == 600 and j.items_judged == 600
    assert j.calls == 600 and j.stopped_at_ceiling == 0

"""L2 pairwise judge for sweep selection (task 4.2)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from cx_voice.common.config import JudgeConfig
from cx_voice.common.judge import JudgeItem, JudgeStore, Verdict
from cx_voice.eval import select_l2 as l2

CTX = [{"role": "user", "content": "my order <is> late"}, {"role": "tool", "content": "lookup"}]


class FakeScorer:
    """Answers by a rule over the rendered A/B texts; counts calls; optional store."""

    def __init__(self, rule: Callable[[str, str], str | None], store: JudgeStore | None = None):
        self.rule, self.store, self.calls = rule, store, 0
        self.observer = None

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for it in items:
            if self.store is not None and (v := self.store.get(it)) is not None:
                out[it.custom_id] = v
                continue
            self.calls += 1
            a = re.search(r"<a>\n(.*)\n</a>", it.user_text, re.S).group(1)  # type: ignore[union-attr]
            b = re.search(r"<b>\n(.*)\n</b>", it.user_text, re.S).group(1)  # type: ignore[union-attr]
            w = self.rule(a, b)
            v = Verdict(it.custom_id, {"winner": w, "reason": "r"} if w else None, "fail")
            if self.store is not None and w:
                self.store.put(it.content_sha, v)
            out[it.custom_id] = v
        return out


def _pairs(n: int, cand: str = "cand", ref: str = "ref") -> list[l2.Pair]:
    return [l2.Pair(f"x:{i}#1", CTX, f"{cand} {i}", f"{ref} {i}") for i in range(n)]


def _spec_store(tmp_path: Path) -> JudgeStore:
    spec = l2.build_spec(JudgeConfig(backend="anthropic", model="m"))
    return JudgeStore(l2.store_dir(tmp_path, spec), spec)


def test_system_is_the_pairwise_section_plus_format() -> None:
    system = l2.load_system()
    assert system.startswith("# Human-likeness (pairwise)")
    assert "Correctness" not in system and l2.ANSWER_FORMAT in system
    assert len(l2.system_sha256()) == 64


def test_prompt_escapes_and_maps_roles() -> None:
    text = l2.build_user_text(CTX, "a <b>", "b")
    assert "[customer] my order &lt;is> late" in text and "[system action] lookup" in text
    assert "<a>\na &lt;b>\n</a>" in text


def test_win_when_both_orders_pick_candidate(tmp_path: Path) -> None:
    scorer = FakeScorer(lambda a, b: "A" if a.startswith("cand") else "B")
    res = l2.judge_pairs(_pairs(5), scorer, None, l2.CallLedger(tmp_path), "c1")
    rep = l2.l2_report(res)
    assert rep["win_rate"] == 1.0 and rep["wins"] == 5 and scorer.calls == 10
    assert rep["position_bias_rate"] == 0.0 and rep["a_share"] == 0.5
    assert rep["win_rate_ci95"] == [1.0, 1.0]


def test_position_bias_gives_ties(tmp_path: Path) -> None:
    scorer = FakeScorer(lambda a, b: "A")  # always the first message
    rep = l2.l2_report(l2.judge_pairs(_pairs(4), scorer, None, l2.CallLedger(tmp_path), "c"))
    assert rep["win_rate"] == 0.5 and rep["ties"] == 4
    assert rep["position_bias_rate"] == 1.0 and rep["a_share"] == 1.0


def test_failures_and_identical_count_as_ties(tmp_path: Path) -> None:
    pairs = _pairs(2) + [l2.Pair("same:1#1", CTX, "same", "same")]
    scorer = FakeScorer(
        lambda a, b: None if "0" in a + b else ("A" if a.startswith("ref") else "B")
    )
    rep = l2.l2_report(l2.judge_pairs(pairs, scorer, None, l2.CallLedger(tmp_path), "c"))
    assert scorer.calls == 4  # the identical pair costs nothing
    assert rep["identical"] == 1 and rep["failed_verdicts"] == 2
    assert rep["losses"] == 1 and rep["ties"] == 2 and rep["win_rate"] == pytest.approx(1 / 3)


def test_cap_refuses_before_any_call_and_ledger_persists(tmp_path: Path) -> None:
    store = _spec_store(tmp_path)
    ledger = l2.CallLedger(store.root)
    scorer = FakeScorer(lambda a, b: "TIE", store)
    with pytest.raises(l2.CapExceeded, match="cap 9"):
        l2.judge_pairs(_pairs(5), scorer, store, ledger, "c", cap=9)
    assert scorer.calls == 0
    l2.judge_pairs(_pairs(5), scorer, store, ledger, "c", cap=10)
    assert ledger.made("c") == 10 and scorer.calls == 10
    # stored verdicts are free: a re-run needs no call and passes the cap
    l2.judge_pairs(_pairs(5), scorer, store, ledger, "c", cap=10)
    assert scorer.calls == 10 and ledger.made("c") == 10
    # one more prompt would need 2 calls: 10 + 2 > 10
    with pytest.raises(l2.CapExceeded, match="10 calls made"):
        l2.judge_pairs(_pairs(6), scorer, store, ledger, "c", cap=10)
    assert l2.CallLedger(ledger.path.parent).made("c") == 10
    assert ledger.made("other") == 0


def test_bootstrap_resamples_prompts() -> None:
    lo, hi = l2.bootstrap_mean([1.0, 0.0] * 150, seed="s")  # type: ignore[misc]
    assert lo < 0.5 < hi and hi - lo < 0.15
    assert l2.bootstrap_mean([1.0, 0.0] * 150, seed="s") == (lo, hi)
    assert l2.bootstrap_mean([], seed="s") is None


def test_metrics_and_spec_guards() -> None:
    res = [l2.PairResult("a", "A", "B"), l2.PairResult("b", "B", "A")]
    m = l2.l2_metrics(l2.l2_report(res))
    assert m["l2.win_rate"] == 0.5 and "l2.win_rate_ci_lo" in m and m["l2.wins"] == 1.0
    with pytest.raises(l2.JudgeError, match="real judge model"):
        l2.build_spec(JudgeConfig(backend="anthropic", model="none"))

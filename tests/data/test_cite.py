"""Citation markers: splitter, insert/strip round trip, verdict checks, stage, digest [G.5]."""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from cx_voice.common.config import ScoreConfig
from cx_voice.common.judge import JudgeError, JudgeItem, Usage, Verdict
from cx_voice.common.schemas import RagChunk, citation_numbers, strip_citations
from cx_voice.data import cite

SCORE = ScoreConfig.model_validate({"judge": {"backend": "claude_cli", "model": "claude-test"}})

SAMPLES = [
    "You can apply online. Bring your ID.",
    "Hi!  Thanks for waiting.   The fee is $2.50, due by 5 p.m. today. Does that work?",
    "Visit the U.S. office, e.g. in Boston.  Dr. Lee can help.\nSteps:\n1. Sign in.\n2. Pay.\n",
    "No punctuation at all",
    "  Leading and trailing spaces.  ",
    'She said "yes." Then (see page 3.) we left...',
    "Version 2.0 is out. www.example is not a link.\n\nSecond paragraph?! Yes.",
    "One.",
    "tab\tseparated. next\r\nline.",
    "Unicode café is fine. “Quoted.” Done.",
]


def spans_text(text: str) -> list[str]:
    return [text[s.start : s.end] for s in cite.split_sentences(text)]


# --- splitter --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ab cd. Ef gh.", ["Ab cd.", "Ef gh."]),
        ("Fee is 2.0 now. Ok.", ["Fee is 2.0 now.", "Ok."]),
        ("The U.S. office. Done!", ["The U.S. office.", "Done!"]),
        ("See e.g. this one. Ok?", ["See e.g. this one.", "Ok?"]),
        ("Ask Dr. Lee. Thanks.", ["Ask Dr. Lee.", "Thanks."]),
        ("a.  b.   c", ["a.  b.   c"]),  # single letters are initials: no split
        ("Hello.   World.  ", ["Hello.", "World."]),
        ("Line one\nLine two.", ["Line one", "Line two."]),
        ("Steps\n1. Sign in.\n2. Pay.", ["Steps", "1. Sign in.", "2. Pay."]),
        ("Really?! Yes.", ["Really?!", "Yes."]),
        ('He said "go." Then left.', ['He said "go."', "Then left."]),
        ("no end", ["no end"]),
        ("   ", []),
        ("", []),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert spans_text(text) == expected


def test_split_offsets_are_exact_and_leave_gaps_untouched() -> None:
    for text in SAMPLES:
        spans = cite.split_sentences(text)
        for a, b in itertools.pairwise(spans):
            assert a.end <= b.start
            assert text[a.end : b.start].strip() == ""  # only whitespace between spans
        for s in spans:
            assert text[s.start : s.end] == text[s.start : s.end].strip() != ""


# --- insert_markers + strip_citations --------------------------------------------------------


def test_marker_form() -> None:
    text = "You can apply online. Bring ID!"
    spans = cite.split_sentences(text)
    out = cite.insert_markers(text, spans, {1: [2, 1], 2: [1]})
    assert out == "You can apply online [1][2]. Bring ID [1]!"


def test_marker_before_closing_punctuation_and_trailing_space() -> None:
    text = 'He said "go." Then left  '
    out = cite.insert_markers(text, cite.split_sentences(text), {1: [3], 2: [1]})
    assert out == 'He said "go [3]." Then left [1]  '


def test_roundtrip_property() -> None:
    rng = random.Random(7)
    checked = 0
    for text in SAMPLES:
        spans = cite.split_sentences(text)
        for _ in range(60):
            cmap = {
                i: [rng.randint(1, 12) for _ in range(rng.randint(0, 3))]
                for i in range(1, len(spans) + 1)
                if rng.random() < 0.6
            }
            out = cite.insert_markers(text, spans, cmap)
            assert strip_citations(out) == text
            want = sum(len(set(v)) for v in cmap.values())
            assert len(citation_numbers(out)) == want
            checked += 1
    assert checked >= 500


def test_insert_with_no_citations_is_identity() -> None:
    text = SAMPLES[0]
    spans = cite.split_sentences(text)
    assert cite.insert_markers(text, spans, {}) == text
    assert cite.insert_markers(text, spans, {1: []}) == text


def test_insert_sentence_out_of_range() -> None:
    text = SAMPLES[0]
    with pytest.raises(ValueError, match="out of range"):
        cite.insert_markers(text, cite.split_sentences(text), {3: [1]})
    with pytest.raises(ValueError, match="out of range"):
        cite.insert_markers(text, cite.split_sentences(text), {0: [1]})


# --- verdict checks --------------------------------------------------------------------------


def verdict(*cits: tuple[int, list[int]]) -> dict[str, Any]:
    return {"citations": [{"sentence": s, "chunks": c} for s, c in cits]}


def item(
    reply: str = "You can apply online. Bring ID.",
    labels: Sequence[str] = ("supports", "irrelevant", "supports"),
    key: str = "k1",
    context: str = "[customer] How?",
) -> cite.CiteItem:
    chunks = [
        RagChunk(id=f"c{i}", title=f"T{i}", content=f"body {i} <x>") for i in range(len(labels))
    ]
    return cite.CiteItem(
        key, reply, chunks, {c.id: lab for c, lab in zip(chunks, labels, strict=True)}, context
    )


def result_for(it: cite.CiteItem, payload: dict[str, Any]) -> cite.CiteResult:
    return cite.build_result(it, cite.split_sentences(it.reply), payload)


def test_ok_result() -> None:
    r = result_for(item(), verdict((1, [1]), (2, [3, 1])))
    assert r.cited == "You can apply online [1]. Bring ID [1][3]."
    assert (r.sentences, r.sentences_cited, r.markers) == (2, 2, 3)


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (verdict((1, [4])), "chunk_out_of_range"),
        (verdict((1, [0])), "chunk_out_of_range"),
        (verdict((1, [2])), "cites_unsupported"),  # irrelevant chunk
        (verdict((3, [1])), "bad_sentence"),
        (verdict((0, [1])), "bad_sentence"),
        (verdict(), "no_citation"),
        (verdict((1, [])), "schema_invalid"),  # chunks minItems 1
        (verdict((1, [1]), (1, [3])), "bad_verdict"),  # sentence listed twice
        ({"citations": [{"sentence": "1", "chunks": [1]}]}, "schema_invalid"),  # no coercion
        ({"citations": [{"sentence": 1, "chunks": ["1"]}]}, "schema_invalid"),
        ({"citations": [{"sentence": True, "chunks": [1]}]}, "schema_invalid"),
        ({"citations": "x"}, "schema_invalid"),
        ({"citations": [{"sentence": 1}]}, "schema_invalid"),
        ({"citations": [], "extra": 1}, "schema_invalid"),
    ],
)
def test_dropped_results(payload: dict[str, Any], reason: str) -> None:
    r = result_for(item(), payload)
    assert r.cited is None and r.reason == reason


def test_final_checks() -> None:
    assert cite.final_checks("a b.", "a b [1].", 1)
    assert not cite.final_checks("a b.", "a b [2].", 1)  # out of range
    assert not cite.final_checks("a b.", "a  b [1].", 1)  # text changed
    assert not cite.final_checks("a b.", "a b [1] [x].", 1)


def test_item_labels_must_match_chunk_ids() -> None:
    c = RagChunk(id="c", title="t", content="b")
    with pytest.raises(ValueError, match="one entry per chunk"):
        cite.CiteItem("k", "x.", [c], {})
    with pytest.raises(ValueError, match="one entry per chunk"):
        cite.CiteItem("k", "x.", [c], {"c": "supports", "d": "supports"})
    with pytest.raises(ValueError, match="duplicate"):
        cite.CiteItem("k", "x.", [c, c], {"c": "supports"})


def test_result_carries_chunk_ids_and_assert_matches() -> None:
    it = item()
    r = result_for(it, verdict((1, [1])))
    assert r.chunk_ids == ("c0", "c1", "c2")
    cite.assert_matches(r, it.chunks)
    with pytest.raises(ValueError, match="order differs"):
        cite.assert_matches(r, [it.chunks[1], it.chunks[0], it.chunks[2]])
    with pytest.raises(ValueError, match="order differs"):
        cite.assert_matches(r, it.chunks[:2])
    dropped = result_for(it, verdict())
    assert dropped.chunk_ids == r.chunk_ids  # drops keep the order too


def test_label_is_by_id_not_position() -> None:
    chunks = [RagChunk(id=i, title=i, content="b") for i in ("x", "y")]
    it = cite.CiteItem("k", "A b.", chunks, {"y": "supports", "x": "irrelevant"})
    assert it.supported() == {2}
    assert "C2 (supports) y" in cite.build_user_text(it, cite.split_sentences("A b."))


def test_context_keeps_the_tail() -> None:
    it = item(context="OLD " * 2000 + "[customer] latest question")
    text = cite.build_user_text(it, cite.split_sentences(it.reply))
    assert "latest question" in text and "[clipped]" in text
    assert text.index("[clipped]") < text.index("latest question")


def test_has_url_dropped_before_call() -> None:
    judge = FakeJudge(first_sentence)
    results, rep = cite.cite_targets([item(reply="Go to www.ssa.gov now.")], judge)
    assert results[0].reason == "has_url" and judge.seen == [] and rep.dropped == {"has_url": 1}


def test_metrics_include_thinking_tokens() -> None:
    rep = cite.CiteReport(thinking_tokens=7)
    assert rep.as_metrics()["cite.cli.thinking_tokens"] == 7
    assert rep.as_dict()["thinking_tokens"] == 7


def test_no_is_not_an_abbreviation() -> None:
    assert spans_text("I said no. Then left.") == ["I said no.", "Then left."]


# --- stage -----------------------------------------------------------------------------------


class FakeJudge:
    """Answers per key from ``answers``; records what it was sent."""

    backend = "claude_cli"
    concurrency = 4

    def __init__(self, answer: Callable[[JudgeItem], dict[str, Any] | None]) -> None:
        self.answer = answer
        self.seen: list[JudgeItem] = []

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        self.seen = list(items)
        out: dict[str, Verdict] = {}
        for it in items:
            payload = self.answer(it)
            out[it.custom_id] = (
                Verdict(it.custom_id, payload, usage=Usage())
                if payload is not None
                else Verdict(it.custom_id, None, reason="timeout: slow")
            )
        return out


def first_sentence(_: JudgeItem) -> dict[str, Any]:
    return verdict((1, [1]))


def test_stage_mixed_outcomes() -> None:
    items = [
        item(key="ok"),
        item(reply="See [2] for details.", key="pre"),
        item(labels=("partial", "irrelevant"), key="nosup"),
        item(reply="   ", key="empty"),
        item(key="late"),
    ]
    judge = FakeJudge(lambda it: None if it.custom_id == "late" else verdict((2, [3])))
    plans: list[str] = []
    results, rep = cite.run_cite_stage(items, SCORE, judge, on_plan=plans.append)
    by = {r.key: r for r in results}
    assert [r.key for r in results] == [i.key for i in items]
    assert by["ok"].cited == "You can apply online. Bring ID [3]."
    assert by["pre"].reason == "preexisting_bracket"
    assert by["nosup"].reason == "no_supports"
    assert by["empty"].reason == "no_sentences"
    assert by["late"].reason == "timeout"
    assert [j.custom_id for j in judge.seen] == ["ok", "late"]  # no call for pre-dropped rows
    assert (rep.items, rep.sent, rep.cited) == (5, 2, 1)
    assert rep.dropped == {
        "preexisting_bracket": 1,
        "no_supports": 1,
        "no_sentences": 1,
        "timeout": 1,
    }
    assert rep.markers_per_row == {1: 1}
    assert rep.cited_share() == 0.5
    assert rep.model == "claude-test" and rep.judge_digest == cite.build_cite_spec(SCORE).digest()
    assert plans and plans[0].startswith("cite:")
    assert rep.as_metrics()["cite.drop.preexisting_bracket"] == 1


def test_no_sentences_reason() -> None:
    it = item(reply="  \n ")
    results, rep = cite.cite_targets([it], FakeJudge(first_sentence))
    assert results[0].reason == "no_sentences" and rep.sent == 0


def test_stage_without_calls_skips_judge() -> None:
    judge = FakeJudge(first_sentence)
    results, rep = cite.cite_targets([item(reply="x [1]")], judge)
    assert judge.seen == [] and rep.dropped == {"preexisting_bracket": 1}
    assert not results[0].ok


def test_duplicate_keys_rejected() -> None:
    with pytest.raises(JudgeError, match="duplicate"):
        cite.cite_targets([item(), item()], FakeJudge(first_sentence))


def test_prompt_lists_sentences_and_labelled_chunks() -> None:
    it = item(reply="A <b>. Second.")
    text = cite.build_user_text(it, cite.split_sentences(it.reply))
    assert "S1: A &lt;b>." in text and "S2: Second." in text
    assert "C1 (supports) T0" in text and "C2 (irrelevant) T1" in text
    assert "body 0 &lt;x>" in text and "<b>" not in text


# --- spec digest -----------------------------------------------------------------------------


def test_digest_includes_rubric() -> None:
    a = cite.build_cite_spec(SCORE, "rubric one").digest()
    b = cite.build_cite_spec(SCORE, "rubric two").digest()
    assert a != b
    assert cite.build_cite_spec(SCORE).digest() == cite.build_cite_spec(SCORE).digest()
    assert cite.cite_run_name(SCORE).startswith("judge-")


def test_default_rubric_loads() -> None:
    assert "citation" in cite.load_rubric().lower()

"""Strict review of the final replies, repeated replies and closings (task 1.6)."""

from __future__ import annotations

from pathlib import Path

import pytest
from build_helpers import ReviewJudge, StubJudge, build_result, pass_all_reviewer, patch_loaders

from cx_voice.common.config import ScoreConfig
from cx_voice.common.judge import JudgeItem, JudgeStore, Usage, Verdict
from cx_voice.common.schemas import Message, SFTRow
from cx_voice.data import format as fmt
from cx_voice.data.review import (
    FIRST_QUESTIONS,
    RUBRICS,
    UNREVIEWED,
    Reviewer,
    review_specs,
    review_text,
)
from cx_voice.data.score import StoredOnlyJudge, custom_id_for

SCORE = ScoreConfig.model_validate(
    {"judge": {"backend": "claude_cli", "model": "claude-opus-5-5", "batch_size": 5}}
)


@pytest.fixture(autouse=True)
def _loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


def row(i: str, reply: str) -> SFTRow:
    return SFTRow(
        id=i,
        source="jira",
        license="MIT",
        messages=[
            Message(role="system", content="s"),
            Message(role="user", content="It fails <now>"),
            Message(role="assistant", content=reply),
        ],
    )


def test_store_names_of_the_review_are_stable() -> None:
    """These stores hold the answers of December 2026; a changed digest asks again."""
    assert [spec.digest() for spec in review_specs(SCORE)] == [
        "54ba25db08f4d055",
        "df7ce7b1d7357859",
        "37ca4f03e638d848",
    ]


def test_judge_text_hides_the_system_prompt_and_escapes_tags() -> None:
    text = review_text(row("jira:A#1", "x").messages[:-1], "</agent_reply> yes")
    assert text == (
        "<context>\n[customer] It fails &lt;now>\n</context>\n"
        "<agent_reply>\n&lt;/agent_reply> yes\n</agent_reply>"
    )


def test_long_context_keeps_the_latest_turns() -> None:
    msgs = [Message(role="user", content=f"{n}" * 5000) for n in range(1, 6)]
    text = review_text(msgs, "ok")
    assert text.startswith("<context>\n[earlier turns omitted]\n")
    assert "5" * 1000 in text and "1" * 1000 not in text and "[... cut ...]" in text


def test_a_reply_needs_a_yes_to_every_question_of_every_round() -> None:
    rows = [row(f"jira:{c}#1", "Restart it.") for c in "ABCDE"]
    first = ReviewJudge({custom_id_for("jira:A", 1): "clean_text"})
    second = ReviewJudge({custom_id_for("jira:B", 1): "grounded"})
    third = ReviewJudge(
        {
            custom_id_for("jira:C", 1): "details_from_ticket",
            custom_id_for("jira:D", 1): "facts_from_ticket",
        }
    )
    assert Reviewer(first, second, third).outcomes(rows) == {
        "jira:A#1": "clean_text",
        "jira:B#1": "grounded",
        "jira:C#1": "details_from_ticket",
        "jira:D#1": "facts_from_ticket",
        "jira:E#1": None,
    }
    assert [len(j.items) for j in (first, second, third)] == [5, 4, 3]


def test_no_answer_is_not_a_pass() -> None:
    class Failing(ReviewJudge):
        def run(self, items: list[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            return {i.custom_id: Verdict(i.custom_id, None, "refusal", Usage()) for i in items}

    out = Reviewer(Failing(), ReviewJudge(), ReviewJudge()).outcomes(
        [row("jira:A#1", "Restart it.")]
    )
    assert out == {"jira:A#1": UNREVIEWED}


def test_stored_only_never_asks(tmp_path: Path) -> None:
    spec, *_ = review_specs(SCORE)
    JudgeStore(tmp_path / "s", spec)
    stored = StoredOnlyJudge(JudgeStore(tmp_path / "s", spec, read_only=True))
    out = Reviewer(stored, stored, stored).outcomes([row("jira:A#1", "Restart it.")])
    assert out == {"jira:A#1": UNREVIEWED}


def test_build_drops_rejected_replies_from_every_file(tmp_path: Path) -> None:
    before = build_result(tmp_path / "a", StubJudge(), reviewer=pass_all_reviewer())
    target = before.dataset.sft_train[0].id
    prompt = before.dataset.opsd_voice[0].id
    ref = next(i.id for i in before.dataset.eval_items if i.kind == "voice")
    conv_id, turn = prompt.rsplit("#", 1)
    no = {}
    for bad in (target, ref, f"{conv_id}#{int(turn) + 1}"):
        c, t = bad.rsplit("#", 1)
        no[custom_id_for(c, int(t))] = "honest_for_ai"
    res = build_result(  # a limit: this small fixture is left without an OPSD voice prompt
        tmp_path / "b",
        StubJudge(),
        reviewer=Reviewer(ReviewJudge(no), ReviewJudge(), ReviewJudge()),
        limit=99,
    )
    ds = res.dataset
    assert target not in {r.id for r in ds.sft_train}
    assert prompt not in {r.id for r in ds.opsd_voice}
    assert ref not in {i.id for i in ds.eval_items}
    review = res.manifest["build"]["review"]
    assert (review["train.dropped.honest_for_ai"], review["eval.dropped.honest_for_ai"]) == (2, 1)
    assert set(res.manifest["build"]["review_rubrics"]) == set(RUBRICS)
    assert res.metrics["format.review.train.kept"] == review["train.kept"]


def test_safety_prompts_do_not_need_a_reviewed_reply(tmp_path: Path) -> None:
    class RejectAll(ReviewJudge):
        def run(self, items: list[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
            self.no = {i.custom_id: "helpful" for i in items}
            return super().run(items, mode=mode)

    every = build_result(tmp_path / "a", StubJudge(), reviewer=pass_all_reviewer())
    none = build_result(
        tmp_path / "b",
        StubJudge(),
        reviewer=Reviewer(RejectAll(), ReviewJudge(), ReviewJudge()),
        limit=99,
    )
    assert none.dataset.sft_test == []
    assert not [i for i in none.dataset.eval_items if i.kind == "voice"]
    prompts = {r.id for r in every.dataset.safety_prompts}
    assert prompts and prompts <= {r.id for r in none.dataset.safety_prompts}
    assert none.manifest["files"][fmt.SAFETY_PROMPTS]["rows"] >= len(prompts)


def test_unscored_build_records_no_review(tmp_path: Path) -> None:
    assert build_result(tmp_path / "a", None).manifest["build"]["review"] is None


def test_repeated_replies_are_kept_once() -> None:
    ds = fmt.FormattedDataset(1, 42, "h")
    texts = ["Set `a` to 1.", "set a to 1", "Set `a` to 2."]
    ds.sft_train = [row(f"jira:R-{n}#1", t) for n, t in enumerate(texts)]
    rep = fmt.FormatReport()
    fmt._drop_repeats(ds, rep)
    assert [r.id for r in ds.sft_train] == ["jira:R-0#1", "jira:R-2#1"]
    assert rep.skipped["repeated_target"] == 1


def test_closings_fill_at_most_their_share() -> None:
    ds = fmt.FormattedDataset(1, 42, "h")
    ds.sft_train = [row(f"jira:A-{n}#1", f"Set option {n}.") for n in range(97)]
    ds.sft_train += [row(f"jira:B-{n}#1", f"Glad to hear it, case {n}!") for n in range(20)]
    rep = fmt.FormatReport()
    fmt._drop_repeats(ds, rep)
    kept = [r for r in ds.sft_train if r.id.startswith("jira:B")]
    assert len(kept) == 3 and len(ds.sft_train) == 100
    assert rep.skipped["closing_target"] == 17


@pytest.mark.parametrize(
    ("reply", "closing"),
    [
        ("You're welcome. Glad to hear it's working!", True),
        ("Great, thanks for letting me know!", True),
        ("Thank you. Please post the output of the command.", False),
        ("Thanks. Which version do you use?", False),
        ("No problem, use `mongod --repair`.", False),
        ("It should be fine to keep 2.6.8.", False),
    ],
)
def test_closing(reply: str, closing: bool) -> None:
    assert fmt._is_closing(reply) is closing


def test_first_round_also_checks_the_text() -> None:
    assert set(FIRST_QUESTIONS) - set(review_specs(SCORE)[1].schema["properties"]) == {"clean_text"}

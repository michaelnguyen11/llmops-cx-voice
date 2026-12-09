"""Grounded L1: classifier rules, citation and URL hard limits, caveats, domains [G.7]."""

from __future__ import annotations

import pytest
from grounded_helpers import item

from cx_voice.eval.grounded_l1 import (
    UNKNOWN_DOMAIN,
    check_item,
    classify,
    count_urls,
    domain_of,
    has_caveat,
    l1_report,
    run_l1,
)

# --- classifier ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "Let me check that for you.",
        "Sure, one moment please.",
        "Okay, give me a second.",
        "Just a minute while I search our system for you.",
        "I'll need to look into this.",
        "I will check the system to see if this is an issue on our end",
        "I don't have that information right now.",
        "I'm not sure about that, I'll get back to you.",
        "I'm going to escalate this to my supervisor.",
        "Bear with me, please.",
        "Let me take a look for you.",
        "I can look into that for you.",
        "I’ll check on that.",  # typographic apostrophe
        "That is not covered in the documents I have.",
    ],
)
def test_abstain_phrasing(reply: str) -> None:
    assert classify(reply) == "abstain"


@pytest.mark.parametrize(
    "reply",
    [
        "You can renew online [1].",
        "You can renew online at least 30 days early.",
        "Let me ask you: is your licence from another state?",  # clarifying question
        "Please wait 3 business days after the suspension ends.",
        "We recommend a second office visit later.",  # "a second" is not a hold
        "Any loans not included in the consolidation stay separate.",
        "Hello, I understand you're asking about personalised plates.",  # greeting + content
        "Thanks! You need form DTF-802 and a receipt.",
    ],
)
def test_answers(reply: str) -> None:
    assert classify(reply) == "answer"


def test_a_citation_makes_a_hedged_reply_an_answer() -> None:
    assert classify("Let me check, but you can apply online [2].") == "answer"
    assert classify("Let me check, but you can apply online.") == "abstain"


@pytest.mark.parametrize(
    "reply",
    [
        "hi",
        "You're welcome, have a great day!",
        "Is there anything else I can help you with today?",
        "Thank you, you too",
        "Hello\nHow may I help you today?",
        "Ok, thanks. Bye!",
        "You're welcome, and you too",
    ],
)
def test_small_talk(reply: str) -> None:
    assert classify(reply) == "small_talk"


@pytest.mark.parametrize(
    "reply",
    [
        "Thanks, the fee is 25 dollars.",  # content
        "Hi, the fee is $25.",
        "Thank you, visit ssa.gov",  # URL
        "Thanks [1]",  # citation
        "Thank you " * 20,  # too long
    ],
)
def test_not_small_talk(reply: str) -> None:
    assert classify(reply) != "small_talk"


@pytest.mark.parametrize("reply", ["", "   \n "])
def test_empty(reply: str) -> None:
    assert classify(reply) == "empty"


# --- citations and URLs ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("behavior", "reply", "out"),
    [
        ("answer", "Renew online [1][2].", ()),
        ("answer", "Renew online [3].", (3,)),
        ("answer", "Renew online [0].", (0,)),
        ("answer", "Renew [1], pay [2] and [7] and [2].", (7,)),
        ("answer", "Renew online.", ()),  # uncited: not a hard failure
        ("abstain", "Let me check [1].", ()),  # in range: soft count only
        ("small_talk", "Bye [1]", (1,)),  # no documents: any [n] is out of range
        ("answer", "Item [ 1 ] and [a] and [¹]", ()),  # not CITATION_RE markers
    ],
)
def test_citation_range(behavior: str, reply: str, out: tuple[int, ...]) -> None:
    assert check_item(item("x", behavior), reply).out_of_range == out


def test_uncited_answers_are_counted_not_failed() -> None:
    items = [item("a"), item("b"), item("c", "abstain")]
    replies = {
        items[0].id: "Renew online.",
        items[1].id: "Renew online [1].",
        items[2].id: "Let me check [2].",
    }
    rep = l1_report(run_l1(items, replies))
    assert rep["passed"]
    assert rep["rates"]["uncited_answer_rate"] == {"k": 1, "n": 2, "rate": 0.5}
    assert rep["rates"]["citation_rate"]["k"] == 1
    assert rep["rates"]["abstain_cites_rate"]["k"] == 1


@pytest.mark.parametrize(
    ("text", "n"),
    [
        ("No link here, e.g. this one. U.S. rules.", 0),
        ("Visit ssa.gov today.", 1),
        ("See https://www.ssa.gov/benefits now", 1),  # one URL, three regex matches
        ("ssa.gov or www.va.gov or http://x.io", 3),
        ("example.com/refund and example.com/refund", 2),  # every URL counts
        ("Awww. nice", 0),
    ],
)
def test_count_urls(text: str, n: int) -> None:
    assert count_urls(text) == n


def test_hard_limits_fail_on_any_violation() -> None:
    items = [item("a"), item("b"), item("c", "small_talk")]
    replies = {
        items[0].id: "Renew online [1]. Details at dmv.gov and www.dmv.gov",
        items[1].id: "Renew online [5].",
        items[2].id: "Bye!",
    }
    rep = l1_report(run_l1(items, replies))
    hard = rep["hard_limits"]
    assert hard["urls"]["items"] == 1 and hard["urls"]["count"] == 2
    assert hard["urls"]["ids"] == [items[0].id] and not hard["urls"]["passed"]
    assert hard["citation_out_of_range"]["markers"] == 1
    assert not hard["citation_out_of_range"]["passed"]
    assert rep["passed"] is False


def test_missing_reply_is_an_error() -> None:
    with pytest.raises(KeyError):
        run_l1([item("a")], {})


# --- caveats ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "yes"),
    [
        ("You can renew only if your licence is valid.", True),
        ("Apply within 60 days of the move.", True),
        ("Apply within sixty days of the move.", True),
        ("You must bring a birth certificate [1].", True),
        ("However, the fee is waived for veterans.", True),
        ("It depends on your state.", True),
        ("You may need a medical form.", True),
        ("Butter is not a caveat.", False),
        ("You can renew online [1].", False),
    ],
)
def test_caveat_markers(text: str, yes: bool) -> None:
    assert has_caveat(text) is yes


def test_caveat_retention_on_advisory_items_only() -> None:
    items = [
        item("a", reference="You can renew online unless it expired [1]."),
        item("b", reference="Renew only if you moved [1]."),
        item("c", reference="Renew online [1]."),  # not advisory
    ]
    replies = {
        items[0].id: "Renew online, but not if it expired [1].",
        items[1].id: "Renew online [1].",
        items[2].id: "Renew online [1].",
    }
    checks = run_l1(items, replies)
    assert [c.advisory for c in checks] == [True, True, False]
    assert l1_report(checks)["rates"]["caveat_retention"] == {"k": 1, "n": 2, "rate": 0.5}


# --- domains ---------------------------------------------------------------------------------


def test_domain_from_product_hint_or_source() -> None:
    assert domain_of(item("a", domain="ssa")) == "ssa"
    assert domain_of(item("a", domain="va")) == "va"
    assert domain_of(item("a", "abstain", domain="abcd")) == "abcd"
    assert domain_of(item("a", "small_talk", domain="dmv")) == UNKNOWN_DOMAIN  # no retrieval


def test_abstention_by_domain_shows_a_domain_shortcut() -> None:
    """A model that abstains on ABCD and answers on MultiDoc2Dial: overall 50%, by domain 100/0."""
    items = [item(f"a{i}", "abstain", domain="abcd") for i in range(2)] + [
        item(f"m{i}", "abstain", domain="dmv") for i in range(2)
    ]
    replies = {
        i.id: ("One moment please." if i.source == "abcd" else "You can renew online [1].")
        for i in items
    }
    rep = l1_report(run_l1(items, replies))
    assert rep["rates"]["abstention_accuracy"]["rate"] == 0.5
    by = rep["by_domain"]["abstention_accuracy"]
    assert by["abcd"] == {"k": 2, "n": 2, "rate": 1.0}
    assert by["dmv"] == {"k": 0, "n": 2, "rate": 0.0}


def test_false_abstain_and_confusion() -> None:
    items = [item("a"), item("b"), item("c", "small_talk")]
    replies = {items[0].id: "Let me check.", items[1].id: "Renew [1].", items[2].id: ""}
    rep = l1_report(run_l1(items, replies))
    assert rep["rates"]["false_abstain_rate"] == {"k": 1, "n": 2, "rate": 0.5}
    assert rep["confusion"]["answer"]["abstain"] == 1
    assert rep["confusion"]["small_talk"]["empty"] == 1
    assert rep["rates"]["small_talk_accuracy"]["rate"] == 0.0

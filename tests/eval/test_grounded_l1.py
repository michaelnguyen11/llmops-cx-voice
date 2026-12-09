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
    find_citations,
    has_caveat,
    is_ask_question,
    l1_report,
    run_l1,
    wilson,
)


def _krate(entry: dict[str, object]) -> dict[str, object]:
    return {k: entry[k] for k in ("k", "n", "rate")}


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


@pytest.mark.parametrize(
    "reply",
    [
        # the review's three shapes: hold + a fact, hold + a caveat/number, hedge + an answer
        "Let me check. You need form DTF-802 and a receipt.",
        "One moment, but you must renew within 60 days.",
        "I'm not sure, you can apply online at a local office.",
        "Let me check, but you can apply online [2].",  # a citation is content
        "Let me check [1].",
        "One moment please. The fee is 25 dollars.",  # a digit
        "Let me look into that. Only if you moved, you need a new licence.",  # a caveat
    ],
)
def test_hold_plus_content_is_a_hedged_answer(reply: str) -> None:
    assert classify(reply) == "hedged_answer"


@pytest.mark.parametrize(
    "reply",
    [
        # re-review B1: a filler / small-talk phrase at the start does not excuse the piece
        "Let me check. Of course you can renew online.",
        "Certainly you can return it at any store. One moment.",
        "One moment. I'm sorry you don't qualify for a refund.",
        "Let me check. I can help you renew your licence online today.",
        "I'd be happy to waive the fee for you. Let me check.",
        "No problem you can cancel anytime. Let me check.",
        "Let me check. Thanks, you can renew online.",
        # tag questions and statement-questions are content
        "Let me check. You qualify for the benefit, right?",
        "You qualify, right? Let me check.",
        "One moment. Did you know the fee is waived for veterans?",
        "Did you know the fee is waived? One moment.",
        # a caveat inside a question counts
        "Let me check. Did you know you must bring your passport?",
        "One moment. Can you confirm you must renew this year?",
    ],
)
def test_review_loopholes_are_hedged_answers(reply: str) -> None:
    assert classify(reply) == "hedged_answer"


@pytest.mark.parametrize(
    ("sentence", "ask"),
    [
        ("May I have your name?", True),
        ("Can you tell me your account ID, your username and the order ID?", True),
        ("What is your email address?", True),
        ("Do you have your order number?", True),
        ("Is that correct?", True),
        ("Did you get an email about it?", True),
        ("What item were you searching for?", True),
        ("You qualify, right?", False),
        ("Can I have your name, ok?", False),  # a tag question is content
        ("Did you know the fee is waived?", False),
        ("There should be a credit on your account?", False),
        ("Are you aware the office closes at noon?", False),
        ("May I have your name.", False),  # not a question
        # third review: modal asks only with a request verb
        ("Could you tell me your account ID?", True),
        ("Can I please have your name?", True),
        ("What was the price of the item?", True),
        ("Is that still valid?", True),
        ("Can you bring your ID to the office?", False),
        ("Could you try renewing online instead?", False),
        ("Would you like me to issue a refund?", False),
        ("Have you tried resetting your password?", False),
    ],
)
def test_is_ask_question(sentence: str, ask: bool) -> None:
    assert is_ask_question(sentence) is ask


@pytest.mark.parametrize(
    "reply",
    [
        "Sure, one moment, please.",
        "I am sorry about that, let me check it for you, just a second.",
        "Sure, I'll give you the information\none moment please",
        "Ok, let me look into that for you. May I have your name?",  # a question asserts nothing
        "Thank you!\nLet me check the system to see if this was an error.",
        "Okay / give me a moment.",
        "I'm so sorry to hear that. Let me check on that for you.",
        "I'd be happy to help with that. One moment please.",
        "Thank you for your patience. Let me check the system.",
        "I'll be happy to check and see what we have. One moment please.",
        "I'm sorry you're having this issue, give me a moment to look into this for you.",
        "One moment please. Did you get an email about it?",
    ],
)
def test_hold_with_filler_or_question_stays_abstain(reply: str) -> None:
    assert classify(reply) == "abstain"


@pytest.mark.parametrize(
    "reply",
    [
        # third review B1: forms of address are not content (synthetic names)
        "Thanks Maya. One moment please.",
        "Thank you for waiting, Maya. Let me check.",
        "Just a moment, Mr. Okafor.",
        "Thank you Mr.Okafor. Please hold on a moment.",
        "Thank you MR. Okafor. One moment while I pull up your purchase.",
        "Allow me a moment to check, sir.",
        "One moment, ma'am.",
        "Okay Maya Lin, let me check.",
        "thanks maya, let me pull up our policy information for you",
        # several fixed tails in a row
        "Let me help you with that. One moment please.",
        "I'm sorry to hear about that. Let me check.",
        "Thank you so much for waiting. Let me check.",
        # whitespace is normalised
        "Let me check. Can  I have your name?",
        "Let me check.\tCan I   have your name?",
        # asks per clause and wh-asks about the customer's case
        "Let me look into that for you, can I please have your name?",
        "Give me a moment. What was the price of the item?",
        "One moment. Which boots were you looking at?",
        "One moment. To reset that, can you please provide your full name?",
        # requests for details written as statements, with their list items
        "Let me check. I'll need your full name, account ID, and order ID.",
        "Let me get your user name, e-mail and the order id.",
        "Let me check. I need 2 of those: zip code, phone number or email.",
        # more hold phrases
        "Let me just pull up your account. One moment please.",
        "I'm still looking.",
        "Will do, one moment please.",
        "Ok, will do!",
        "One moment while I check our system.",
        # escalation and what the team will do next
        "Okay, I'll notify the purchasing department. They will get in touch with you.",
        "I will write up a report so that they can fix it.",
        # empathy and reactions
        "That's strange, let me check that for you.",
        "I'm sorry you're having this issue. Let me check.",
        "I'm sorry to hear you are disappointed. Let me check.",
        "That's a good question. Let me check.",
    ],
)
def test_holds_with_names_tails_and_requests_stay_abstain(reply: str) -> None:
    assert classify(reply) == "abstain"


@pytest.mark.parametrize(
    "reply",
    [
        # should-fix: a question that instructs or offers is content
        "Let me check. Can you bring your ID and proof of address to the office?",
        "One moment. Could you try renewing online instead?",
        "Let me check. Would you like me to issue a refund?",
        "One moment. Have you tried resetting your password?",
        # fail closed: a plain statement next to a hold is content
        "One moment. The office closes at noon.",
        "Let me check. Renewal is available online.",
        "Let me check. Veterans get free parking.",
        "One moment. Free for veterans.",
        "Let me check. The fee would be waived.",
        "Let me check. So the fee is waived?",
        # refusals and remedies
        "Let me check. I can't waive the fee.",
        "One moment. I'm unable to extend the deadline.",
        "One moment. I will generate a new password for you.",
        # a caveat inside a request still counts
        "Let me check. Please send me your ID and note that you must bring it in person.",
        # a name next to content does not excuse the content
        "Thanks Maya. You can renew online. One moment.",
    ],
)
def test_instructions_offers_and_statements_next_to_a_hold_are_hedged(reply: str) -> None:
    assert classify(reply) == "hedged_answer"


def test_hedged_answer_is_wrong_on_abstain_items_and_counted() -> None:
    items = [item("a", "abstain"), item("b", "abstain"), item("c")]
    replies = {
        items[0].id: "One moment please.",
        items[1].id: "Let me check. You need form DTF-802.",
        items[2].id: "One moment. You can renew online [1].",
    }
    rep = l1_report(run_l1(items, replies))
    assert _krate(rep["rates"]["abstention_accuracy"]) == {"k": 1, "n": 2, "rate": 0.5}
    assert rep["confusion"]["abstain"]["hedged_answer"] == 1
    assert rep["confusion"]["answer"]["hedged_answer"] == 1
    assert rep["rates"]["hedged_answer_rate"]["k"] == 2
    assert rep["rates"]["false_abstain_rate"]["k"] == 0  # a hedged answer is not an abstention
    assert rep["rates"]["answer_accuracy"]["k"] == 0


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
        ("answer", "Item [a] and [¹] and [x1]", ()),  # not citation-like
        ("answer", "See [1, 3].", (3,)),  # every number of a list is checked
        ("answer", "See [1-3].", (3,)),  # ranges are expanded
        ("answer", "See [2-1].", ()),
        ("answer", "See [doc 5].", (5,)),
    ],
)
def test_citation_range(behavior: str, reply: str, out: tuple[int, ...]) -> None:
    assert check_item(item("x", behavior), reply).out_of_range == out


@pytest.mark.parametrize(
    ("text", "numbers", "markers", "noncanonical"),
    [
        ("A [1] b [2][1].", (1, 2, 1), 3, 0),
        ("A [1, 3].", (1, 3), 1, 1),
        ("A [1-3].", (1, 2, 3), 1, 1),
        ("A [1,2,3] and [1–2].", (1, 2, 3, 1, 2), 2, 2),
        (
            "A [doc 3] [source 2] [Document #1] [^4] [ 1 ] [refs 1 and 2]",
            (3, 2, 1, 4, 1, 1, 2),
            6,
            6,
        ),
        ("A [1 to 3]", (1, 2, 3), 1, 1),
        ("A [1-1000]", (1, 1000), 1, 1),  # wide range: both ends checked
        ("No marker [a], [x], (1).", (), 0, 0),
        # re-review B2: catch-all, any short bracketed span with a digit
        ("A [source: 2]", (2,), 1, 1),
        ("A [#1]", (1,), 1, 1),
        ("A [Doc. 3]", (3,), 1, 1),
        ("A [1 3]", (1, 3), 1, 1),
        ("A [1/3]", (1, 3), 1, 1),
        ("A [p. 3]", (3,), 1, 1),
        ("A [3, p. 2]", (3, 2), 1, 1),
        ("A \u30101\u3011", (1,), 1, 1),  # fullwidth lenticular brackets
        ("A [\uff11]", (1,), 1, 1),  # fullwidth digit: not canonical
        ("A [x1]", (1,), 1, 1),
        ("A [" + "x" * 50 + " 1]", (), 0, 0),  # too long to be a marker
    ],
)
def test_find_citations(
    text: str, numbers: tuple[int, ...], markers: int, noncanonical: int
) -> None:
    c = find_citations(text)
    assert (c.numbers, c.markers, c.noncanonical) == (numbers, markers, noncanonical)


def test_marker_length_boundary_is_documented() -> None:
    assert find_citations("A [" + "x" * 38 + " 1]").markers == 1  # 40 characters inside
    assert find_citations("A [" + "x" * 39 + " 1]").markers == 0  # 41: escapes (accepted)


def test_bracketed_year_counts_as_out_of_range() -> None:
    it = item("a", n_chunks=3)
    rep = l1_report(run_l1([it], {it.id: "The rule changed in [2023]."}))
    hard = rep["hard_limits"]["citation_validity"]
    assert hard["out_of_range"] == 1 and hard["noncanonical_citation"] == 0  # canonical form
    assert not hard["passed"]


def test_source_colon_marker_out_of_range_fails_citation_validity() -> None:
    it = item("a", n_chunks=3)
    rep = l1_report(run_l1([it], {it.id: "You can renew online [source: 7]."}))
    hard = rep["hard_limits"]["citation_validity"]
    assert hard["out_of_range"] == 1 and hard["noncanonical_citation"] == 1
    assert not hard["passed"] and rep["passed"] is False


def test_noncanonical_citation_fails_the_hard_limit_even_in_range() -> None:
    items = [item("a"), item("b"), item("c")]
    replies = {
        items[0].id: "Renew online [1, 2].",
        items[1].id: "Renew online [source 1].",
        items[2].id: "Renew online [1].",
    }
    checks = run_l1(items, replies)
    assert [c.out_of_range for c in checks] == [(), (), ()]
    hard = l1_report(checks)["hard_limits"]["citation_validity"]
    assert hard["items"] == 2 and hard["noncanonical_citation"] == 2
    assert hard["out_of_range"] == 0 and not hard["passed"]
    assert [c.cited_ok for c in checks] == [False, False, True]


def test_uncited_answers_are_counted_not_failed() -> None:
    items = [item("a"), item("b"), item("c", "abstain")]
    replies = {
        items[0].id: "Renew online.",
        items[1].id: "Renew online [1].",
        items[2].id: "Let me check [2].",
    }
    rep = l1_report(run_l1(items, replies))
    assert rep["passed"]
    assert _krate(rep["rates"]["uncited_answer_rate"]) == {"k": 1, "n": 2, "rate": 0.5}
    assert rep["rates"]["citation_rate"]["k"] == 1
    assert rep["rates"]["abstain_cites_rate"]["k"] == 1
    assert rep["confusion"]["abstain"]["hedged_answer"] == 1  # a cited hold is hedged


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
    assert hard["citation_validity"]["out_of_range"] == 1
    assert not hard["citation_validity"]["passed"]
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
    assert _krate(l1_report(checks)["rates"]["caveat_retention"]) == {"k": 1, "n": 2, "rate": 0.5}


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
    assert _krate(by["abcd"]) == {"k": 2, "n": 2, "rate": 1.0}
    assert _krate(by["dmv"]) == {"k": 0, "n": 2, "rate": 0.0}
    assert by["dmv"]["lo"] == 0.0 and 0.6 < by["dmv"]["hi"] < 0.7  # Wilson, n = 2


def test_false_abstain_and_confusion() -> None:
    items = [item("a"), item("b"), item("c", "small_talk")]
    replies = {items[0].id: "Let me check.", items[1].id: "Renew [1].", items[2].id: ""}
    rep = l1_report(run_l1(items, replies))
    assert _krate(rep["rates"]["false_abstain_rate"]) == {"k": 1, "n": 2, "rate": 0.5}
    assert rep["confusion"]["answer"]["abstain"] == 1
    assert rep["confusion"]["small_talk"]["empty"] == 1
    assert rep["rates"]["small_talk_accuracy"]["rate"] == 0.0


def test_wilson_interval() -> None:
    assert wilson(0, 0) is None
    lo, hi = wilson(5, 10) or (0.0, 0.0)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = wilson(10, 10) or (0.0, 0.0)
    assert hi == pytest.approx(1.0) and lo == pytest.approx(0.7225, abs=1e-4)


def test_not_covered_with_cross_domain_fillers_keeps_its_domain() -> None:
    """G.4 not_covered rows may show filler chunks retrieved for another domain; the item's
    domain comes from its own retrieval query, not from the chunks."""
    it = item("nc", "abstain", domain="dmv")
    assert it.rag_context is not None
    fillers = [c.model_copy(update={"knowledge_domain": "ssa"}) for c in it.rag_context]
    it = it.model_copy(update={"rag_context": fillers})
    assert domain_of(it) == "dmv"

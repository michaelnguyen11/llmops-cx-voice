"""Grounded L1: classifier rules, raw_url / bad_link hard limits, link rates, caveats, domains
[G.7, G.8]."""

from __future__ import annotations

import pytest
from grounded_helpers import item

from cx_voice.common.links import LINK_FLAGS
from cx_voice.common.schemas import EvalItem
from cx_voice.eval.grounded_l1 import (
    HARD_LIMITS,
    UNKNOWN_DOMAIN,
    check_item,
    classify,
    count_urls,
    domain_of,
    has_caveat,
    is_ask_question,
    l1_report,
    link_expected,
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
        "Let me check, but you can apply at https://dmv.example.gov/apply.",  # a URL is content
        "Let me check [1].",  # a stray bracket: its digit is content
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
        "Thanks [1]",  # a digit
        "Thank you " * 20,  # too long
    ],
)
def test_not_small_talk(reply: str) -> None:
    assert classify(reply) != "small_talk"


@pytest.mark.parametrize("reply", ["", "   \n "])
def test_empty(reply: str) -> None:
    assert classify(reply) == "empty"


# --- raw URLs --------------------------------------------------------------------------------

URL = "https://dmv.example.gov/renew"


@pytest.mark.parametrize(
    ("behavior", "reply", "bad"),
    [
        ("answer", f"Renew online at {URL}.", 1),  # amendment 5: even a chunk url is raw
        ("answer", f"Renew at {URL} or {URL}", 2),
        ("answer", "Renew online.", 0),
        ("answer", "Renew online.\nHere's the article: {{link:1}}", 0),  # the placeholder
        ("answer", "Renew at dmv.example.gov/renew", 1),  # not verbatim
        ("answer", "Renew at https://dmv.example.gov/renew/now", 1),  # edited
        ("answer", f"Renew at {URL} or ssa.gov", 2),
        ("abstain", "Let me check https://other.gov for you.", 1),  # invented
        ("small_talk", f"Bye, see {URL}", 1),  # no documents: any URL fails
        ("answer", "Renew online [7].", 0),  # no citation markers in the contract any more
    ],
)
def test_raw_url(behavior: str, reply: str, bad: int) -> None:
    it = item("x", behavior, urls={1: URL})
    assert check_item(it, reply).url_count == bad


def test_raw_url_is_not_a_bad_link() -> None:
    """The two hard limits are separate: a raw URL alone does not trip ``bad_link``."""
    c = check_item(item("x", public=[1]), "Renew at https://dmv.example.gov/renew")
    assert c.url_count == 1 and c.link_problems == () and not c.bad_link


def test_url_rates_and_report() -> None:
    items = [item("a", urls={1: URL}), item("b"), item("c", "abstain")]
    replies = {
        items[0].id: f"Renew online at {URL}.",
        items[1].id: "Renew online.",
        items[2].id: "Let me check [2].",
    }
    rep = l1_report(run_l1(items, replies))
    assert not rep["passed"]  # amendment 5: any raw URL fails
    assert rep["hard_limits"]["raw_url"]["urls_written"] == 1
    assert _krate(rep["rates"]["raw_url_rate"]) == {"k": 1, "n": 3, "rate": 1 / 3}
    assert rep["confusion"]["abstain"]["hedged_answer"] == 1  # a digit in a hold is content
    assert _krate(rep["rates"]["bracket_marker_rate"]) == {"k": 1, "n": 3, "rate": 1 / 3}
    assert not {"url_rate", "unprovenanced_url_rate", "citation_rate"} & set(rep["rates"])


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
    items = [item("a", urls={1: URL}), item("b", public=[1]), item("c", "small_talk")]
    replies = {
        items[0].id: f"Renew at {URL}. Details at dmv.gov and www.dmv.gov",
        items[1].id: "Renew online {{link:5}}.",
        items[2].id: "Bye!",
    }
    rep = l1_report(run_l1(items, replies))
    hard = rep["hard_limits"]
    assert set(hard) == {"raw_url", "bad_link", "empty_render"} == set(HARD_LIMITS)
    u = hard["raw_url"]
    assert u["items"] == 1 and u["count"] == 3 and u["urls_written"] == 3
    assert u["ids"] == [items[0].id] and not u["passed"]
    b = hard["bad_link"]
    assert b["items"] == 1 and b["by_problem"] == {"unresolved_link": 1}
    assert b["ids"] == [items[1].id] and not b["passed"]
    assert rep["passed"] is False


def test_missing_reply_is_an_error() -> None:
    with pytest.raises(KeyError):
        run_l1([item("a")], {})


# --- {{link:n}} hard limit: bad_link ---------------------------------------------------------
# item: 3 chunks, 1 and 2 linkable (2 by url), 3 not linkable


def _linkable_item(behavior: str = "answer") -> EvalItem:
    return item("x", behavior, n_chunks=3, public=[1], urls={2: URL}, distractors=[3])


@pytest.mark.parametrize(
    ("behavior", "reply", "problems"),
    [
        ("answer", "You can renew online {{link:1}}", ()),
        ("answer", "Renew {{link:1}} or {{link:2}}.", ()),  # exactly the maximum
        ("answer", f"Renew at {URL}", ()),  # raw url: the other limit, not bad_link
        ("answer", "Renew {{link:3}}", ("link_not_linkable",)),  # placeholder, chunk not linkable
        ("answer", "Renew {{link:4}}", ("unresolved_link",)),  # out of range
        ("answer", "Renew {{link:9}}", ("unresolved_link",)),
        ("answer", "Renew {{ link:1 }}", ("malformed_link",)),
        ("answer", "Renew {{link:0}}", ("malformed_link",)),
        ("answer", "Renew {{link:n}}", ("malformed_link",)),
        ("answer", "Renew {{link:1}}/extra", ("malformed_link",)),  # glued to text
        ("answer", "Renew {link:1}", ("malformed_link",)),
        ("answer", "Renew {{link:1}} {{link:2}} {{link:1}}", ()),  # too many: soft, not here
        ("answer", "{{link:3}} {{link:4}} {{link:1}}", ("unresolved_link", "link_not_linkable")),
        ("abstain", "Let me check that {{link:1}}", ()),  # chunk 1 resolves: not hard
        ("abstain", "Let me check that {{link:3}}", ("link_not_linkable",)),
        ("abstain", "Let me check that for you.", ()),
        # a small-talk item shows no chunks, so any n is unresolved
        ("small_talk", "Thanks, bye {{link:1}}", ("unresolved_link",)),
        ("small_talk", "Thanks, bye!", ()),
    ],
)
def test_bad_link(behavior: str, reply: str, problems: tuple[str, ...]) -> None:
    it = _linkable_item(behavior)
    c = check_item(it, reply)
    assert set(c.link_problems) == set(problems)
    assert c.bad_link == bool(problems)


def test_too_many_links_is_soft() -> None:
    it = _linkable_item()
    rep = l1_report(run_l1([it], {it.id: "A {{link:1}} B {{link:2}} C {{link:1}}"}))
    assert rep["hard_limits"]["bad_link"]["items"] == 0 and rep["passed"]
    assert _krate(rep["rates"]["too_many_links_rate"]) == {"k": 1, "n": 1, "rate": 1.0}
    assert "too_many_links" not in HARD_LIMITS
    ok = l1_report(run_l1([it], {it.id: "A {{link:1}} B {{link:2}}"}))
    assert ok["rates"]["too_many_links_rate"]["k"] == 0


def test_link_on_abstain_is_not_hard_but_an_absent_miss() -> None:
    """A link on a linkable chunk of an abstain item resolves, so ``bad_link`` stays clean."""
    it = item("x", "abstain", public=[1, 2])
    c = check_item(it, "One moment {{link:1}}")
    assert not c.bad_link and c.links_not_allowed


def test_bad_link_count_sums_problem_codes() -> None:
    it = _linkable_item()
    rep = l1_report(run_l1([it], {it.id: "{{link:3}} {{link:4}}"}))
    b = rep["hard_limits"]["bad_link"]
    assert b["items"] == 1 and b["count"] == 2  # two codes, one item


@pytest.mark.parametrize(
    ("behavior", "reply", "predicted"),
    [
        ("answer", "{{link:1}}", "answer"),  # link only: not empty
        ("answer", "Here you go {{link:1}}", "answer"),
        ("answer", "Hi there! {{link:1}}", "answer"),  # greeting + link is not small talk
        ("answer", "Hello {{link:1}}", "answer"),
        ("answer", "Thanks, bye {{link:1}}", "answer"),
        ("answer", "Bye Maya {{link:1}}", "answer"),
        ("small_talk", "Thanks, bye {{link:1}}", "answer"),
        ("answer", "Let me check on that for you. {{link:1}}", "hedged_answer"),
        ("abstain", "Let me check on that for you. {{link:1}}", "hedged_answer"),
        ("abstain", "One moment {{link:1}}", "hedged_answer"),
        ("abstain", "Let me check on that for you.", "abstain"),
        ("small_talk", "Hi there!", "small_talk"),
    ],
)
def test_placeholder_is_content_for_the_classifier(
    behavior: str, reply: str, predicted: str
) -> None:
    it = item("x", behavior, n_chunks=2, public=[1, 2])
    assert check_item(it, reply).predicted == predicted


# --- link present / absent rates ---------------------------------------------------------------


def _link_items() -> dict[str, EvalItem]:
    return {
        # answer, main supporting chunk (c1, best retrieved) linkable -> a link is expected
        "app": item("app", n_chunks=2, public=[1, 2], retrieved=[1, 2]),
        # answer, main chunk c2 (retrieved first) not linkable, c1 linkable -> none expected
        "main_no": item("main_no", n_chunks=2, public=[1], retrieved=[2, 1]),
        # answer, c1 is a distractor, so main = c2 (linkable)
        "dist": item("dist", n_chunks=2, public=[2], distractors=[1], retrieved=[1, 2]),
        # answer, no chunk linkable
        "none": item("none", n_chunks=2),
        "abstain": item("abstain", "abstain", n_chunks=2, public=[1, 2]),
        "talk": item("talk", "small_talk"),
    }


def test_link_expected_follows_the_main_supporting_chunk() -> None:
    it = _link_items()
    assert {k: link_expected(v) for k, v in it.items()} == {
        "app": True,
        "main_no": False,
        "dist": True,
        "none": False,
        "abstain": False,
        "talk": False,
    }


def test_link_present_and_absent_rates() -> None:
    it = _link_items()
    ids = {k: v.id for k, v in it.items()}
    replies = {
        ids["app"]: "Renew online {{link:1}}",  # applicable, present
        ids["main_no"]: "Renew online {{link:1}}",  # not applicable, a link: absent-miss
        ids["dist"]: "Renew online.",  # applicable, missing
        ids["none"]: "Renew online.",  # not applicable, none: absent-hit
        ids["abstain"]: "Let me check that for you.",  # absent-hit
        ids["talk"]: "You're welcome, bye!",  # absent-hit
    }
    rep = l1_report(run_l1(list(it.values()), replies))
    assert _krate(rep["rates"]["link_present_rate"]) == {"k": 1, "n": 2, "rate": 0.5}
    assert _krate(rep["rates"]["link_absent_rate"]) == {"k": 3, "n": 4, "rate": 0.75}
    assert rep["passed"]  # the links are well formed and resolve


def test_link_on_an_abstain_item_is_an_absent_miss_not_a_hard_failure() -> None:
    it = item("a", "abstain", n_chunks=2, public=[1])
    rep = l1_report(run_l1([it], {it.id: "Let me check that {{link:1}}"}))
    assert _krate(rep["rates"]["link_absent_rate"]) == {"k": 0, "n": 1, "rate": 0.0}
    assert _krate(rep["rates"]["links_not_allowed_rate"]) == {"k": 1, "n": 1, "rate": 1.0}
    assert rep["hard_limits"]["bad_link"]["by_problem"] == {}
    assert rep["passed"]


def test_zero_applicable_items_is_not_applicable() -> None:
    """No answer item with a linkable main chunk: present rate is n/a (None), never 0 or 1;
    the absent rate with zero non-applicable items too."""
    only_no = item("a", n_chunks=2)  # nothing linkable
    rep = l1_report(run_l1([only_no], {only_no.id: "Renew online."}))
    p = rep["rates"]["link_present_rate"]
    assert (p["k"], p["n"], p["rate"], p["lo"], p["hi"]) == (0, 0, None, None, None)
    assert rep["rates"]["link_absent_rate"]["rate"] == 1.0
    only_yes = item("b", n_chunks=1, public=[1])
    rep = l1_report(run_l1([only_yes], {only_yes.id: "Renew {{link:1}}"}))
    assert rep["rates"]["link_present_rate"]["rate"] == 1.0
    a = rep["rates"]["link_absent_rate"]
    assert (a["k"], a["n"], a["rate"]) == (0, 0, None)


# --- render flags (information) ------------------------------------------------------------------


def test_render_flag_rates() -> None:
    items = [
        item("a", n_chunks=2, public=[1]),
        item("b", n_chunks=2, urls={1: URL}),
        item("c"),
        item("d", "abstain"),
    ]
    replies = {
        items[0].id: "Renew online {{link:1}}",  # linkable, no stored url: link_no_url
        items[1].id: "Renew online {{link:1}}",  # renders cleanly
        items[2].id: f"Renew at {URL} {{{{link:2}}}}",  # raw_url + link_not_linkable
        items[3].id: "Let me check that.",
    }
    flags = l1_report(run_l1(items, replies))["render_flags"]
    assert tuple(flags) == LINK_FLAGS
    assert {k: v["k"] for k, v in flags.items()} == {
        "raw_url": 1,
        "malformed_link": 0,
        "unresolved_link": 0,
        "link_not_linkable": 1,
        "link_no_url": 1,
        "too_many_links": 0,
        "empty_reply": 0,
    }
    assert flags["link_no_url"]["n"] == 4


def test_link_no_url_does_not_fail_the_model() -> None:
    """MultiDoc2Dial: every link is link_no_url offline, yet the model passes."""
    it = item("a", n_chunks=2, public=[1, 2])
    rep = l1_report(run_l1([it], {it.id: "Renew online {{link:1}}"}))
    assert rep["render_flags"]["link_no_url"]["k"] == 1
    assert rep["passed"] and rep["rates"]["bad_link_rate"]["k"] == 0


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


# --- empty_render hard limit (G.10) ---------------------------------------------------------


def test_empty_render_ignores_a_missing_offline_url() -> None:
    """MultiDoc2Dial chunk 2 is linkable without a url: the reply renders empty offline
    (``empty_reply`` fires) but not once the stand-in url is in, so it passes ``empty_render``."""
    it = item("a", n_chunks=2, public=[2])
    c = check_item(it, "Here's the link: {{link:2}}")
    assert "empty_reply" in c.render_flags
    assert not c.empty_render
    assert l1_report(run_l1([it], {it.id: "Here's the link: {{link:2}}"}))["passed"]


def test_empty_render_fails_a_reply_empty_by_the_model() -> None:
    """Chunk 3 is not linkable: the link is removed whatever its url, nothing is left."""
    it = item("a", n_chunks=3, public=[2])
    for reply in ("{{link:3}}", "{{link:9}}", "Here's the link: {{link:3}}", "{{ link:2 }}"):
        assert check_item(it, reply).empty_render, reply
    rep = l1_report(run_l1([it], {it.id: "{{link:3}}"}))
    assert not rep["passed"]
    assert rep["hard_limits"]["empty_render"]["items"] == 1
    assert rep["hard_limits"]["empty_render"]["ids"] == [it.id]
    assert not check_item(it, "Renew online {{link:3}}").empty_render
    assert not check_item(it, "Fill it out {{link:3}}").empty_render


def test_stand_in_urls_never_reach_the_report() -> None:
    it = item("a", n_chunks=2, public=[2])
    rep = l1_report(run_l1([it], {it.id: "Here's the link: {{link:2}}"}))
    assert "example.invalid" not in repr(rep)
    assert it.rag_context is not None and it.rag_context[1].url is None

"""Unit tests for cx_voice.data.clean (task 1.2)."""

from __future__ import annotations

from typing import Any

import pytest

from cx_voice.common.config import CleanConfig, SourceConfig
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data.clean import (
    CleanReport,
    clean_all,
    clean_conversation,
    is_promo,
    normalise_whitespace,
    roles_by_source,
    strip_signoff,
)

CFG = CleanConfig()


def conv(*turns: tuple[str, str], source: str = "twitter") -> Conversation:
    return Conversation(
        conversation_id=f"{source}:1",
        source=source,  # type: ignore[arg-type]
        license="unknown",
        language="en",
        turns=[Turn(role=r, text=t) for r, t in turns],  # type: ignore[arg-type]
    )


def texts(c: Conversation | None) -> list[tuple[str, str]]:
    assert c is not None
    return [(t.role, t.text) for t in c.turns]


# --- text rules ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("@AcmeHelp my order is late", "my order is late"),
        ("Hi @bob, @AcmeHelp thanks", "Hi, thanks"),
        ("mail me at john.doe@example.com please", "mail me at john.doe@example.com please"),
        ("a+b@x.org", "a+b@x.org"),
        ("see https://x.com/a?b=1. Then call", "see. Then call"),
        ("go to www.acme.com/help now", "go to now"),
        ("track it: t.co/abc123", "track it:"),
        ("nothing to strip", "nothing to strip"),
        ("meet @5pm ok", "meet @5pm ok"),
        ("awww.thanks a lot", "awww.thanks a lot"),
        ("  too   many\t spaces \r\n\r\n\r\n\r\nend ", "too many spaces\n\nend"),
    ],
)
def test_customer_text_rules(raw: str, expected: str) -> None:
    out = clean_conversation(
        conv(("customer", raw), ("agent", "ok one"), ("customer", "x"), ("agent", "ok two")), CFG
    )
    assert texts(out)[0] == ("customer", expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("We are on it ^JD", "We are on it"),
        ("We are on it. ^ab", "We are on it."),
        ("Please DM us -Ana", "Please DM us"),
        ("Please DM us - Ana", "Please DM us"),
        ("Please DM us —Ana.", "Please DM us"),
        ("All fixed. Thanks, Mike", "All fixed."),
        ("All fixed. Best regards Mike.", "All fixed."),
        ("All fixed. Cheers, Sam", "All fixed."),
        # false-positive guards: must stay unchanged
        ("Thanks!", "Thanks!"),
        ("Thanks for waiting", "Thanks for waiting"),
        ("Thank you again", "Thank you again"),
        ("Thank you Sir", "Thank you Sir"),
        ("Call 24-7 support", "Call 24-7 support"),
        ("It is a well-known issue", "It is a well-known issue"),
        ("Best of luck", "Best of luck"),
        ("Pick it up at Best Buy", "Pick it up at Best Buy"),
        ("Fixed. Thanks, Mike ^JD", "Fixed."),
        ("Fixed -JD", "Fixed"),
        ("Fixed *TW", "Fixed"),
        ("Fixed /CK", "Fixed"),
        ("Fixed ~MK.", "Fixed"),
        ("and/or", "and/or"),
        ("Thanks, Mike. We will call you", "Thanks, Mike. We will call you"),
    ],
)
def test_strip_signoff(raw: str, expected: str) -> None:
    assert strip_signoff(raw) == expected


def test_signoffs_only_on_agent_turns() -> None:
    out = clean_conversation(
        conv(
            ("customer", "still broken. Thanks, Mike"),
            ("agent", "Sorry! ^JD"),
            ("customer", "ok"),
            ("agent", "Fixed -Ana"),
        ),
        CFG,
    )
    assert texts(out) == [
        ("customer", "still broken. Thanks, Mike"),
        ("agent", "Sorry!"),
        ("customer", "ok"),
        ("agent", "Fixed"),
    ]


def test_handle_then_signoff_leaves_empty_turn_that_is_dropped() -> None:
    rep = CleanReport()
    out = clean_conversation(
        conv(
            ("customer", "help"),
            ("agent", "@bob ^JD"),
            ("agent", "real reply"),
            ("customer", "k"),
            ("agent", "another"),
        ),
        CFG,
        report=rep,
    )
    assert texts(out)[1] == ("agent", "real reply")
    assert rep.changed["empty_turn_dropped"] == 1


@pytest.mark.parametrize(
    ("text", "promo"),
    [
        ("Enter to win a free phone! Giveaway ends Friday", True),
        ("Use code SAVE20 for 20% off", True),
        ("Don't miss our limited-time offer", True),
        ("Shop now at the store", True),
        ("Follow us for a chance to win", True),
        ("We are sorry about your order", False),
        ("I can offer you a refund", False),
        ("The sale was cancelled, here is why", False),
        ("I've added a 20% off credit to your account for the trouble", False),
        ("Please follow us so we can DM you and we will offer a fix", False),
        ("Follow us for a giveaway", True),
    ],
)
def test_is_promo(text: str, promo: bool) -> None:
    assert is_promo(text) is promo


def test_normalise_whitespace_keeps_single_blank_line() -> None:
    assert normalise_whitespace("a  b\n\n\n\nc \n d") == "a b\n\nc\nd"


# --- turn structure --------------------------------------------------------------------------


def test_promo_turn_dropped_and_neighbours_merged() -> None:
    rep = CleanReport()
    out = clean_conversation(
        conv(
            ("customer", "hi"),
            ("agent", "Hello there"),
            ("agent", "Giveaway! Enter to win"),
            ("agent", "How can I help?"),
            ("customer", "refund"),
            ("agent", "done"),
        ),
        CFG,
        report=rep,
    )
    assert texts(out) == [
        ("customer", "hi"),
        ("agent", "Hello there\nHow can I help?"),
        ("customer", "refund"),
        ("agent", "done"),
    ]
    assert rep.changed["promo_turn_dropped"] == 1
    assert rep.changed["turns_merged"] == 1


def test_promo_kept_when_disabled() -> None:
    cfg = CleanConfig(drop_promo=False)
    out = clean_conversation(
        conv(("customer", "hi"), ("agent", "Giveaway!"), ("customer", "?"), ("agent", "ok")), cfg
    )
    assert texts(out)[1] == ("agent", "Giveaway!")


def test_strip_switches_respected() -> None:
    cfg = CleanConfig(strip=["urls"])
    out = clean_conversation(
        conv(
            ("customer", "@a see http://x.io"),
            ("agent", "yes ^JD"),
            ("customer", "k"),
            ("agent", "two"),
        ),
        cfg,
    )
    assert texts(out)[:2] == [("customer", "@a see"), ("agent", "yes ^JD")]


def test_tool_turns_untouched_and_not_merged() -> None:
    c = Conversation(
        conversation_id="xlam:1",
        source="xlam",
        license="CC-BY-4.0",
        language="en",
        turns=[
            Turn(
                role="customer", text="Get tweets of @elonmusk and fetch https://example.com/page"
            ),
            Turn(
                role="agent", text="", action={"name": "get_tweets", "args": {"user": "@elonmusk"}}
            ),
            Turn(role="tool", text='{"url": "https://w.example/x", "t": 3}'),
            Turn(role="tool", text="  second  "),
            Turn(role="agent", text="It is warm."),
        ],
    )
    out = clean_conversation(c, CFG, role="base")
    assert out is not None
    assert [t.role for t in out.turns] == ["customer", "agent", "tool", "tool", "agent"]
    assert out.turns[0].text == "Get tweets of @elonmusk and fetch https://example.com/page"
    assert out.turns[1].action == {"name": "get_tweets", "args": {"user": "@elonmusk"}}
    assert out.turns[2].text == '{"url": "https://w.example/x", "t": 3}'
    assert out.turns[3].text == "  second  "


def test_action_agent_turns_not_merged_with_neighbours() -> None:
    c = Conversation(
        conversation_id="abcd:1",
        source="abcd",
        license="MIT",
        language="en",
        turns=[
            Turn(role="customer", text="a"),
            Turn(role="agent", text="checking"),
            Turn(role="agent", text="ok", action={"name": "pull-up-account"}),
            Turn(role="agent", text="done"),
        ],
    )
    out = clean_conversation(c, CFG)
    assert out is not None
    assert len(out.turns) == 4


def test_timestamp_and_meta_preserved_and_input_not_mutated() -> None:
    c = Conversation(
        conversation_id="abcd:2",
        source="abcd",
        license="MIT",
        language="en",
        intent="refund",
        meta={"k": 1},
        turns=[
            Turn(role="customer", text="a  b", ts="t0"),
            Turn(role="customer", text="c", ts="t1"),
            Turn(role="agent", text="x"),
            Turn(role="customer", text="d"),
            Turn(role="agent", text="y"),
        ],
    )
    before = c.model_dump()
    out = clean_conversation(c, CFG)
    assert c.model_dump() == before
    assert out is not None
    assert out.turns[0].ts == "t0"
    assert out.turns[0].text == "a b\nc"
    assert (out.intent, out.meta, out.conversation_id) == ("refund", {"k": 1}, "abcd:2")


# --- drop reasons and roles -----------------------------------------------------------------


def test_drop_too_few_agent_turns() -> None:
    rep = CleanReport()
    c = conv(("customer", "hi"), ("agent", "hello"), ("customer", "?"))
    assert clean_conversation(c, CFG, report=rep) is None
    assert dict(rep.dropped) == {"too_few_agent_turns": 1}
    assert (rep.seen, rep.kept) == (1, 0)


def test_agent_turns_count_after_merge() -> None:
    rep = CleanReport()
    c = conv(("customer", "hi"), ("agent", "a"), ("agent", "b"))
    assert clean_conversation(c, CFG, report=rep) is None
    assert rep.dropped["too_few_agent_turns"] == 1


def test_min_agent_turns_configurable() -> None:
    c = conv(("customer", "hi"), ("agent", "hello"))
    assert clean_conversation(c, CleanConfig(min_agent_turns=1)) is not None


def test_drop_no_customer_turn() -> None:
    rep = CleanReport()
    c = conv(("agent", "a"), ("agent", "b"), ("tool", "t"), ("agent", "c"))
    assert clean_conversation(c, CFG, report=rep) is None
    assert dict(rep.dropped) == {"no_customer_turn": 1}


def test_customer_turn_emptied_by_stripping_drops_conversation() -> None:
    rep = CleanReport()
    c = conv(("customer", "@a https://x.io"), ("agent", "one"), ("tool", "t"), ("agent", "two"))
    assert clean_conversation(c, CFG, report=rep) is None
    assert rep.dropped["no_customer_turn"] == 1


@pytest.mark.parametrize("role", ["base", "negative"])
def test_non_voice_roles_skip_min_agent_turns(role: Any) -> None:
    c = conv(("customer", "How do I cancel?"), ("agent", "Go to settings."), source="bitext")
    assert clean_conversation(c, CFG, role=role) is not None


@pytest.mark.parametrize(
    ("role", "customer"), [("base", "Any deals? @me"), ("negative", "Any deals?")]
)
def test_non_voice_roles_skip_promo_and_signoffs(role: Any, customer: str) -> None:
    c = conv(
        ("customer", "Any deals? @me"),
        ("agent", "Use code SAVE for 20% off. Thanks, Mike"),
        source="bitext",
    )
    assert texts(clean_conversation(c, CFG, role=role)) == [
        ("customer", customer),
        ("agent", "Use code SAVE for 20% off. Thanks, Mike"),
    ]


def test_non_voice_still_needs_one_agent_turn() -> None:
    rep = CleanReport()
    c = conv(("customer", "hi"), source="bitext")
    assert clean_conversation(c, CFG, role="negative", report=rep) is None
    assert rep.dropped["no_agent_turn"] == 1


# --- determinism and reporting ---------------------------------------------------------------


def test_deterministic_and_idempotent() -> None:
    c = conv(
        ("customer", "@a hi  https://x.io"),
        ("agent", "yes ^JD"),
        ("customer", "k"),
        ("agent", "two -Ana"),
        ("customer", "k"),
        ("agent", "Fixed. Thanks, Mike ^JD"),
    )
    once = clean_conversation(c, CFG)
    assert once is not None
    assert once == clean_conversation(c, CFG)
    assert clean_conversation(once, CFG) == once


def test_handles_kept_when_conversation_has_action_turn() -> None:
    c = Conversation(
        conversation_id="abcd:9",
        source="abcd",
        license="MIT",
        language="en",
        turns=[
            Turn(role="customer", text="look up @bob at https://a.io"),
            Turn(role="agent", text="ok", action={"name": "lookup", "args": {"u": "@bob"}}),
            Turn(role="customer", text="and?"),
            Turn(role="agent", text="done"),
        ],
    )
    out = clean_conversation(c, CFG)
    assert out is not None
    assert out.turns[0].text == "look up @bob at https://a.io"


def test_roles_by_source() -> None:
    srcs = {
        "abcd": SourceConfig(role="voice", url="https://x.io/a"),
        "xlam": SourceConfig(role="base", hf_id="a/b"),
    }
    assert roles_by_source(srcs) == {"abcd": "voice", "xlam": "base"}


def test_clean_all_and_metrics() -> None:
    good = conv(("customer", "hi @a"), ("agent", "a ^JD"), ("customer", "k"), ("agent", "b"))
    bad = conv(("customer", "hi"), ("agent", "a"))
    rep = CleanReport()
    kept = clean_all([good, bad], CFG, roles={"twitter": "voice"}, report=rep)
    assert len(kept) == 1
    m = rep.as_metrics()
    assert m["clean.seen"] == 2
    assert m["clean.kept"] == 1
    assert m["clean.dropped.too_few_agent_turns"] == 1
    assert m["clean.changed.handles_stripped"] == 1
    assert m["clean.changed.signoffs_stripped"] == 1

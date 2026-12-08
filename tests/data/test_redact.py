"""Unit tests for cx_voice.data.redact (task 1.3).

Most tests use a fake analyzer (offline, no spaCy model). Tests marked ``presidio`` run the real
Presidio + ``en_core_web_lg`` and are skipped when the model is not installed.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import pytest

from cx_voice.common.config import RedactConfig
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data import redact as R
from cx_voice.data.redact import RedactReport, Span, redact_conversation

CFG = RedactConfig()


def fake_analyzer(found: dict[str, str]) -> R.Analyzer:
    """Analyzer that flags every occurrence of the given substrings (value -> entity type)."""

    def analyze(text: str) -> list[Span]:
        out: list[Span] = []
        for value, ent in found.items():
            i = text.find(value)
            while i != -1:
                out.append(Span(ent, i, i + len(value), 0.9))
                i = text.find(value, i + 1)
        return out

    return analyze


def conv(*turns: Any, cid: str = "twitter:1", source: str = "twitter") -> Conversation:
    ts = [t if isinstance(t, Turn) else Turn(role=t[0], text=t[1]) for t in turns]
    return Conversation.model_validate(
        {
            "conversation_id": cid,
            "source": source,
            "license": "unknown",
            "language": "en",
            "turns": ts,
        }
    )


FOUND = {
    "Anna Lee": R.PERSON,
    "anna.lee@gmail.com": R.EMAIL,
    "212-555-0187": R.PHONE,
    "4111 1111 1111 1111": R.CREDIT_CARD,
    "Berlin": R.LOCATION,
    "10.1.2.3": R.IP,
    "078-05-1120": R.SSN,
    "DE89 3704 0044 0532 0130 00": R.IBAN,
}


def run(c: Conversation, seed: int = 42, report: RedactReport | None = None) -> Conversation:
    return redact_conversation(
        c, CFG, report=report or RedactReport(), analyzer=fake_analyzer(FOUND), seed=seed
    )


def all_text(c: Conversation) -> str:
    return "\n".join(t.text for t in c.turns)


# --- replacement and consistency -------------------------------------------------------------


def test_every_entity_type_replaced() -> None:
    raw = (
        "I am Anna Lee, mail anna.lee@gmail.com, call 212-555-0187, card 4111 1111 1111 1111, "
        "in Berlin, ip 10.1.2.3, ssn 078-05-1120, iban DE89 3704 0044 0532 0130 00"
    )
    out = all_text(run(conv(("customer", raw))))
    for secret in FOUND:
        assert secret not in out
    assert "[REDACTED]" not in out and "<" not in out


def test_same_value_same_surrogate_across_turns_and_actions() -> None:
    action = {
        "name": "find",
        "arguments": {"email": "anna.lee@gmail.com", "n": 3, "tags": ["Anna Lee", 7]},
    }
    c = conv(
        ("customer", "Hi, Anna Lee here."),
        ("agent", "Thanks Anna Lee, checking."),
        Turn(role="agent", text="Looking up anna.lee@gmail.com", action=action),
    )
    out = run(c)
    name1 = out.turns[0].text.removeprefix("Hi, ").removesuffix(" here.")
    assert out.turns[1].text == f"Thanks {name1}, checking."
    assert name1 != "Anna Lee"
    act = out.turns[2].action
    assert act is not None
    email = act["arguments"]["email"]
    assert email != "anna.lee@gmail.com" and email in out.turns[2].text
    assert act["arguments"]["n"] == 3 and act["arguments"]["tags"] == [name1, 7]
    assert set(act) == {"name", "arguments"}


def test_name_tokens_map_consistently() -> None:
    found = {"Anna Lee": R.PERSON, "Anna": R.PERSON}
    c = conv(("customer", "Anna Lee wrote."), ("agent", "Hello Anna, yes."))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found))
    full = out.turns[0].text.removesuffix(" wrote.")
    assert out.turns[1].text == f"Hello {full.split()[0]}, yes."


def test_normalised_keys_phone() -> None:
    f = {"212-555-0187": R.PHONE, "(212) 555 0187": R.PHONE}
    c = conv(("customer", "212-555-0187"), ("agent", "(212) 555 0187"))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(f))
    assert out.turns[0].text == out.turns[1].text


def test_surrogate_never_equals_original() -> None:
    sur = R.Surrogates(R._new_faker(), 1, "twitter:1")
    for i in range(200):
        v = f"Name{i}"
        assert sur.surrogate(R.LOCATION, v) != v


# --- determinism -----------------------------------------------------------------------------


def test_deterministic_and_order_independent() -> None:
    a = conv(("customer", "Anna Lee 212-555-0187"))
    b = conv(("customer", "212-555-0187 then Anna Lee"))
    assert run(a) == run(a)
    ta, tb = run(a).turns[0].text, run(b).turns[0].text
    name, phone = ta.split(" (", 1)[0], "(" + ta.split(" (", 1)[1]
    assert name in tb and phone in tb


def test_varies_with_seed_and_conversation_id() -> None:
    a = conv(("customer", "Anna Lee"))
    other = conv(("customer", "Anna Lee"), cid="twitter:2")
    assert run(a, seed=1) != run(a, seed=2)
    assert run(a) != run(other)


def test_input_not_mutated() -> None:
    c = conv(("customer", "Anna Lee"))
    run(c)
    assert c.turns[0].text == "Anna Lee"


# --- regex detection -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("my order number 48213377 is late", "48213377"),
        ("Order #A-77123 arrived broken", "A-77123"),
        ("account: 99887766", "99887766"),
        ("see ticket 123456", "123456"),
        ("ref #5551234", "5551234"),
        ("code ORD-889123", "ORD-889123"),
    ],
)
def test_order_like_ids(text: str, secret: str) -> None:
    out = run(conv(("customer", text))).turns[0].text
    assert secret not in out
    assert len(out) == len(text)  # shape kept


def test_id_keyword_without_digits_is_kept() -> None:
    text = "my order never arrived and the account is closed"
    assert run(conv(("customer", text))).turns[0].text == text


def test_street_address() -> None:
    out = run(conv(("customer", "I live at 221 Baker Street, Apt 4B."))).turns[0].text
    assert "Baker" not in out and out.startswith("I live at ")


def test_url_replaced_only_with_pii() -> None:
    f = {
        "https://shop.com/help": R.URL,
        "https://shop.com/track?email=a@b.com&x=1": R.URL,
    }
    c = conv(("customer", "see https://shop.com/help or https://shop.com/track?email=a@b.com&x=1"))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(f))
    assert "https://shop.com/help" in out.turns[0].text
    assert "track?email" not in out.turns[0].text


def test_overlap_higher_score_wins() -> None:
    spans = [R.Span(R.PERSON, 0, 8, 0.5), R.Span(R.EMAIL, 4, 12, 0.9), R.Span(R.IP, 20, 20, 1.0)]
    kept = R.resolve("x" * 30, spans)
    assert [s.entity for s in kept] == [R.EMAIL]


# --- config and report -----------------------------------------------------------------------


def test_placeholders_when_surrogates_off() -> None:
    out = redact_conversation(
        conv(("customer", "Anna Lee in Berlin")),
        RedactConfig(surrogates=False),
        report=RedactReport(),
        analyzer=fake_analyzer(FOUND),
    )
    assert out.turns[0].text == "<PERSON> in <LOCATION>"


def test_report_counts_and_metrics() -> None:
    rep = RedactReport()
    run(conv(("customer", "Anna Lee, 212-555-0187"), ("agent", "Hi Anna Lee")), report=rep)
    run(conv(("customer", "nothing here"), cid="twitter:9"), report=rep)
    run(conv(("customer", "Berlin"), cid="abcd:3", source="abcd"), report=rep)
    m = rep.as_metrics()
    assert m["redact.seen"] == 3 and m["redact.touched"] == 2
    assert m["redact.entities.PERSON"] == 2
    assert m["redact.by_source.twitter.PHONE_NUMBER"] == 1
    assert m["redact.by_source.abcd.LOCATION"] == 1
    assert not any("Anna" in k for k in m)


def test_redact_all_and_sample_seeded() -> None:
    convs = [conv(("customer", f"Anna Lee {i}"), cid=f"twitter:{i}") for i in range(20)]
    rep = RedactReport()
    out = R.redact_all(convs, CFG, report=rep, analyzer=fake_analyzer(FOUND))
    assert len(out) == 20 and rep.touched == 20
    s1 = R.sample_for_review(out, 5, seed=3)
    s2 = R.sample_for_review(list(reversed(out)), 5, seed=3)
    assert s1 == s2 and len(s1) == 5
    assert s1 != R.sample_for_review(out, 5, seed=4)
    assert len(R.sample_for_review(out, 99)) == 20


# --- real Presidio + spaCy model -------------------------------------------------------------

have_model = importlib.util.find_spec("en_core_web_lg") is not None
needs_model = pytest.mark.skipif(not have_model, reason="spaCy en_core_web_lg not installed")


@pytest.fixture(scope="module")
def real() -> R.Analyzer:
    return R.presidio_analyzer()


@pytest.mark.presidio
@needs_model
def test_real_presidio_end_to_end(real: R.Analyzer) -> None:
    raw = (
        "Hi, this is Maria Gonzalez. My email is maria.gonzalez@gmail.com and my phone is "
        "(415) 555-2671. Card 4111 1111 1111 1111, SSN 078-05-1120, "
        "IBAN DE89 3704 0044 0532 0130 00, from 192.168.4.20. "
        "Order number 48213377 never arrived to 221 Baker Street."
    )
    c = conv(("customer", raw), ("agent", "Thanks Maria Gonzalez, I will check order 48213377."))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=real)
    text = all_text(out)
    secrets = (
        "Maria",
        "Gonzalez",
        "maria.gonzalez",
        "555-2671",
        "4111",
        "078-05-1120",
        "DE89",
        "192.168.4.20",
        "48213377",
        "Baker",
    )
    for secret in secrets:
        assert secret not in text, secret
    assert out == redact_conversation(c, CFG, report=RedactReport(), analyzer=real)
    assert out.turns[1].text.split("order ")[1].rstrip(".") in out.turns[0].text


@pytest.mark.presidio
@needs_model
def test_real_presidio_leaves_plain_support_text(real: R.Analyzer) -> None:
    text = "Please restart the router and tell me if the light turns green."
    out = redact_conversation(conv(("customer", text)), CFG, report=RedactReport(), analyzer=real)
    assert out.turns[0].text == text

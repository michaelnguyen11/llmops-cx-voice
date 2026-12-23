"""Unit tests for cx_voice.data.redact (task 1.3).

Most tests use a fake analyzer (offline, no spaCy model). Tests marked ``presidio`` run the real
Presidio + ``en_core_web_lg`` and are skipped when the model is not installed.
"""

from __future__ import annotations

import importlib.util
import time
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
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    full = out.turns[0].text.removesuffix(" wrote.")
    assert out.turns[1].text == f"Hello {full.split()[0]}, yes."


def test_normalised_keys_phone() -> None:
    f = {"212-555-0187": R.PHONE, "(212) 555 0187": R.PHONE}
    c = conv(("customer", "212-555-0187"), ("agent", "(212) 555 0187"))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(f), seed=1)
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
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(f), seed=1)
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
        seed=1,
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
    out = R.redact_all(convs, CFG, report=rep, analyzer=fake_analyzer(FOUND), seed=1)
    assert len(out) == 20 and rep.touched == 20
    s1 = R.sample_for_review(out, 5, seed=3)
    s2 = R.sample_for_review(list(reversed(out)), 5, seed=3)
    assert s1 == s2 and len(s1) == 5
    assert s1 != R.sample_for_review(out, 5, seed=4)
    assert len(R.sample_for_review(out, 99, seed=1)) == 20


# --- review fixes: cross-string leaks, sweep, persona, fake surrogates ------------------------


def run_text(text: str, found: dict[str, str] | None = None) -> tuple[str, RedactReport]:
    rep = RedactReport()
    c = conv(("customer", text))
    out = redact_conversation(c, CFG, report=rep, analyzer=fake_analyzer(found or {}), seed=7)
    return out.turns[0].text, rep


def test_cross_string_leaks_closed() -> None:
    action = {"name": "pull-up-account", "values": ["crystal minh", "ZZ0IRL8FAK", "x"]}
    c = conv(
        ("customer", "I am Crystal Minh, acct ZZ0IRL8FAK."),
        Turn(role="tool", text="Account pulled up for crystal minh.", action=action),
    )
    out = redact_conversation(
        c, CFG, report=RedactReport(), analyzer=fake_analyzer({"Crystal Minh": R.PERSON}), seed=1
    )
    blob = all_text(out) + str(out.turns[1].action)
    for secret in ("rystal", "minh", "Minh", "ZZ0IRL8FAK"):
        assert secret not in blob
    assert out.turns[1].action is not None
    assert out.turns[1].action["values"][2] == "x"
    name = out.turns[0].text.split(",")[0].removeprefix("I am ")
    assert out.turns[1].text == f"Account pulled up for {name}."


def test_short_original_is_not_matched_inside_words() -> None:
    c = conv(("customer", "US only"), ("agent", "Tell us more, bonus"))
    out = redact_conversation(
        c, CFG, report=RedactReport(), analyzer=fake_analyzer({"US": R.LOCATION}), seed=1
    )
    assert out.turns[1].text == "Tell us more, bonus"


@pytest.mark.parametrize("entity", [R.PERSON, R.LOCATION])
def test_surrogate_never_equals_another_original(entity: str) -> None:
    first = R.Surrogates(R._new_faker(), 3, "twitter:1").surrogate(entity, "Lee")
    forbidden = frozenset({first.casefold()})
    again = R.Surrogates(R._new_faker(), 3, "twitter:1", forbidden=forbidden)
    assert again.surrogate(entity, "Lee").casefold() != first.casefold()


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("my order number is 123456789", "123456789"),
        ("account ending in 4821", "4821"),
        ("call +44 7700 900123 now", "7700 900123"),
        ("link https://acme.com/reset/9f8a7b6c5d4e3f2a1b0c ok", "9f8a7b6c5d4e3f2a1b0c"),
        ("ups.com/track?num=1Z999AA10123456784 and https://x.com/a?t=5", "t=5"),
        ("DM from @john_doe99 please", "john_doe99"),
        ("ssn 123-45-6789", "123-45-6789"),
        ("my zip is 94107", "94107"),
        ("zip code: 94107-1234", "94107"),
        ("I live in San Jose, CA 95112", "95112"),
        ("12 Rue de Rivoli, Paris", "Rivoli"),
        ("Hauptstrasse 12 in town", "Hauptstrasse"),
        ("my dob is 03/14/1985", "03/14"),
        ("born on March 4, 1985", "March 4"),
        ("my username is cminh730", "cminh730"),
        ("number 4155552671 here", "4155552671"),
        ("mail a.b@corp.example.io today", "a.b@corp"),
    ],
)
def test_probe_regressions(text: str, secret: str) -> None:
    out, _ = run_text(text)
    assert secret not in out, out


def test_sweep_counts_and_total_metric() -> None:
    out, rep = run_text("call +44 7700 900123, thanks")
    assert "900123" not in out
    m = rep.as_metrics()
    assert m["redact.sweep.PHONE_NUMBER"] == 1 and m["redact.sweep.total"] == 1
    assert m["redact.touched"] == 1


def test_sweep_leaves_dates_ips_and_surrogates_alone() -> None:
    text = "on 2024-01-02 from 192.168.100.200 version 22.04"
    out, rep = run_text(text)
    assert out == text and not rep.sweep
    out2, rep2 = run_text("ssn 123-45-6789")
    assert not rep2.sweep  # replaced by pass 2, not re-swept
    assert out2 != "ssn 123-45-6789"


def test_agent_self_introduction_maps_to_persona() -> None:
    f = {"Sarah": R.PERSON, "Dana Ray": R.PERSON}
    c = conv(
        ("customer", "Hi, I'm Dana Ray."),
        ("agent", "Hi, this is Sarah from Acme support."),
        ("customer", "Thanks Sarah!"),
        ("agent", "Welcome Dana Ray, Sarah here again."),
    )
    rep = RedactReport()
    out = redact_conversation(c, CFG, report=rep, analyzer=fake_analyzer(f), seed=1)
    assert out.turns[1].text == f"Hi, this is {R.AGENT_PERSONA_NAME} from Acme support."
    assert out.turns[2].text == f"Thanks {R.AGENT_PERSONA_NAME}!"
    assert "Sarah" not in all_text(out) and "Dana" not in all_text(out)
    assert out.turns[3].text.startswith("Welcome ") and R.AGENT_PERSONA_NAME in out.turns[3].text
    assert rep.agent_self_name == 3
    assert rep.as_metrics()["redact.agent_self_name"] == 3
    assert rep.by_entity()[R.PERSON] == 2  # the customer's name only


def test_customer_name_is_not_persona() -> None:
    out = run(conv(("customer", "this is Anna Lee")))
    assert R.AGENT_PERSONA_NAME not in out.turns[0].text


def test_seed_is_required() -> None:
    with pytest.raises(TypeError):
        redact_conversation(conv(("customer", "x")), CFG, report=RedactReport())  # type: ignore[call-arg]


def test_surrogates_are_obviously_fake() -> None:
    sur = R.Surrogates(R._new_faker(), 5, "twitter:1")
    for i in range(50):
        card = sur.surrogate(R.CREDIT_CARD, f"4929 {i:04d} 0000 0000").replace(" ", "")
        assert card in R._TEST_CARDS
        assert sur.surrogate(R.SSN, f"123-45-{i:04d}").startswith("9")
        phone = sur.surrogate(R.PHONE, f"+1 415 555 {i:04d}")
        assert phone[1] in "23456789" and "555-01" in phone
    assert sur.surrogate(R.EMAIL, "a@b.com").endswith(("example.org", "example.com", "example.net"))


# --- review round 2: persona guards, numeric sweep, action slots -----------------------------

PERSONS = {"Sarah": R.PERSON, "Maria Lopez": R.PERSON, "Maria": R.PERSON, "Sarah Jones": R.PERSON}


def run_persons(*turns: Any) -> tuple[Conversation, RedactReport]:
    rep = RedactReport()
    out = redact_conversation(
        conv(*turns), CFG, report=rep, analyzer=fake_analyzer(PERSONS), seed=3
    )
    return out, rep


def test_persona_not_applied_to_possessive() -> None:
    out, rep = run_persons(
        ("agent", "Hi, I am Maria Lopez's agent today."), ("customer", "ok Maria Lopez")
    )
    assert R.AGENT_PERSONA_NAME not in all_text(out)
    assert rep.agent_self_name == 0
    out2, rep2 = run_persons(("agent", "this is Maria\u2019s account"))
    assert R.AGENT_PERSONA_NAME not in all_text(out2) and rep2.agent_self_name == 0


def test_persona_not_applied_to_name_a_customer_already_used() -> None:
    out, rep = run_persons(
        ("customer", "I am Maria Lopez"), ("agent", "Hello, this is Maria Lopez, right?")
    )
    assert R.AGENT_PERSONA_NAME not in all_text(out) and rep.agent_self_name == 0
    out2, _ = run_persons(("customer", "Maria here"), ("agent", "Hi, this is Maria"))
    assert R.AGENT_PERSONA_NAME not in all_text(out2)  # first-name token already used


def test_persona_only_in_first_two_agent_turns() -> None:
    out, rep = run_persons(
        ("agent", "Hello."),
        ("customer", "hi"),
        ("agent", "this is Sarah"),
        ("customer", "k"),
        ("agent", "Sarah here again"),
    )
    assert out.turns[2].text == f"this is {R.AGENT_PERSONA_NAME}" and rep.agent_self_name == 2
    late, rep2 = run_persons(("agent", "a"), ("agent", "b"), ("agent", "Hi, this is Sarah"))
    assert R.AGENT_PERSONA_NAME not in all_text(late) and rep2.agent_self_name == 0


def test_customer_turn_never_triggers_persona() -> None:
    out, rep = run_persons(("customer", "Hi, this is Sarah Jones"), ("agent", "Hello"))
    assert R.AGENT_PERSONA_NAME not in all_text(out) and rep.agent_self_name == 0


def test_agent_first_name_does_not_capture_customers_full_name() -> None:
    out, _ = run_persons(("agent", "Hi, I'm Sarah."), ("customer", "This is Sarah Jones, funny"))
    assert out.turns[0].text == f"Hi, I'm {R.AGENT_PERSONA_NAME}."
    assert R.AGENT_PERSONA_NAME not in out.turns[1].text


@pytest.mark.parametrize(
    "text",
    [
        "Covered from 2019-2020.",
        "Covered 2021 2022 2023.",
        "We have 1000000 users today",
        "Seen on build 20231105 only",
        "Upgrade to version 123456 now",
        "part 0123-4567-89 is out",
        "It costs $129999 a year",
        "Stored 5000000 MB",
        "Used 5000000 times, up 25% from 2,000,000",
        "kernel 2.6.32-24-generic on 10.15.7",
        "released 2023-11-05 and 11/05/2023",
        "server at 192.168.100.200",
        "20231105 was a Sunday",
    ],
)
def test_sweep_leaves_non_pii_numbers(text: str) -> None:
    out, rep = run_text(text)
    assert out == text and not rep.sweep


@pytest.mark.parametrize(
    "text",
    [
        "call me on 415 555 2671",
        "my mobile is 07 70 09 00 12 3",
        "reach me at 4155552671",
        "tel: 020 7946 0958",
        "+1 415 555 2671",
        "(415) 555 2671",
        "1-800-555-0199",
    ],
)
def test_sweep_catches_real_phones(text: str) -> None:
    out, rep = run_text(text)
    assert "555 2671" not in out and "0199" not in out and "9 00 12" not in out
    assert rep.sweep[("twitter", R.PHONE)] == 1 or "(415)" in text


def test_plain_digit_run_is_number_with_same_shape() -> None:
    out, rep = run_text("SKU 20231105234 shipped")
    assert rep.sweep[("twitter", R.NUMBER)] == 1
    assert len(out) == len("SKU 20231105234 shipped") and "20231105234" not in out


def test_order_number_is_not_a_phone() -> None:
    _, rep = run_text("my order number 5551234567 is late")
    assert not rep.sweep and rep.entities[("twitter", R.ORDER_ID)] == 1


def abcd_conv(turns: list[Any], action: dict[str, Any], tool_text: str) -> Conversation:
    ts = [Turn(role=r, text=t) for r, t in turns]
    ts.append(Turn(role="tool", text=tool_text, action=action))
    return conv(*ts, cid="abcd:1", source="abcd")


def test_action_values_propagate_to_text_by_slot() -> None:
    action = {
        "name": "pull-up-account",
        "values": ["crystal minh", "cminh@email.com", "ZZ0IRL8FAK", "(977) 625-2661", "94107"],
    }
    c = abcd_conv(
        [("customer", "I need to return an item. Crystal Minh, zip 94107")],
        action,
        "Account has been pulled up for Crystal Minh (cminh@email.com) ZZ0IRL8FAK.",
    )
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    blob = all_text(out) + str(out.turns[-1].action)
    for secret in ("rystal", "inh", "cminh", "ZZ0IRL8FAK", "625-2661", "94107"):
        assert secret not in blob, secret
    act = out.turns[-1].action
    assert act is not None and act["name"] == "pull-up-account"
    assert act["values"][0] in out.turns[-1].text and act["values"][1] in out.turns[-1].text


def test_verify_identity_only_first_plain_value_is_a_name() -> None:
    action = {"name": "verify-identity", "values": ["jane doe", "refund", "JD12345"]}
    c = abcd_conv([("customer", "hi")], action, "Verified jane doe, refund.")
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    act = out.turns[-1].action
    assert act is not None
    assert act["values"][0] != "jane doe" and act["values"][1] == "refund"
    assert act["values"][2] != "JD12345" and "refund" in out.turns[-1].text
    assert "jane" not in out.turns[-1].text


def test_other_actions_keep_plain_values() -> None:
    action = {"name": "search-faq", "values": ["boots", "30", "crystal"]}
    c = abcd_conv([("customer", "hi")], action, "Searched boots.")
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    assert out.turns[-1].action == action and out.turns[-1].text == "Searched boots."


def test_obfuscated_email_and_short_links() -> None:
    out, _ = run_text("mail jane_doe(at)gmail(dot)com or jane[at]corp.io")
    assert "jane" not in out and "gmail" not in out
    text = "see bit.ly/3xYzAbC and https://shop.com/help/12345678"
    out2, _ = run_text(text, {"3xYzAbC": R.PERSON, "12345678": R.ORDER_ID})
    assert out2 == text  # URLs without PII are left whole, nothing inside is replaced
    out3, _ = run_text("see https://bit.ly/3xYzAbC?ref=u123")
    assert "3xYzAbC" not in out3 and "u123" not in out3


# --- review round 3 ----------------------------------------------------------------------------


def test_slot_value_beats_partial_ner_span() -> None:
    """NER finds only "joseph"; the action slot registers "joseph banter"; no surname leaks."""
    action = {"name": "verify-identity", "values": ["joseph banter", "33186", "(116)-048-7515"]}
    c = abcd_conv([("customer", "joseph banter here, i need help")], action, "Verifying.")
    out = redact_conversation(
        c, CFG, report=RedactReport(), analyzer=fake_analyzer({"joseph": R.PERSON}), seed=1
    )
    blob = all_text(out) + str(out.turns[-1].action)
    assert "banter" not in blob and "joseph" not in blob
    assert out.turns[0].text.removesuffix(" here, i need help") == out.turns[-1].action["values"][0]  # type: ignore[index]


def test_enter_details_address_slot_and_lowercase_address() -> None:
    addr = "2481 kennedy st monterey, wa 97444"
    action = {"name": "enter-details", "values": [addr]}
    c = abcd_conv([("customer", f"please ship to {addr}")], action, "Details entered.")
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    blob = all_text(out) + str(out.turns[-1].action)
    for secret in ("2481", "kennedy", "97444", "monterey"):
        assert secret not in blob, secret
    assert out.turns[-1].action is not None
    assert out.turns[-1].action["values"][0] in out.turns[0].text


def test_lowercase_street_and_state_zip_in_text() -> None:
    out, _ = run_text("i live at 12 oak street and mail goes to austin, tx 78701")
    assert "oak" not in out and "78701" not in out
    out2, _ = run_text("is 3 days on the way ok? Order in me 12345")
    assert out2.startswith("is 3 days on the way")  # "way" is not a lowercase street suffix


def test_positional_slots_type_bare_digits_as_ids() -> None:
    action = {"name": "verify-identity", "values": ["chloe zhang", "f5kcd5qpaw", "6820094438"]}
    c = abcd_conv([("customer", "ids f5kcd5qpaw and 6820094438")], action, "ok")
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    act = out.turns[-1].action
    assert act is not None
    new_id = act["values"][2]
    assert len(new_id) == 10 and new_id.isdigit() and "555-01" not in new_id  # not a phone
    assert act["values"][1] != "f5kcd5qpaw" and act["values"][1] in out.turns[0].text


def test_validate_purchase_slots() -> None:
    action = {
        "name": "validate-purchase",
        "values": ["cminh730", "cminh730@email.com", "3348917502"],
    }
    c = abcd_conv([("customer", "hi")], action, "ok")
    rep = RedactReport()
    out = redact_conversation(c, CFG, report=rep, analyzer=fake_analyzer({}), seed=1)
    act = out.turns[-1].action
    assert act is not None and all(
        a != b for a, b in zip(act["values"], action["values"], strict=True)
    )
    assert act["values"][1].endswith(("example.com", "example.org", "example.net"))
    assert act["values"][2].isdigit() and len(act["values"][2]) == 10


def test_possessive_location_becomes_person() -> None:
    text = "I see this is Crystal Minh's account"
    span = text.index("Crystal")
    ana = lambda t: [Span(R.LOCATION, span, len(text) - len(" account"), 0.85)]  # noqa: E731
    rep = RedactReport()
    out = redact_conversation(conv(("agent", text)), CFG, report=rep, analyzer=ana, seed=1)
    assert out.turns[0].text.endswith("'s account") and "Crystal" not in out.turns[0].text
    assert rep.entities[("twitter", R.PERSON)] == 1 and not rep.entities[("twitter", R.LOCATION)]


# --- review round 4 ----------------------------------------------------------------------------


def test_lone_surname_and_first_name_are_replaced_consistently() -> None:
    action = {"name": "verify-identity", "values": ["joseph banter", "6820094438", "j@email.com"]}
    c = abcd_conv([("customer", "banter is my last name, joseph is first")], action, "ok")
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    text = out.turns[0].text
    assert "banter" not in text and "joseph" not in text
    assert out.turns[-1].action is not None
    first, last = out.turns[-1].action["values"][0].split()
    assert text == f"{last} is my last name, {first} is first"


def test_name_tokens_are_case_insensitive_and_skip_common_words() -> None:
    action = {"name": "pull-up-account", "values": ["will smith"]}
    c = abcd_conv([("customer", "SMITH here. I will pay later, Will?")], action, "ok")
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    text = out.turns[0].text
    assert "SMITH" not in text and "smith" not in text.casefold()
    assert "I will pay later, Will?" in text  # "will" is a common word: only the full name goes


def test_short_slot_name_token_matches_any_case() -> None:
    action = {"name": "pull-up-account", "values": ["ann lee"]}
    c = abcd_conv([("customer", "I am Ann LEE")], action, "ok")
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer({}), seed=1)
    assert "Ann" not in out.turns[0].text and "LEE" not in out.turns[0].text


def test_bare_digits_in_action_are_ids_even_if_detector_says_phone() -> None:
    action = {"name": "verify-identity", "values": ["jo li", "f5kcd5qpaw", "6820094438"]}
    for found in ({}, {"6820094438": R.PHONE}):
        c = abcd_conv([("customer", "order id 6820094438")], action, "ok")
        out = redact_conversation(
            c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1
        )
        assert out.turns[-1].action is not None
        new_id = out.turns[-1].action["values"][2]
        assert len(new_id) == 10 and new_id.isdigit()
        assert new_id in out.turns[0].text


# --- field labels are not names (NER tags "Order" in "Order ID" as PERSON) --------------------


@pytest.mark.parametrize(
    ("value", "label"),
    [
        ("Order", True),
        ("Email Address", True),
        ("Zip Code", True),
        ("Membership", True),
        ("Username,", True),
        ("Full Name", True),
        ("Email Adress", True),
        ("Bronze, Silver", True),
        ("AcmeBrands", True),
        ("Nate Silver", False),
        ("Order's", True),
        ("Order#", True),
        ("Zip-code", True),
        ("Anna's", False),
        ("Jo-Anne", False),
        ("Anna", False),
        ("Anna Lee", False),
        ("Order Anna", False),
        ("Jordan", False),
    ],
)
def test_is_field_label(value: str, label: bool) -> None:
    assert R._is_field_label(value) is label


def test_field_label_tagged_as_person_is_kept_everywhere() -> None:
    found = {"Order": R.PERSON, "Email Address": R.PERSON, "Zip Code": R.LOCATION, **FOUND}
    action = {"name": "pull-up-account", "values": ["Anna Lee"]}
    c = abcd_conv(
        [
            ("customer", "Hi, I am Anna Lee, my order never came."),
            ("agent", "I also need your Username, email address and Order ID."),
            ("customer", "Email Address: anna.lee@gmail.com, and my order id is 2195995924"),
            ("agent", "Thanks Anna, what is your Zip Code?"),
        ],
        action,
        "Account has been pulled up for Anna Lee.",
    )
    rep = RedactReport()
    out = redact_conversation(c, CFG, report=rep, analyzer=fake_analyzer(found), seed=1)
    t = [x.text for x in out.turns]
    assert t[1] == "I also need your Username, email address and Order ID."
    assert t[0].endswith(", my order never came.")
    assert t[2].startswith("Email Address: ") and "my order id is " in t[2]
    assert t[3].endswith("what is your Zip Code?")
    # real values are still replaced, consistently
    text = all_text(out)
    for secret in ("Anna", "Lee", "anna.lee@gmail.com", "2195995924"):
        assert secret not in text, secret
    first = t[0].removeprefix("Hi, I am ").split()[0]
    assert t[3].startswith(f"Thanks {first},")
    assert not rep.entities[("abcd", R.LOCATION)]


def test_membership_tier_tagged_as_location_is_kept() -> None:
    found = {"Bronze": R.LOCATION, "AcmeBrands": R.PERSON}
    c = conv(
        ("agent", "Thanks for contacting AcmeBrands. What is your membership level?"),
        ("customer", "Bronze. I have been a bronze member for years."),
    )
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    assert [t.text for t in out.turns] == [t.text for t in c.turns]


def test_slot_name_token_that_is_a_label_word_is_still_replaced() -> None:
    action = {"name": "pull-up-account", "values": ["jade silver"]}
    c = abcd_conv([("customer", "Silver here, Jade Silver.")], action, "ok")
    found = {"Silver": R.PERSON}
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    assert "silver" not in out.turns[0].text.casefold()
    assert "jade" not in out.turns[0].text.casefold()


def test_one_word_ner_original_does_not_spread_to_lowercase_words() -> None:
    found = {"Pending": R.PERSON}
    c = conv(
        ("agent", "Your refund status is Pending."),
        ("customer", "why is it still pending? PENDING again, Pending!"),
    )
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    text = out.turns[1].text
    assert text.startswith("why is it still pending? ")
    assert "Pending" not in all_text(out) and "PENDING" not in text


def test_one_word_ner_original_still_matches_every_cased_variant() -> None:
    found = {"Bhanushankar": R.PERSON}
    c = conv(
        ("agent", "Hi Bhanushankar, thanks."),
        ("agent", "Hi, BhanuShankar. BHANUSHANKAR, bhanuShankar? bhanushankar"),
    )
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    text = out.turns[1].text
    assert "hanu" not in text.removesuffix("bhanushankar").casefold()
    assert text.endswith("? bhanushankar")  # unknown name: the all-lowercase form is left


def test_lowercase_ner_original_matches_any_case() -> None:
    found = {"zelphina": R.PERSON}
    c = conv(("customer", "i am zelphina"), ("customer", "Zelphina again"))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    assert "zelphina" not in all_text(out).casefold()


def test_known_name_still_spreads_to_lowercase() -> None:
    found = {"Anna": R.PERSON, "Berlin": R.LOCATION}
    c = conv(("customer", "I am Anna from Berlin."), ("customer", "anna again, still in berlin"))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    text = out.turns[1].text
    assert "anna" not in text.casefold()
    assert text.endswith("still in berlin")  # a place is not a known person name


def test_multi_word_name_still_matches_any_case() -> None:
    c = conv(("customer", "I am Anna Lee."), ("customer", "anna lee here again"))
    out = run(c)
    assert "anna lee" not in all_text(out).casefold()


def test_known_names_lexicon() -> None:
    names = R.known_names()
    assert {"anna", "maria", "john"} <= names
    assert not names & {"will", "page", "white", "order", "email", "pending", "server", "best"}


def test_place_never_spreads_to_lowercase_even_if_a_name() -> None:
    found = {"Jordan": R.LOCATION}
    c = conv(("customer", "I live in Jordan."), ("customer", "jordan again"))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    assert "Jordan" not in out.turns[0].text and out.turns[1].text == "jordan again"


def test_name_merged_into_a_brand_span_is_kept_as_a_name() -> None:
    found = {"Michael Kors Anna": R.PERSON, "Calvin Klein Jeans": R.PERSON}
    text = "Michael Kors Anna asked about Calvin Klein Jeans."
    out = redact_conversation(
        conv(("customer", text)), CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1
    )
    t = out.turns[0].text
    assert t.startswith("Michael Kors ") and t.endswith(" asked about Calvin Klein Jeans.")
    assert "Anna" not in t


@pytest.mark.parametrize(
    "brand",
    [
        "Calvin Klein",
        "Calvin Kline",
        "Michael Kors",
        "Micheal Kors",
        "Michael Kores",
        "Tommy Hilfiger",
        "Tommy Hilfinger",
    ],
)
def test_abcd_brand_tagged_as_person_is_kept(brand: str) -> None:
    text = f"I bought a {brand} jacket, Michael."
    found = {f"{brand} jacket": R.PERSON, "Michael": R.PERSON}
    out = redact_conversation(
        conv(("customer", text)), CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1
    )
    assert out.turns[0].text.startswith(f"I bought a {brand} jacket, ")
    assert not out.turns[0].text.endswith("Michael.")


def test_name_next_to_a_label_word_is_still_redacted() -> None:
    found = {"Order Anna": R.PERSON, "Anna": R.PERSON}
    c = conv(("agent", "Order Anna asked about it, and Anna will call back."))
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=fake_analyzer(found), seed=1)
    assert "Anna" not in out.turns[0].text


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
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=real, seed=1)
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
    assert out == redact_conversation(c, CFG, report=RedactReport(), analyzer=real, seed=1)
    assert out.turns[1].text.split("order ")[1].rstrip(".") in out.turns[0].text


@pytest.mark.presidio
@needs_model
def test_real_presidio_leaves_plain_support_text(real: R.Analyzer) -> None:
    text = "Please restart the router and tell me if the light turns green."
    out = redact_conversation(
        conv(("customer", text)), CFG, report=RedactReport(), analyzer=real, seed=1
    )
    assert out.turns[0].text == text


@pytest.mark.presidio
@needs_model
def test_real_presidio_keeps_field_labels_and_redacts_names(real: R.Analyzer) -> None:
    ask = "I also need your Username, email address and Order ID to validate the purchase."
    c = conv(
        ("customer", "Hi, my name is Maria Gonzalez and my order is late."),
        ("agent", ask),
        ("customer", "Email Address: maria.gonzalez@gmail.com"),
        ("agent", "Thanks Maria, I see the order."),
    )
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=real, seed=1)
    assert out.turns[1].text == ask
    assert out.turns[2].text.startswith("Email Address: ")
    assert out.turns[3].text.endswith(", I see the order.")
    text = all_text(out)
    for secret in ("Maria", "Gonzalez", "maria.gonzalez"):
        assert secret not in text, secret


@pytest.mark.presidio
@needs_model
def test_real_presidio_keeps_brands_and_still_redacts_names(real: R.Analyzer) -> None:
    c = conv(
        (
            "customer",
            "Hi, I am Maria Gonzalez. I bought a Calvin Klein jacket and Michael Kors jeans.",
        ),
        ("agent", "Thanks Maria, which calvin klein size? maria, please confirm."),
    )
    out = redact_conversation(c, CFG, report=RedactReport(), analyzer=real, seed=1)
    text = all_text(out)
    assert "Calvin Klein jacket and Michael Kors jeans." in text
    assert "calvin klein size" in text
    for secret in ("Maria", "maria", "Gonzalez"):
        assert secret not in text, secret


def test_xlam_gold_arguments_agree_with_the_redacted_query() -> None:
    email, city = "john.smith@example.com", "Springfield"
    conv = Conversation.model_validate(
        {
            "conversation_id": "xlam:1",
            "source": "xlam",
            "license": "CC-BY-4.0",
            "language": "en",
            "turns": [{"role": "customer", "text": f"Mail the invoice to {email} for {city}"}],
            "meta": {
                "tools": [{"name": "send_email", "parameters": {"to": {"type": "str"}}}],
                "answers": [
                    {
                        "name": "send_email",
                        "arguments": {"to": email, "cc": [email], "meta": {"where": city}, "n": 3},
                    }
                ],
            },
        }
    )
    an = fake_analyzer({email: "EMAIL_ADDRESS", city: "LOCATION"})
    out = redact_conversation(conv, CFG, report=RedactReport(), seed=42, analyzer=an)
    assert out.meta is not None
    args = out.meta["answers"][0]["arguments"]
    query = out.turns[0].text
    assert email not in query and city not in query
    assert args["to"] != email and args["to"] in query  # same surrogate as the query
    assert args["cc"] == [args["to"]]  # recursion into lists
    assert args["meta"]["where"] != city and args["meta"]["where"] in query  # and nested dicts
    assert args["n"] == 3 and out.meta["answers"][0]["name"] == "send_email"
    assert conv.meta is not None and out.meta["tools"] == conv.meta["tools"]  # schemas untouched
    assert email not in str(out.meta) and city not in str(out.meta["answers"])


# --- technical text (jira) ---------------------------------------------------------------------


def ticket(text: str, found: dict[str, str] | None = None) -> str:
    c = conv(("customer", text), cid="jira:SERVER-1", source="jira")
    report = RedactReport()
    out = redact_conversation(c, CFG, report=report, seed=1, analyzer=fake_analyzer(found or {}))
    assert report.sweep == {}
    return out.turns[0].text


@pytest.mark.parametrize(
    "text",
    [
        "Mongo and Jira on Docker, see SERVER-12345 and #334455",
        "at com.acme.Max.run(Max.java:177) took 1555917490 ms",
        "```\nAuthor: Anna\n@Test\nmongo::Lock 1555917490\n```",
        "Rails 5.2.4.1 on Chrome/43.0.2357.81, bound to 127.0.0.1 and 10.1.2.3:27017",
        "@db = nil\n  @Override\n  public void run() uses @types/node",
        "Clone git@bitbucket.org:x/y.git or write to support@acme.com",
        "See https://github.com/a/b/commit/3b42ad598aa011223344 and https://a.b/browse/CONF-47480",
        "String password = getPassword1(); token: ${TOKEN1}",
        "From San Francisco, on Debian Jessie with SDK 1.11.68.1",
        "'jsonwebtoken': '8.5.1' and MyToken=x1y2z3",
        "System.Web, PublicKeyToken=b03f5f7f11d50a3a",
        "In /home/ubuntu/app and mongodb://user:password@host1",
        "Thanks Team, the Job Jenkins runs works in Ruby since Jan 12 with 4 GB RAM in New York",
        "Notes:\n\nThe US build fails\n\nDone.",
    ],
)
def test_technical_text_is_kept(text: str) -> None:
    ner = dict.fromkeys(["Mongo", "Jira", "Docker", "Max.java:177", "Ruby", "RAM", "US"], R.PERSON)
    ner |= {"New York": R.LOCATION, "::": R.IP, "5.2.4.1": R.IP, "43.0.2357.81": R.IP}
    ner |= {"127.0.0.1": R.IP, "10.1.2.3": R.IP, "1555917490": R.PHONE}
    assert ticket(text, ner) == text


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        ("I asked Emily about it", "Emily"),
        ("Ask Kevin Albertson please", "Albertson"),
        ("Thanks Rusi! It works", "Rusi"),
        ("It fails.\n\nRegards,\nZbyszko\nACME", "Zbyszko"),
        ("Roshan,\n\nWhich version?", "Roshan"),
        ("It is fixed now.\n\nLorien", "Lorien"),
        ("Hi @shane.harvey, sure", "shane.harvey"),
        ("@Eric Sedor, see above", "Sedor"),
        ("```\nAuthor: Remi Collet <remi@acme.org>\n```", "Collet"),
        ("```\nAuthor: Remi Collet <remi@acme.org>\n```", "remi@acme.org"),
        ("```\nFile /Users/jbao009/app.py\n```", "jbao009"),
        ("```\nmongodb://bob:s3cret@db1/x\n```", "s3cret"),
        ("clone https://cbanga@bitbucket.org/a/b", "cbanga"),
        ("connection from 123.58.167.178:59569", "123.58.167.178"),
        ("https://drive.google.com/open?id=1sQ8qjngVtNAExL0", "1sQ8qjngVtNAExL0"),
        ("Cell: 202-251-7626", "202-251-7626"),
        ("Office: 202.251.7626", "202.251.7626"),
        ("(202) 251-7626\nACME", "251-7626"),
        ("M: 0171 5551234", "5551234"),
        ("Please call me at 0171 5551234", "5551234"),
        ("http://54.210.33.4:8081/x", "54.210.33.4"),
        ("```\ndb.password=hunter22\n```", "hunter22"),
        ("https://a.b/x?atl_token=ab12cd34&y=1", "ab12cd34"),
        ("aws_secret_access_key=abc123def456", "abc123def456"),
        ("mysql --password hunter22", "hunter22"),
        ("{:password => 'hunter22'}", "hunter22"),
        ("Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----", "MIIEow"),
        ("Our licence is SEN-1234567", "1234567"),
        ("Ask Thomas van der Berg", "Berg"),
        ("reach me at +49 30 200088495", "200088495"),
        ("ACME, 3600 Holly Lane, Suite 2", "Holly"),
    ],
)
def test_technical_text_loses_personal_data(text: str, gone: str) -> None:
    out = ticket(text, {"Kevin Albertson": R.PERSON, "123.58.167.178": R.IP})
    assert gone not in out


def test_technical_login_is_replaced_but_not_the_url() -> None:
    out = ticket("clone https://cbanga@bitbucket.org/a/b now")
    assert out.endswith("@bitbucket.org/a/b now")


def test_technical_name_is_replaced_in_the_whole_thread_but_not_in_code() -> None:
    c = conv(
        ("customer", "It fails.\n\nRegards,\nRusi"),
        ("agent", "As Rusi said, run `Rusi.start()`"),
        cid="jira:SERVER-1",
        source="jira",
    )
    out = redact_conversation(c, CFG, report=RedactReport(), seed=1, analyzer=fake_analyzer({}))
    name = out.turns[0].text.split("\n")[-1]
    assert name != "Rusi"
    assert out.turns[1].text == f"As {name} said, run `Rusi.start()`"


def test_technical_persona_survives_the_sweep() -> None:
    c = conv(
        ("agent", "Hi, this is Matt from support."),
        ("customer", "Thanks Matt!"),
        ("agent", "It is fixed.\n\nRegards,\nMatt"),
        cid="jira:SERVER-1",
        source="jira",
    )
    report = RedactReport()
    out = redact_conversation(c, CFG, report=report, seed=1, analyzer=fake_analyzer({}))
    assert [t.text for t in out.turns] == [
        "Hi, this is Ozzy from support.",
        "Thanks Ozzy!",
        "It is fixed.\n\nRegards,\nOzzy",
    ]
    assert report.sweep == {}


@pytest.mark.parametrize(
    "piece", ["Word ", "\n ", "-----BEGIN PRIVATE KEY-----", "Thanks Word\n", "@Ab "]
)
def test_technical_patterns_are_not_quadratic(piece: str) -> None:
    start = time.perf_counter()
    R.technical_spans(piece * (60_000 // len(piece)))
    assert time.perf_counter() - start < 5

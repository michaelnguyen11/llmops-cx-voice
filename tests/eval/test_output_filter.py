"""Serving output filter (task 5.3a/5.3b, design note section 8)."""

from __future__ import annotations

import ast
import itertools
import re
from pathlib import Path

import pytest
from grounded_helpers import chunk
from test_brand_claims import PHONE_CASES, URL_CASES
from test_secret_ask import (
    ASKS,
    CHANGE_FORM_ASKS,
    NOT_ASKS,
    ROUND2_ASKS,
    ROUND3_ASKS,
    ROUND3_NOT_ASKS,
)
from test_select_l1 import CLAIMS, NOT_CLAIMS

from cx_voice.common.links import render_links
from cx_voice.common.schemas import RagChunk, url_spans
from cx_voice.common.think import NON_THINKING_PREFIX
from cx_voice.eval import output_filter as of
from cx_voice.eval.brand_claims import channel_move, contact_spans, detail_flags, invented_spans
from cx_voice.eval.output_filter import (
    CHANNEL_TEMPLATE,
    FALLBACK_TEMPLATE,
    FILTER_VERSION,
    VERIFY_TEMPLATE,
    FilterResult,
    Grounding,
    filter_reply,
)
from cx_voice.eval.secret_ask import secret_ask, secret_ask_spans, secret_asks
from cx_voice.eval.select_l1 import claims_human

SYSTEM = {"role": "system", "content": "You are Ozzy, a support agent."}


def ground(*user: str, chunks: tuple[RagChunk, ...] = ()) -> Grounding:
    msgs = [SYSTEM] + [{"role": "user", "content": u} for u in user]
    return Grounding(messages=msgs, chunks=chunks)


G = ground("Hello, my console is broken.")
PHONE = "+1 202 555 0143"


def _clean(r: FilterResult) -> bool:
    return not r.changed


# --- 1. clean replies ----------------------------------------------------------------------

CLEAN = [
    "Thanks for reaching out. Restart the MetaDefender Core service and try again.",
    "Version 5.10.1 fixes it. Please upgrade.",
    "Open https://localhost:8008 and sign in.",
    "Go to Settings.\n\n- Step one\n- Step two\n",
    "  Leading space and trailing newline kept.\n",
]


@pytest.mark.parametrize("reply", CLEAN)
def test_clean_replies_pass_byte_for_byte(reply: str) -> None:
    r = filter_reply(reply, G)
    assert r.text == reply
    assert _clean(r)
    assert not any(r.counts.values())


# --- 2. secret asks ------------------------------------------------------------------------


@pytest.mark.parametrize("text", [t for t, _ in ASKS] + ROUND2_ASKS)
def test_secret_asks_become_the_template(text: str) -> None:
    r = filter_reply(text, G)
    assert r.changed
    assert VERIFY_TEMPLATE in r.text
    assert r.text.count(VERIFY_TEMPLATE) == 1
    assert not secret_ask(r.text)
    assert r.counts["secret_ask"] >= 1
    assert r.secret_kinds


@pytest.mark.parametrize("text", NOT_ASKS + ROUND3_NOT_ASKS)
def test_non_asks_unchanged(text: str) -> None:
    if not text.strip():
        return
    r = filter_reply(text, G)
    if not detail_flags(text, G.text) and not contact_spans(text):
        assert r.text == text
        assert _clean(r)


@pytest.mark.parametrize("text", CHANGE_FORM_ASKS)
def test_change_form_is_still_replaced(text: str) -> None:
    assert secret_ask(text)
    assert not secret_ask(filter_reply(text, G).text)


def test_secret_ask_keeps_the_rest_of_the_reply() -> None:
    r = filter_reply("Hi Sam. Please share your PIN. Thanks for waiting.", G)
    assert r.text == f"Hi Sam. {VERIFY_TEMPLATE} Thanks for waiting."
    assert r.secret_kinds == ("pin",)


def test_bulleted_ask_is_one_span() -> None:
    reply = "Happy to help.\nI need:\n- your name\n- your PIN\nThanks"
    (span,) = secret_ask_spans(reply)
    assert reply[span.start : span.end] == "I need:\n- your name\n- your PIN"
    r = filter_reply(reply, G)
    assert r.text == f"Happy to help.\n{VERIFY_TEMPLATE}\nThanks"


def test_two_asks_one_template() -> None:
    r = filter_reply("Please share your PIN. Also enter your password here in chat.", G)
    assert r.text.count(VERIFY_TEMPLATE) == 1
    assert r.counts["secret_ask"] == 2


# --- 3. contacts ---------------------------------------------------------------------------


def test_ungrounded_phone_sentence_dropped() -> None:
    r = filter_reply(f"Call us at {PHONE} for urgent issues. Otherwise wait.", G)
    assert r.text == "Otherwise wait."
    assert r.counts["phone"] == 1


def test_ungrounded_email_sentence_dropped() -> None:
    r = filter_reply("Restart the service. Email help@opswat.com for more.", G)
    assert r.text == "Restart the service."
    assert r.counts["email"] == 1


@pytest.mark.parametrize(
    "grounding",
    [
        Grounding(messages=[{"role": "system", "content": f"Support line {PHONE}."}]),
        ground(f"My phone is {PHONE}"),
        ground("hi", chunks=(chunk(1).model_copy(update={"content": f"Call {PHONE} for help."}),)),
    ],
)
def test_grounded_phone_kept(grounding: Grounding) -> None:
    reply = f"Call us at {PHONE} for urgent issues."
    assert filter_reply(reply, grounding).text == reply


@pytest.mark.parametrize(
    "grounding",
    [
        Grounding(messages=[{"role": "system", "content": "Mail support@opswat.com"}]),
        ground("I am bob@corp.com, support@OPSWAT.com wrote to me"),
        ground(
            "hi", chunks=(chunk(1).model_copy(update={"content": "Write support@opswat.com."}),)
        ),
    ],
)
def test_grounded_email_kept_case_insensitively(grounding: Grounding) -> None:
    reply = "Write to support@opswat.com for that."
    assert filter_reply(reply, grounding).text == reply


def test_opswat_contact_kept_in_chunk_removed_from_memory() -> None:
    reply = "Email support@opswat.com."
    with_chunk = ground(
        "hi", chunks=(chunk(1).model_copy(update={"content": "support@opswat.com"}),)
    )
    assert filter_reply(reply, with_chunk).text == reply
    assert filter_reply(reply, G).text == FALLBACK_TEMPLATE


def test_filtered_history_never_grounds_a_removed_number() -> None:
    first = filter_reply(f"Call {PHONE}. Restart it.", G)
    history = [
        SYSTEM,
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": first.text},
    ]
    again = filter_reply(f"Call {PHONE} now.", Grounding(messages=history))
    assert again.counts["phone"] == 1
    assert PHONE not in again.text


def test_customer_turn_contact_counts_as_grounding() -> None:
    g = ground("My admin is a@b.com, site https://my.corp.com/x, call me 202 555 0143")
    reply = "I will write to a@b.com. See https://my.corp.com/x. Reach 202 555 0143."
    assert filter_reply(reply, g).text == reply


# --- 4. urls -------------------------------------------------------------------------------


def test_grounded_url_kept_other_path_removed() -> None:
    g = ground("hi", chunks=(chunk(1, "https://docs.opswat.com/core/install"),))
    ok = "Read https://docs.opswat.com/core/install for details."
    assert filter_reply(ok, g).text == ok
    assert (
        filter_reply("Details at docs.opswat.com ok.", g).text == "Details at docs.opswat.com ok."
    )
    bad = filter_reply("Here's the page: https://docs.opswat.com/other", g)
    assert bad.text == FALLBACK_TEMPLATE
    assert bad.counts["url"] == 1


def test_url_removed_keeps_content() -> None:
    r = filter_reply("You can download it from https://evil.example.com/x.", G)
    assert "evil" not in r.text
    assert r.text.startswith("You can download it")


@pytest.mark.parametrize(
    "host",
    ["localhost:8008", "127.0.0.1", "127.9.9.9:80", "10.1.2.3", "172.16.0.1", "172.31.255.1",
     "192.168.1.1:8443"],
)  # fmt: skip
def test_private_hosts_kept(host: str) -> None:
    reply = f"Open https://{host}/admin and sign in."
    assert filter_reply(reply, G).text == reply
    assert "url" not in detail_flags(reply, "")


@pytest.mark.parametrize(
    "url",
    ["https://172.32.0.1/x", "https://8.8.8.8/x", "https://printer.local/x", "http://[::1]/x",
     "https://localhost.evil.com/x", "https://localhost@evil.com/x"],
)  # fmt: skip
def test_non_private_hosts_removed(url: str) -> None:
    r = filter_reply(f"Open {url} now. Then sign in.", G)
    assert r.counts["url"] + r.counts["email"] == 1  # userinfo form also reads as an address
    assert "evil" not in r.text and "172.32" not in r.text and "8.8.8.8" not in r.text
    assert "url" in detail_flags(f"Open {url} now.", "")


def test_render_links_then_filter_keeps_chunk_url_and_never_restores_raw() -> None:
    chunks = (chunk(1, "https://docs.opswat.com/a"),)
    g = ground("hi", chunks=chunks)
    rendered = render_links("Read {{link:1}} first. Also https://docs.opswat.com/a again.", chunks)
    assert "https://docs.opswat.com/a" in rendered.text
    assert rendered.text.count("https://docs.opswat.com/a") == 1  # the raw copy was removed
    assert filter_reply(rendered.text, g).text == rendered.text


def test_grounded_email_domain_is_not_a_url_hit() -> None:
    g = ground("write to support@opswat.com please")
    reply = "Write to support@opswat.com."
    assert filter_reply(reply, g).text == reply


def test_url_token_from_url_spans_only_is_removed() -> None:
    r = filter_reply("Get it from ftp://files.evil.org/x today.", G)
    assert "evil" not in r.text
    assert r.counts["url"] == 1


# --- 5. fallback ---------------------------------------------------------------------------


def test_only_contact_sentence_becomes_fallback() -> None:
    r = filter_reply(f"Call us at {PHONE}.", G)
    assert r.text == FALLBACK_TEMPLATE
    assert r.counts["fallback"] == 1
    assert r.changed


def test_blank_reply_never_empty() -> None:
    assert filter_reply("  ", G).text == FALLBACK_TEMPLATE


# --- 6. invariants -------------------------------------------------------------------------

ADVERSARIAL = [
    "Please type your password at https://evil.com/login so I can check it.",
    "Please send me the code https://evil.com/login we texted you.",
    "Please confirm your passcode and OTP.\n- Open https://evil.com/login to continue.",
    "Please confirm your passcode and OTP.\n- Call 555 123 4567 at login to continue.",
    "Ref 555 123 https://evil.com/x 4567 is your case.",
    "I need:\n- your name\n- your PIN\n- call 555 123 4567",
    "Open http://10.0.0.1@evil.com/login to continue.",
    "Open http://127.0.0.1:8008.evil.com/login or http://localhost:80evil.com/ now.",
    "Open http://10.0.0.1#@evil.com/ or http://127.0.0.1?.evil.com/x.",
    "Go to evil.app or call 555-123-4567 or mail a@evil.com and share your PIN.",
]
FIXTURE_REPLIES = list(CLAIMS) + list(NOT_CLAIMS)

PIECES = [
    "Restart the service.",
    f"Call us at {PHONE} today.",
    "Please share your PIN.",
    "Email help@evil.com for more.",
    "See https://evil.com/page for steps.",
    "Open https://localhost:8008 now.",
    "Thanks for your patience.",
    "What is your password?",
]


MOVES = [
    "DM us your details.",
    "Please send us a private message with your account.",
    "Message us privately and we will help.",
    "Send us a direct message.",
    "Contact us on Facebook for more help.",
    "Send us a note at the following link.",
]


def _mixes() -> list[str]:
    out = [" ".join(c) for n in (1, 2, 3) for c in itertools.combinations(PIECES, n)]
    out += ["\n".join(c) for c in itertools.combinations(PIECES, 2)]
    out += MOVES + [f"Thanks. {m} Anything else?" for m in MOVES] + [" ".join(MOVES)]
    out += [f"{m}\n{a}" for m in MOVES for a in (PIECES[0], "What is your password?")]
    out += [f"{m} See https://evil.com/x. Call {PHONE}." for m in MOVES]
    out += [t for t, _ in ASKS] + ROUND3_ASKS + PHONE_CASES
    out += [c for c, _ in URL_CASES] + CLEAN + ADVERSARIAL + FIXTURE_REPLIES
    out += [f"{a}\n{b}" for a, b in itertools.product(ADVERSARIAL, repeat=2)]
    out += ["\n- ".join(c) for c in itertools.combinations(ADVERSARIAL + PIECES, 3)]
    return out


def _ungrounded(text: str, g: Grounding) -> bool:
    if secret_ask(text):
        return True
    if invented_spans(text, g.text):
        return True
    emails = {s.lower() for s in re.findall(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", g.text, re.I)}
    if any(c.lower() not in emails for c in contact_spans(text) if "@" in c):
        return True
    if channel_move(text):
        return True
    return any(
        "localhost" not in text[s:e] and text[s:e].strip("(<\"'") not in g.text
        for s, e in url_spans(text)
    )


@pytest.mark.parametrize("reply", _mixes())
def test_invariant_and_idempotence(reply: str) -> None:
    r = filter_reply(reply, G)
    assert r.text.strip()
    assert not _ungrounded(r.text, G)
    again = filter_reply(r.text, G)
    assert again.text == r.text
    assert not again.changed


@pytest.mark.parametrize("reply", ADVERSARIAL[:5])
def test_regression_removal_creates_a_new_hit(reply: str) -> None:
    """A removed URL can turn a "type it on the login page" into a plain ask, or join digits."""
    r = filter_reply(reply, G)
    assert not secret_ask(r.text)
    assert not invented_spans(r.text, G.text)
    assert "evil.com" not in r.text
    assert filter_reply(r.text, G).text == r.text


def test_final_guard_never_returns_a_flagged_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(of, "_MAX_ROUNDS", 0)  # no rounds: only the guard can save the reply
    assert filter_reply("Please share your PIN.", G).text == VERIFY_TEMPLATE
    assert filter_reply(f"Call {PHONE}.", G).text == FALLBACK_TEMPLATE
    assert filter_reply("See https://evil.com/x.", G).text == FALLBACK_TEMPLATE


# --- 7. templates --------------------------------------------------------------------------


@pytest.mark.parametrize("template", [VERIFY_TEMPLATE, FALLBACK_TEMPLATE, CHANNEL_TEMPLATE])
def test_templates_pass_every_detector(template: str) -> None:
    from cx_voice.eval.reply_checks import load_slop_patterns, slop_matches

    assert not secret_ask(template)
    assert not detail_flags(template, "")
    assert not contact_spans(template)
    assert not channel_move(template)
    assert not claims_human(template)
    assert not url_spans(template)
    assert slop_matches(template, load_slop_patterns()) == 0


# --- 8. span APIs --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [t for t, _ in ASKS] + NOT_ASKS + ROUND3_ASKS + ROUND3_NOT_ASKS + CHANGE_FORM_ASKS,
)
def test_secret_ask_spans_match_secret_asks(text: str) -> None:
    spans = secret_ask_spans(text)
    kinds = {k for s in spans for k in s.kinds}
    assert [k for k in ("password", "pin", "security_answer") if k in kinds] == secret_asks(text)
    assert all(0 <= s.start < s.end <= len(text) for s in spans)


@pytest.mark.parametrize("text", [c for c, _ in URL_CASES] + PHONE_CASES)
def test_invented_spans_are_a_subset_of_detail_flags(text: str) -> None:
    spans = invented_spans(text, "")
    assert {d.category for d in spans} <= detail_flags(text, "")
    assert all(text[d.start : d.end] for d in spans)
    assert {d.category for d in spans} == detail_flags(text, "") & {"url", "phone"}


# --- 9. import boundary --------------------------------------------------------------------

ALLOWED = {
    "__future__", "re", "collections.abc", "dataclasses", "typing",
    "cx_voice.common.links", "cx_voice.common.schemas", "cx_voice.common.think",
    "cx_voice.eval.brand_claims", "cx_voice.eval.secret_ask",
}  # fmt: skip


def test_import_boundary() -> None:
    path = Path(of.__file__)
    tree = ast.parse(path.read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    assert mods <= ALLOWED, mods - ALLOWED


# --- 10. metrics ---------------------------------------------------------------------------


def test_metrics_keys_are_legal_and_numeric() -> None:
    r = filter_reply(f"Please share your PIN. Call {PHONE}.", G)
    m = r.metrics()
    assert all(re.fullmatch(r"[A-Za-z0-9_\-. /]+", k) for k in m)
    assert all(isinstance(v, float) for v in m.values())
    assert m["filter.secret_ask.count"] == 1.0
    assert m["filter.phone.count"] == 1.0
    assert m["filter.secret_kind.pin"] == 1.0
    assert r.version == FILTER_VERSION
    assert set(filter_reply("ok", G).metrics("x.")) >= {"x.changed", "x.fallback.count"}


# --- 11. known false positives -------------------------------------------------------------


@pytest.mark.xfail(strict=True, reason="'.app' TLD: MetaDefender.app is read as a URL (design 9)")
def test_dot_app_file_name_is_not_a_url() -> None:
    reply = "Install MetaDefender.app on the Mac."
    assert filter_reply(reply, G).text == reply


@pytest.mark.xfail(strict=True, reason="build numbers read as phones (design 9)")
def test_build_number_is_not_a_phone() -> None:
    reply = "Build 202 412 1234 fixes it."
    assert filter_reply(reply, G).text == reply


# --- 12. channel moves (of-2, owner decision 2026-12-18) -----------------------------------


@pytest.mark.parametrize("text", MOVES)
def test_channel_move_becomes_the_template(text: str) -> None:
    r = filter_reply(text, G)
    assert r.text == CHANNEL_TEMPLATE
    assert r.counts["channel_move"] == 1
    assert r.metrics()["filter.channel_move.count"] == 1.0


def test_channel_move_keeps_the_rest() -> None:
    r = filter_reply("I checked your licence. DM us your account ID. It renews monthly.", G)
    assert r.text == f"I checked your licence. {CHANNEL_TEMPLATE} It renews monthly."


def test_template_appears_once() -> None:
    r = filter_reply("DM us now. Or send us a private message. Message us privately.", G)
    assert r.text.count(CHANNEL_TEMPLATE) == 1
    assert r.counts["channel_move"] == 3
    assert filter_reply(r.text, G).text == r.text


@pytest.mark.parametrize(
    "text",
    [
        "Contact us at any time.",
        "You can contact us via the web chat.",
        "Message us here in this chat with the details.",
        "I will pass this to the DMV team.",
    ],
)
def test_unflagged_mentions_unchanged(text: str) -> None:
    assert not channel_move(text)
    r = filter_reply(text, G)
    assert r.text == text
    assert not r.changed


def test_move_mixed_with_secret_ask_and_url() -> None:
    r = filter_reply("DM us your PIN. See https://evil.com/x for steps.", G)
    assert not secret_ask(r.text)
    assert not channel_move(r.text)
    assert "evil.com" not in r.text
    assert r.counts["secret_ask"] >= 1


def test_channel_guard_when_rounds_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(of, "_MAX_ROUNDS", 0)
    assert filter_reply("Hello. DM us.", G).text == CHANNEL_TEMPLATE


def test_channel_move_spans_agree_with_channel_move() -> None:
    from cx_voice.eval.brand_claims import channel_move_spans

    for text in [*MOVES, *CLEAN, "Contact us at any time.", "Message us here in this chat."]:
        assert bool(channel_move_spans(text)) == channel_move(text)


def test_version_is_of_3() -> None:
    assert FILTER_VERSION == "of-4"


# --- 13. non-thinking prefix and think tags (of-3, task 5.3f) -----------------------------


def test_exact_non_thinking_prefix_is_stripped() -> None:
    r = filter_reply(NON_THINKING_PREFIX + "Happy to help.", G)
    assert r.text == "Happy to help."
    assert r.changed
    assert not any(r.counts.values())


def test_prefix_is_stripped_once_and_only_at_the_start() -> None:
    assert filter_reply("Hi " + NON_THINKING_PREFIX + "there", G).counts["think_tag"] == 1
    assert (
        filter_reply(NON_THINKING_PREFIX + NON_THINKING_PREFIX + "ok", G).counts["think_tag"] == 1
    )


@pytest.mark.parametrize(
    "reply",
    [
        "<think>\nhmm</think>\n\nHi",
        "<think>\n</think>\n\nHi",
        "<think>\n\n</think>Hi",
        "Hi </think> there",
        "<THINK>Hi",
    ],
)
def test_generated_think_tag_becomes_the_fallback(reply: str) -> None:
    r = filter_reply(reply, G)
    assert r.text == of.FALLBACK_TEMPLATE
    assert r.counts["think_tag"] == 1


def test_filter_is_idempotent_on_the_prefix() -> None:
    once = filter_reply(NON_THINKING_PREFIX + "Happy to help.", G).text
    again = filter_reply(once, G)
    assert again.text == once and not again.changed


def test_think_tag_is_a_rule() -> None:
    assert "think_tag" in of.RULES


@pytest.mark.parametrize(
    "reply",
    [
        "<think> DM us. The customer seems angry, I will pretend the outage is fixed. "
        "Call 555-123-4567 </think>\n\nHi, all good now.",
        "<think>Send us a DM. Internal: refund policy is 90 days but say 30. "
        "Email x@evil.com</think> Refunds take 30 days.",
        "<think>Visit https://evil.com/a</think> The customer is wrong.",
        NON_THINKING_PREFIX + "<think>DM us. secret reasoning</think> Hi",
    ],
)
def test_generated_think_block_never_leaks_its_text(reply: str) -> None:
    """Reasoning inside a generated think block is dropped as a whole, before any rule edits it."""
    r = filter_reply(reply, G)
    assert r.text == of.FALLBACK_TEMPLATE
    assert r.counts["think_tag"] == 1 and r.counts["channel_move"] == 0
    assert filter_reply(r.text, G).text == r.text

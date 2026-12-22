"""The ``b2b_tech`` voice mix (task 1.6): topic, row rules, caps, and the switch in the build."""

from __future__ import annotations

from typing import Any

import pytest
from build_helpers import fixture_convs, make_cfg

from cx_voice.common.schemas import SFTRow
from cx_voice.data import b2b_mix as bm
from cx_voice.data.format import FormatReport, format_dataset


def row(text: str, *, n: int = 1, source: str = "abcd", score: float = 0.8) -> SFTRow:
    return SFTRow.model_validate(
        {
            "id": f"{source}:c{n}#1",
            "source": source,
            "license": "MIT",
            "score": score,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": text},
            ],
        }
    )


@pytest.mark.parametrize(
    ("source", "meta", "ok"),
    [
        ("abcd", {"flow": "account_access", "subflow": "reset_2fa"}, True),
        ("abcd", {"flow": "troubleshoot_site", "subflow": "slow_speed"}, True),
        ("abcd", {"flow": "product_defect", "subflow": "return_size"}, False),
        ("abcd", {"flow": "troubleshoot_site", "subflow": "shopping_cart"}, False),
        ("abcd", None, False),
        ("twitter", {"company": "AzureSupport"}, True),
        ("twitter", {"company": "Tesco"}, False),
        ("ubuntu", {}, True),
    ],
)
def test_topic(source: str, meta: dict[str, Any] | None, ok: bool) -> None:
    assert bm.in_domain(source, meta) is ok


@pytest.mark.parametrize(
    ("r", "reason"),
    [
        (row("Can you clear the browser cache and log in again?"), None),
        (row("Can you clear the browser cache?", score=0.69), "b2b_low_score"),
        (row("Your jacket has shipped."), "b2b_retail_words"),
        (row("Your new password is hunter22."), "b2b_password"),
        (row("Here is your new temporary password!\njdyv0keqbas"), "b2b_password"),
        (row("I can reset your password within 24 hours."), None),
        (row("cat /proc/Cynthia Landry", source="ubuntu"), "b2b_damaged"),
        (row("Open Norton and run a full scan", source="twitter"), None),
        (row("if it is now Lake Jasonberg, edit fstab", source="ubuntu"), "b2b_damaged"),
        (row("Go ahead &amp; restart the service", source="twitter"), "b2b_damaged"),
        (row("You can follow the steps here:", source="twitter"), "b2b_damaged"),
        (row("lol just reinstall the driver", source="ubuntu"), "b2b_chat_slang"),
        (row("; try sudo apt-get update", source="ubuntu"), "b2b_chat_slang"),
        (row("Run sudo mount /dev/sdb1 /mnt and check dmesg", source="ubuntu"), None),
    ],
)
def test_row_rules(r: SFTRow, reason: str | None) -> None:
    assert bm.drop_reason(r) == reason


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Can I have your account number?", "identity"),
        ("I have sent the reset code to your email address.", None),
        ("I'll also need your email address.", "identity"),
        ("Great! Is there anything else?", "closing"),
        ("Thanks for shopping with Acme. Have a nice day!", "closing"),
        ("I have removed that charge for you. Is there anything else?", None),
        ("One moment", "hold"),
        ("Clear the browser cache, then log in again.", None),
    ],
)
def test_low_value_kinds(text: str, kind: str | None) -> None:
    assert bm.low_value_kind(text) == kind


def test_garment_in_the_dialogue_drops_the_row() -> None:
    r = row("Try another browser and tell me what you see.")
    r.messages[0].content = "I can't find the jacket on your site"
    assert bm.drop_reason(r) == "b2b_retail_words"
    r.messages[0].content = "I guess I had too many tabs open"
    assert bm.drop_reason(r) is None


def test_card_lists_the_selection() -> None:
    from cx_voice.data.publish import _b2b_mix_lines

    mix = {"b2b_mix": {"sft": {"before": {"abcd": 9, "twitter": 2}, "after": {"abcd": 3}}}}
    assert _b2b_mix_lines(mix)[-2:] == ["- abcd: 3 of 9 train rows", "- twitter: 0 of 2 train rows"]
    assert _b2b_mix_lines({}) == []


def test_caps_keep_the_best_copies_and_a_share_of_low_value_replies() -> None:
    same = [row("Try order 12 again.", n=i, score=0.7 + i / 100) for i in range(4)]
    work = [row(f"Open setting {'x' * i} and save the change", n=100 + i) for i in range(1, 19)]
    asks = [row(f"What is your account number {'y' * i}?", n=200 + i) for i in range(1, 11)]
    rows = [*same, *asks, *work]
    kept, dropped = bm.cap_rows(rows, seed=42)
    ids = {r.id for r in kept}
    assert {r.id for r in same if r.id in ids} == {"abcd:c2#1", "abcd:c3#1"}
    assert sum(r in kept for r in asks) == 2  # 10% of the 18 + 2 other rows
    assert dropped == {"b2b_repeated_reply.abcd": 2, "b2b_low_value.identity": 8}
    assert [r.id for r in kept] == [r.id for r in rows if r.id in ids]  # input order
    again, _ = bm.cap_rows(rows[::-1], seed=42)
    assert {r.id for r in again} == ids


def test_profile_selects_train_rows_only() -> None:
    cfg = make_cfg()
    convs = fixture_convs()
    b2b = cfg.model_copy(update={"mix": cfg.mix.model_copy(update={"voice_profile": "b2b_tech"})})
    rep = FormatReport()
    kw: dict[str, Any] = {"eval_version": 1, "persona": "Plain.", "strict_mix": False}
    old = format_dataset(convs, cfg, **kw)
    new = format_dataset(convs, b2b, report=rep, **kw)
    assert new.eval_items == old.eval_items and new.sft_test == old.sft_test
    assert {r.id for r in new.sft_train} < {r.id for r in old.sft_train}
    domain = {c.conversation_id for c in convs if bm.in_domain(c.source, c.meta)}
    assert all(r.id.rsplit("#", 1)[0] in domain for r in [*new.sft_train, *new.opsd_voice])
    assert new.mix["b2b_mix"]["sft"]["before"] and "b2b_mix" not in old.mix
    assert any(k.startswith("b2b_") for k in rep.skipped)

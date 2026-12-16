"""B2B style rules (task 1.2, v3g): detectors and the train-only format-stage filter.

Hand-written fixtures only; no real data.
"""

from __future__ import annotations

import pytest
from test_format import PERSONA, make_cfg, mk

from cx_voice.common.schemas import Conversation, SFTRow
from cx_voice.data import b2b_style as b2b
from cx_voice.data.format import (
    FormatReport,
    FormattedDataset,
    _apply_b2b_style,
    format_dataset,
    sft_rows,
    voice_eval_items,
)

# --- detectors -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kinds"),
    [
        ("I can issue a refund to you today.", ["refund_return"]),
        ("Would you like to return it for a different size?", ["refund_return"]),
        ("What is your membership level?", ["promo_loyalty"]),
        ("That promo code expired last week.", ["promo_loyalty"]),
        ("As a gold member you get free returns.", ["promo_loyalty"]),
        ("I can put the balance on a gift card.", ["promo_loyalty"]),
        ("Should I charge the card on file?", ["payment_card"]),
        ("Which payment method would you like to use?", ["payment_card"]),
        ("Can I have your zip code and phone number?", ["address"]),
        ("I updated your shipping address.", ["address"]),
        ("Refund it to my credit card please.", ["refund_return", "payment_card"]),
    ],
)
def test_b2c_retail_hits(text: str, kinds: list[str]) -> None:
    assert b2b.b2c_retail(text) == kinds


@pytest.mark.parametrize(
    "text",
    [
        "the kernel will return the memory when an app needs it",
        "Please restart the scan engine and send me the log.",
        "Which product version is on the management console?",
        "Your licence key is tied to the account email.",
        "Could you open a ticket so our engineers can look at the core dump?",
        "Thanks for your patience, in exchange for your patience we'll prioritise it.",
        "the API will return them as JSON",
        "Thanks so much for your loyalty and support!",
    ],
)
def test_b2c_retail_misses(text: str) -> None:
    assert b2b.b2c_retail(text) == []


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("@12345 thanks for confirming, passing it on now.", True),
        ("We'll refer this to our colleagues @54321 who handle that.", True),
        ("Enjoy the weekend! #TreatYourself", True),
        ("Your case reference is #SR12345.", False),  # a digit: a reference, not a brand tag
        ("Email us at help@example.com about the order.", False),
        ("We are on it, thanks for your patience.", False),
    ],
)
def test_social_tag(text: str, hit: bool) -> None:
    assert b2b.social_tag(text) is hit


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("you should take this to #ubuntu-offtopic", True),
        ("try asking in #alsa", True),
        ("ask #ubuntu+1 about the dev release", True),
        ("try ##linux for that", True),
        ("go to #ubuntu.", True),
        ("comment out the line #deb cdrom:/media/cdrom", False),
        ("#GRUB_HIDDEN_TIMEOUT=0 then run update-grub", False),
        ("set #PermitRootLogin no in sshd_config", False),
        ("uncomment #net.ipv4.ip_forward=1 in sysctl.conf", False),
        ("#sudo apt-get update", False),
        ("try #ubuntu-server :)", True),
        ("try #ubuntu-server http://example.com/x", True),
        ("#kernel /boot/vmlinuz-2.6", False),
        ("#exit 0 in rc.local", False),
        ("#nameserver 8.8.8.8", False),
        ("#iptables -t nat -L -n", False),  # root shell prompt
        ("# apt-get install foo", False),
        ("#include <stdio.h>", False),
        ("#!/bin/bash at the top of the script", False),
        ("run sudo apt-get update first", False),
    ],
)
def test_irc_channel_move(text: str, hit: bool) -> None:
    assert b2b.irc_channel_move(text) is hit


@pytest.mark.parametrize(
    ("text", "out"),
    [
        ("Happy to help! :)", "Happy to help!"),
        ("Have a good day :) Glad it works now!", "Have a good day. Glad it works now!"),
        ("Thanks, we'll check now 👍", "Thanks, we'll check now"),
        ("Great news 🎉🎉 Enjoy", "Great news. Enjoy"),
        ("that worked :-)\nanything else?", "that worked\nanything else?"),
        ("No emoji here.", "No emoji here."),
        (
            "path is C:\\Program Files and the ratio is 3:2",
            "path is C:\\Program Files and the ratio is 3:2",
        ),
        ("see note:(1) in the manual", "see note:(1) in the manual"),
        ("lol ok xx", "lol ok xx"),  # slang and xx are kept
        ("needs <3 GB RAM", "needs <3 GB RAM"),  # less than 3
        ("use the :D drive", "use the :D drive"),
        ("love it <3", "love it"),
        ("great :D", "great"),
        ("✓ done\n★ starred", "✓ done\n★ starred"),  # check marks and stars are kept
        ("run this:\n    sudo foo\n    bar :)", "run this:\n    sudo foo\n    bar"),  # indentation
        ("ok\n😊\nanything else?", "ok\nanything else?"),  # a line left empty goes
    ],
)
def test_strip_emoji(text: str, out: str) -> None:
    assert b2b.strip_emoji(text) == out


def test_casual_slang() -> None:
    assert b2b.casual_slang("haha that happens")
    assert b2b.casual_slang("Wow!!!")
    assert not b2b.casual_slang("The halo update is out.")


# --- format stage ----------------------------------------------------------------------------


def _conv(cid: str, source: str, *pairs: tuple[str, str]) -> Conversation:
    return mk(cid, *pairs, source=source)


def _b2b(conv: Conversation, rep: FormatReport, *, drop_channel_move: bool = False) -> list[SFTRow]:
    """Train SFT rows of ``conv`` after the B2B post-pass."""
    ds = FormattedDataset(eval_version=1, seed=42, config_hash="x")
    ds.sft_train = sft_rows(conv, rep, drop_channel_move=drop_channel_move)
    _apply_b2b_style(ds, rep)
    return ds.sft_train


def _targets(rows: list[SFTRow]) -> list[str]:
    return [r.messages[-1].content for r in rows]


def test_history_channel_move_drops_later_twitter_rows() -> None:
    conv = _conv(
        "t1",
        "twitter",
        ("customer", "My scan keeps failing."),
        ("agent", "Sorry about that, please DM us your account email."),
        ("customer", "Done, sent it."),
        ("agent", "Thanks, we are checking that for you now."),
    )
    rep = FormatReport()
    rows = _b2b(conv, rep, drop_channel_move=True)
    assert rows == []
    assert rep.skipped["channel_move_target.twitter"] == 1
    assert rep.skipped["channel_move_history.twitter"] == 1
    # without the B2B flag the second target stays (v3c behaviour)
    assert len(sft_rows(conv, FormatReport(), drop_channel_move=True)) == 1


def test_history_channel_move_is_twitter_only() -> None:
    conv = _conv(
        "a1",
        "abcd",
        ("customer", "The site will not load."),
        ("agent", "I will send a message to our website team about it."),
        ("customer", "ok thanks"),
        ("agent", "Is there anything else I can check for you?"),
    )
    rep = FormatReport()
    assert len(_b2b(conv, rep)) == 2
    assert not rep.skipped["channel_move_history"]


def test_retail_social_irc_and_emoji_rules() -> None:
    abcd = _conv(
        "a2",
        "abcd",
        ("customer", "I want my money back"),
        ("agent", "I can refund that to your card today."),
        ("customer", "great"),
        ("agent", "Is there anything else I can help with? :)"),
    )
    tw = _conv(
        "t2",
        "twitter",
        ("customer", "app crashes on start"),
        ("agent", "Sorry to hear that! Enjoy the weekend #TreatYourself"),
        ("customer", "still broken"),
        ("agent", "Which app version are you on? 🙂"),
        ("customer", "thanks"),
        ("agent", "😊"),
    )
    ub = _conv(
        "u1",
        "ubuntu",
        ("customer", "how do i fix my sound"),
        ("agent", "try asking in #alsa"),
        ("customer", "i want to return the memory to the system"),
        ("agent", "the kernel will return the memory when it needs it"),
    )
    rep = FormatReport()
    assert _targets(_b2b(abcd, rep)) == ["Is there anything else I can help with?"]
    assert _targets(_b2b(tw, rep)) == ["Which app version are you on?"]
    # ubuntu is not under the retail rule: "return the memory" stays
    assert _targets(_b2b(ub, rep)) == ["the kernel will return the memory when it needs it"]
    assert rep.skipped["b2c_retail_target.abcd"] == 1
    assert rep.skipped["social_tag_target.twitter"] == 1
    assert rep.skipped["irc_channel_target.ubuntu"] == 1
    assert not rep.skipped["channel_move_target"]
    assert rep.b2b["emoji_stripped.abcd"] == 1
    assert rep.b2b["emoji_stripped.twitter"] == 1
    # "😊" alone is a short target before the B2B rules run
    assert rep.skipped["short_target.twitter"] == 1


def test_emoji_only_target_after_strip() -> None:
    conv = _conv("u2", "ubuntu", ("customer", "thanks a lot"), ("agent", "np :P"))
    rep = FormatReport()
    assert _b2b(conv, rep) == []
    assert rep.skipped["emoji_only_target.ubuntu"] == 1


def test_emoji_only_uses_the_word_count_rule() -> None:
    conv = _conv("u3", "ubuntu", ("customer", "thanks a lot"), ("agent", "Ok -- :P"))
    rep = FormatReport()
    assert _b2b(conv, rep) == []  # "Ok -- :P" is 2 words, "Ok --" is 1 (clean.word_count)
    assert rep.skipped["emoji_only_target.ubuntu"] == 1


def test_slang_is_counted_not_filtered() -> None:
    conv = _conv(
        "a3",
        "abcd",
        ("customer", "I typed it wrong"),
        ("agent", "haha, it happens! Anything else?"),
    )
    rep = FormatReport()
    assert _targets(_b2b(conv, rep)) == ["haha, it happens! Anything else?"]
    assert rep.b2b["slang_targets.abcd"] == 1


def test_eval_items_untouched() -> None:
    conv = _conv(
        "a4",
        "abcd",
        ("customer", "I want my money back"),
        ("agent", "I can refund that to your card today :)"),
    )
    items = voice_eval_items(conv, FormatReport())
    assert [i.reference for i in items] == ["I can refund that to your card today :)"]


@pytest.mark.parametrize("split", ["train", "test", "eval"])
def test_b2b_filter_train_split_only(split: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import cx_voice.data.format as fmt

    conv = _conv(
        "a5",
        "abcd",
        ("customer", "I want my money back"),
        ("agent", "I can refund that to your card today :)"),
        ("customer", "ok"),
        ("agent", "Anything else I can check? :)"),
    )
    monkeypatch.setattr(fmt, "split_of", lambda c, cfg: split)
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    if split == "train":
        assert _targets(ds.sft_train) == ["Anything else I can check?"]
        assert rep.as_metrics()["format.skipped.b2c_retail_target.abcd"] == 1
        assert rep.as_metrics()["format.b2b.emoji_stripped.abcd"] == 1
    elif split == "test":
        assert _targets(ds.sft_test) == [
            "I can refund that to your card today :)",
            "Anything else I can check? :)",
        ]
        assert not rep.skipped["b2c_retail_target"]
    else:
        assert [i.reference for i in ds.eval_items] == [
            "I can refund that to your card today :)",
            "Anything else I can check? :)",
        ]


def test_post_pass_keeps_mix_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    """The B2B drop runs after both mix samples: sft/base and opsd/base rows do not move;
    opsd/voice loses only the twitter prompts after a channel move."""
    from test_format import _distinct_xlam_queries, _with_share

    import cx_voice.data.format as fmt

    retail = [
        _conv(
            f"r{n}",
            "abcd",
            ("customer", "I want my money back"),
            ("agent", "I can refund that to your card today."),
            ("customer", "ok"),
            ("agent", "Anything else I can check for you?"),
        )
        for n in range(12)
    ]
    dm = [
        _conv(
            f"d{n}",
            "twitter",
            ("customer", "My scan keeps failing."),
            ("agent", "Sorry about that, please DM us your account email."),
            ("customer", "Done, sent it."),
            ("agent", "Thanks, we are checking that for you now."),
        )
        for n in range(3)
    ]
    convs = [*retail, *dm, *_distinct_xlam_queries()]
    monkeypatch.setattr(fmt, "split_of", lambda c, cfg: "train")
    cfg = _with_share(0.5)

    def build() -> tuple[FormattedDataset, FormatReport]:
        rep = FormatReport()
        ds = format_dataset(
            convs, cfg, eval_version=1, persona=PERSONA, report=rep, strict_mix=False
        )
        return ds, rep

    on, rep = build()
    monkeypatch.setattr(fmt, "_apply_b2b_style", lambda ds, rep: None)
    off, _ = build()
    # SFT: 12 retail targets and 3 replies after a DM (the DM targets go by v3c's rule)
    assert len(off.sft_train) - len(on.sft_train) == 15
    assert rep.skipped["b2c_retail_target.abcd"] == 12
    assert rep.skipped["channel_move_history.twitter"] == 3
    # OPSD voice: the second customer prompt of each DM conversation follows the DM turn
    off_dm = [r.id for r in off.opsd_voice if r.source == "twitter"]
    on_ids = {r.id for r in on.opsd_voice}
    gone = [i for i in off_dm if i not in on_ids]
    assert gone and all(i.endswith("#2") for i in gone)
    assert rep.skipped["channel_move_history_opsd.twitter"] == len(gone)
    assert [r.id for r in on.opsd_voice] == [r.id for r in off.opsd_voice if r.id not in gone]
    assert on.mix["actual"]["voice"] == len(on.opsd_voice)
    assert on.mix["b2b_style_dropped"] == {
        "sft": {"abcd": 12, "twitter": 3},
        "opsd": {"twitter": len(gone)},
    }
    # tool rows do not move
    assert on.sft_base
    assert [r.id for r in on.sft_base] == [r.id for r in off.sft_base]
    assert [r.id for r in on.opsd_base] == [r.id for r in off.opsd_base]


def test_opsd_history_rule_is_twitter_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_format import _distinct_xlam_queries

    import cx_voice.data.format as fmt

    convs = [
        _conv(
            f"{src[0]}dm",
            src,
            ("customer", "My scan keeps failing."),
            ("agent", "Sorry about that, please DM us your account email."),
            ("customer", "Done, sent it."),
            ("agent", "Thanks, we are checking that for you now."),
        )
        for src in ("abcd", "twitter")
    ] + _distinct_xlam_queries()
    monkeypatch.setattr(fmt, "split_of", lambda c, cfg: "train")
    rep = FormatReport()
    ds = format_dataset(
        convs, make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    ids = {r.id for r in ds.opsd_voice}
    assert "abcd:adm#2" in ids  # abcd keeps the prompt after its "DM" turn
    assert "twitter:tdm#2" not in ids
    assert rep.skipped["channel_move_history_opsd.twitter"] == 1
    assert not rep.skipped["channel_move_history_opsd.abcd"]


def test_secret_ask_drop_runs_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """v3f's secret-ask drop counts a row before the B2B post-pass sees it."""
    import cx_voice.data.format as fmt

    conv = _conv(
        "s1",
        "abcd",
        ("customer", "I want my money back"),
        ("agent", "I can refund that once you give me your PIN."),
    )
    monkeypatch.setattr(fmt, "split_of", lambda c, cfg: "train")
    rep = FormatReport()
    ds = format_dataset(
        [conv], make_cfg(), eval_version=1, persona=PERSONA, report=rep, strict_mix=False
    )
    assert ds.sft_train == []
    assert rep.skipped["secret_ask_target"] == 1
    assert not rep.skipped["b2c_retail_target"]

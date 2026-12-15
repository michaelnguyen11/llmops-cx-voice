"""Gold-reply normalisation for ``--reference human`` (task 4.3)."""

from __future__ import annotations

import pytest

from cx_voice.eval import gold_norm as g


@pytest.mark.parametrize(
    ("raw", "source", "want", "rules"),
    [
        ("More card &amp; full address?", "twitter", "More card & full address?", ["unescape"]),
        ("@513562 Thanks for the DM!", "twitter", "Thanks for the DM!", ["handle"]),
        ("@1 Hi there\n@1 Seat C is yours.", "twitter", "Hi there\nSeat C is yours.", ["handle"]),
        ("linked to your account-Rachel", "twitter", "linked to your account", ["signoff"]),
        ("I'll meet you there. *HollyAdams", "twitter", "I'll meet you there.", ["signoff"]),
        ("the ref details.\n^Dawn", "twitter", "the ref details.", ["signoff"]),
        (
            "remove the F&amp;F number. TT",
            "twitter",
            "remove the F&F number.",
            ["unescape", "signoff"],
        ),
        (
            "send via DM please ? Thanks- Russell",
            "twitter",
            "send via DM please ? Thanks",
            ["signoff"],
        ),
        ("as proof of purchase. Kaitlyn", "twitter", "as proof of purchase.", ["signoff"]),
        ("Hope this helps! Take care, Frank", "twitter", "Hope this helps! Take care", ["signoff"]),
        ("5 business days.\\", "abcd", "5 business days.", ["junk"]),
    ],
)
def test_rules(raw: str, source: str, want: str, rules: list[str]) -> None:
    assert g.normalise(raw, source) == (want, rules)


@pytest.mark.parametrize(
    ("raw", "source"),
    [
        ("We just got back to you via DM, Walter.", "twitter"),  # addressing the customer
        ("Let me know when you can. Thanks", "twitter"),
        ("in the app store soon. Thx", "twitter"),
        ("ok so try this. Dan", "abcd"),  # sign-offs are a Twitter rule only
        ("proces\nprocess refunds, out website", "abcd"),  # typos and self-corrections stay
        ("i've also heard that, its fine :P", "ubuntu"),  # casing, punctuation, emoticons stay
        ("Seat C, 26A to Wadefurt.", "twitter"),  # redaction place surrogates stay
        ("Thanks for choosing T-Mobile", "twitter"),  # hyphenated words are not signatures
        ("Connect it on Wi-Fi", "twitter"),
        ("We are here to help. Anytime", "twitter"),
        ("Cheers Mate", "twitter"),
    ],
)
def test_kept_as_written(raw: str, source: str) -> None:
    assert g.normalise(raw, source) == (raw, [])


def test_a_name_the_customer_used_is_theirs_not_a_signature() -> None:
    assert g.normalise("Thanks, Sarah", "twitter", "hi it's Sarah here") == ("Thanks, Sarah", [])
    assert g.normalise("Thanks, Sarah", "twitter", "hello") == ("Thanks", ["signoff"])
    item = {"id": "twitter:x#1", "context": [{"role": "user", "content": "I'm Sarah"}]}
    assert g.apply([item], ["Done. Sarah"], "v1").replies == ["Done. Sarah"]


@pytest.mark.parametrize("raw", ["Happy New Year!", "Happy Black Friday!", "Happy Cyber Monday"])
def test_holidays_are_not_redaction_slips(raw: str) -> None:
    assert g.exclusion(raw) is None


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("Please contact us via phone/live chat here:.", "stripped_link"),
        ("a product request here though:. Take care", "stripped_link"),
        ("This link will help with iOS update information:", "stripped_link"),
        ("via the link below? I'll pop on a refund.", "stripped_link"),
        ("Thanks for letting us know. Happy Angela Edwards", "redaction_false_positive"),
    ],
)
def test_exclusions(raw: str, reason: str) -> None:
    assert g.exclusion(raw) == reason


def test_link_with_a_url_is_kept() -> None:
    assert g.exclusion("the link below: https://example.com/help") is None
    assert g.exclusion("Your order: shipped. Anything else?") is None


def test_apply_counts_and_keeps_raw_for_excluded() -> None:
    items = [
        {"id": "twitter:a#1"},
        {"id": "twitter:b#1"},
        {"id": "abcd:c#1"},
        {"id": "twitter:d#1", "source": "twitter"},
        {"id": "abcd:e#1"},
    ]
    gold = ["Hi &amp; bye. Rita", "chat here:.", "plain", "@1 @2", "Happy Angela Edwards"]
    res = g.apply(items, gold, "v1")
    assert res.replies == ["Hi & bye.", "chat here:.", "plain", "@1 @2", "Happy Angela Edwards"]
    assert res.excluded == {
        "twitter:b#1": "stripped_link",
        "twitter:d#1": "empty",
        "abcd:e#1": "redaction_false_positive",
    }
    doc = res.doc()
    assert doc["changed"] == 1 and doc["changed_by_rule"] == {"signoff": 1, "unescape": 1}
    assert doc["excluded"] == 3 and doc["excluded_by_reason"] == {
        "empty": 1,
        "redaction_false_positive": 1,
        "stripped_link": 1,
    }
    with pytest.raises(ValueError, match="unknown gold normalisation"):
        g.apply(items, gold, "v9")

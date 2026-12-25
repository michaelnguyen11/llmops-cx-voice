"""Gold-reply normalisation for ``--reference human`` (task 4.3)."""

from __future__ import annotations

import pytest

from cx_voice.eval import gold_norm as g


@pytest.mark.parametrize(
    ("raw", "want", "rules"),
    [
        ("Set host &amp; port in the config?", "Set host & port in the config?", ["unescape"]),
        ("@513562 Thanks for the logs!", "Thanks for the logs!", ["handle"]),
        ("@1 Hi there\n@1 The fix is in 7.2.", "Hi there\nThe fix is in 7.2.", ["handle"]),
        ("restart the agent service.\\", "restart the agent service.", ["junk"]),
        ("@7 Use &lt;id&gt; here. |", "Use <id> here.", ["unescape", "handle", "junk"]),
    ],
)
def test_rules(raw: str, want: str, rules: list[str]) -> None:
    assert g.normalise(raw) == (want, rules)


@pytest.mark.parametrize(
    "raw",
    [
        "Let me know when you can. Thanks",
        "ok so try this. Dan",  # a name at the end stays: the build strips signatures
        "proces\nprocess exits, with code 1",  # typos and self-corrections stay
        "i've also seen that, its fine :P",  # casing, punctuation, emoticons stay
        "The cluster in Wadefurt is back.",  # redaction place surrogates stay
        "Connect it on Wi-Fi",
    ],
)
def test_kept_as_written(raw: str) -> None:
    assert g.normalise(raw) == (raw, [])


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
    items = [{"id": f"jira:{k}#1"} for k in "abcde"]
    gold = ["Hi &amp; bye. |", "docs here:.", "plain", "@1 @2", "Happy Angela Edwards"]
    res = g.apply(items, gold, "v1")
    assert res.replies == ["Hi & bye.", "docs here:.", "plain", "@1 @2", "Happy Angela Edwards"]
    assert res.excluded == {
        "jira:b#1": "stripped_link",
        "jira:d#1": "empty",
        "jira:e#1": "redaction_false_positive",
    }
    doc = res.doc()
    assert doc["changed"] == 1 and doc["changed_by_rule"] == {"junk": 1, "unescape": 1}
    assert doc["excluded"] == 3 and doc["excluded_by_reason"] == {
        "empty": 1,
        "redaction_false_positive": 1,
        "stripped_link": 1,
    }
    with pytest.raises(ValueError, match="unknown gold normalisation"):
        g.apply(items, gold, "v9")

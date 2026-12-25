"""Which customer messages ask for a reply (task 4.4, spec 2.8)."""

from __future__ import annotations

import pytest

from cx_voice.data.customer_rules import no_reply_reason, own_words

LOG = "```\n2024-01-02T10:11:12 E NETWORK connection refused on the primary node\n```"


@pytest.mark.parametrize(
    "text",
    [
        "How do I resolve this issue?",
        "Can you please send me a link to that page?",
        "I raised the timeout but the import still stops halfway.",
        "Thanks, that worked. But why does the second node need it too?",
        "I need a way to run this without the plugin.",
        "I am not able to view the site at all once my browser points to that page.",
        "We're not able to log in since the update.",
        "We weren't able to log in with the new account.",
        "I have tried to replace the internal version with the new one, but no luck.",
        "Yes, and I also re-indexed and flushed all caches. It changed nothing.",
        f"We get the following error on every start:\n{LOG}\nWhat does it mean?",
    ],
)
def test_messages_that_need_a_reply(text: str) -> None:
    assert no_reply_reason(text, opening=False) is None


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("  ", "empty"),
        ("Thanks!", "too_short"),
        ("Thank you very much for the quick reply, Anna.", "no_request"),
        ("Please let me know if you need anything else from us.", "no_request"),
        ("Please find attached the log files from the server.", "no_request"),
        ("Great, the problem is solved. You can close this ticket.", "resolved"),
        ("I am sorry I have bothered you, this issue can be closed.", "resolved"),
        ("Never mind, the error was in my own config file.", "resolved"),
        ("I'll test the new version tomorrow, the error is hard to see.", "will_follow_up"),
        (LOG + "\n" + LOG, "log_only"),
        (
            "Attachment a.png has been added with description: Originally attached to issue #1",
            "automated",
        ),
        ("Why does it fail?\n\nOn Tue, Jan 2, 2018 at 9:00 AM, Ann Lee wrote:", "automated"),
        ("Wie kann ich das Passwort in der Datenbank wieder aendern?", "non_english"),
    ],
)
def test_messages_that_need_no_reply(text: str, reason: str) -> None:
    assert no_reply_reason(text, opening=False) == reason


def test_the_opening_message_is_a_request_by_itself() -> None:
    report = "Date picker shows the wrong format since the fixed release of last week"
    assert no_reply_reason(report, opening=True) is None
    wish = "Add hover text to the icons of the toolbar on the main page"
    assert no_reply_reason(wish, opening=True) is None
    assert no_reply_reason(wish, opening=False) == "no_request"
    assert no_reply_reason(LOG + "\n" + LOG, opening=True) == "log_only"


def test_own_words_leaves_out_code_logs_quotes_and_links() -> None:
    text = f"See https://x.example/a?b=c\n> your words?\n{LOG}\n  at a.b.C(D.java:1)\nIt stops."
    assert own_words(text).split() == ["See", "It", "stops."]

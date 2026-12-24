"""The approved written replies: splits, rules, and what the eval classifier makes of them [1.6]."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from cx_voice.data.grounded_publish import card_files
from cx_voice.data.written_replies import LICENSE, load_written_replies
from cx_voice.eval.grounded_l1 import classify, says_not_covered

WRITTEN = load_written_replies()


def test_every_group_has_train_replies_and_no_text_crosses_splits() -> None:
    assert (len(WRITTEN.not_covered), len(WRITTEN.small_talk)) == (65, 50)
    assert Counter(r.split for r in WRITTEN.not_covered) == {"train": 52, "test": 7, "eval": 6}
    assert Counter(r.split for r in WRITTEN.small_talk) == {"train": 39, "test": 7, "eval": 4}
    splits: dict[str, set[str]] = {}
    for r in (*WRITTEN.not_covered, *WRITTEN.small_talk):
        splits.setdefault(r.text, set()).add(r.split)
    assert [t for t, found in splits.items() if len(found) > 1] == []


def test_the_classifier_reads_every_written_reply_as_intended() -> None:
    assert [r.text for r in WRITTEN.not_covered if classify(r.text) != "abstain"] == []
    assert [r.text for r in WRITTEN.small_talk if classify(r.text) != "small_talk"] == []


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("I'll open a ticket for you.", "rules"),
        ("What is your password?", "rules"),
        ("See https://example.com/help", "URL"),
        (" ", "empty"),
    ],
)
def test_a_reply_that_breaks_the_rules_is_refused(tmp_path: Path, text: str, error: str) -> None:
    path = tmp_path / "w.yaml"
    path.write_text(f'not_covered: {{g: ["{text}"]}}\nsmall_talk: {{}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_written_replies(path)


@pytest.mark.parametrize(
    "text",
    [
        "The guide I found doesn't mention that.",
        "I couldn't find anything about it in the articles. Please open a ticket with support.",
        "Our docs don't cover this, and I don't want to guess. Which version do you use?",
    ],
)
def test_other_wordings_of_not_covered(text: str) -> None:
    assert says_not_covered(text) and classify(text) == "abstain"


@pytest.mark.parametrize(
    "text",
    [
        "The article I found covers this.",
        "The page answers your question.",
        "I can't find that in the docs, but you can renew online.",
        "The documentation doesn't cover that. Restart the server and try again.",
        "The documentation doesn't cover that. The limit is 500 MB.",
        "The documentation doesn't cover that. Have you tried resetting the agent?",
        "Please open a support ticket.",
        "It doesn't apply to managed devices.",
    ],
)
def test_content_is_never_not_covered(text: str) -> None:
    assert not says_not_covered(text)


def test_the_dataset_card_says_which_targets_are_written() -> None:
    manifest = {"files": {}, "reply_sources": {"a#1": "written:not_covered/plain/1"}}
    card = "\n".join(card_files(manifest))
    assert "1 train, test and eval rows" in card and LICENSE in card and "written by Claude" in card
    assert "written by Claude" not in "\n".join(card_files({"files": {}}))

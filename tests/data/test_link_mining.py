"""Link-phrase mining and the committed phrase resource (G.5, spec 2.2 rule 3)."""

from __future__ import annotations

import json

import pytest

from cx_voice.common.schemas import urls_in
from cx_voice.data import link_mining as lm


def mined(texts: list[str], min_count: int = 1) -> dict[str, object]:
    return lm.mine({"abcd": texts}, min_count=min_count)


def templates(doc: dict[str, object]) -> list[str]:
    return [p["template"] for p in doc["phrases"]]  # type: ignore[attr-defined,index]


def test_lead_in_becomes_a_template() -> None:
    doc = mined(["Hope that helps. Here's the article: https://help.example.com/a"])
    assert templates(doc) == ["Here's the article: {{link:n}}"]


def test_case_and_leading_interjection_are_normalised() -> None:
    a = mined(["Sure, HERE'S the link: https://x.example.com/1"])
    b = mined(["here's the link: https://y.example.com/2."])
    assert templates(a) == templates(b) == ["Here's the link: {{link:n}}"]


def test_tail_after_the_url_is_kept_when_short() -> None:
    doc = mined(["Please see this page https://x.example.com/1 for more information."])
    assert templates(doc) == ["Please see this page {{link:n}} for more information"]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Visit Acme Cloud here: https://x.example.com/1", "non_generic_word"),  # brand
        ("Hi @jane here is the link: https://x.example.com/1", "digits_or_symbols"),  # handle
        ("Call 555-1234, link: https://x.example.com/1", "digits_or_symbols"),  # number
        ("Mail bob@acme.com here: https://x.example.com/1", "digits_or_symbols"),
        ("Check " + "the link " * 6 + "here: https://x.example.com/1", "too_long"),
        ("Here: https://x.example.com/1", "fragment"),  # one word
        ("Use https://x.example.com/1", "fragment"),  # a verb and a bare link
        ("Follow the steps in the next link: https://x.example.com/1", "non_generic_word"),
        ("https://x.example.com/1", "bare_url"),
        ("Link https://a.example.com/1 and https://b.example.com/2", "url_context"),
        (
            "Link https://a.example.com/1 and then some long words after the link here",
            "url_context",
        ),
    ],
)
def test_candidates_that_cannot_be_a_closing_line_are_filtered_with_a_reason(
    text: str, reason: str
) -> None:
    doc = mined([text])
    assert doc["phrases"] == []
    assert doc["filtered"][reason] >= 1  # type: ignore[index]


def test_no_kept_template_holds_a_url_digit_or_non_generic_word() -> None:
    texts = [
        "More info here: https://x.example.com/1",
        "Here's the link: www.example.com/zzz",
        "Ask Zed at https://x.example.com/1",
    ]
    for t in templates(mined(texts)):
        assert t.count(lm.PLACEHOLDER) == 1 and urls_in(t) == []
        assert not any(ch.isdigit() for ch in t.replace(lm.PLACEHOLDER, ""))


def test_min_count_and_source_counts_are_recorded() -> None:
    texts = ["More info here: https://x.example.com/1"] * 3 + [
        "Steps here: https://x.example.com/2"
    ]
    doc = lm.mine({"abcd": texts, "twitter": texts[:2]}, min_count=3)
    assert templates(doc) == ["More info here: {{link:n}}"]
    assert doc["phrases"][0]["count"] == 5  # type: ignore[index]
    assert doc["phrases"][0]["by_source"] == {"abcd": 3, "twitter": 2}  # type: ignore[index]
    assert doc["dropped_below_min_count"] == 1
    assert doc["sources"]["abcd"] == {  # type: ignore[index]
        "agent_turns": 4,
        "turns_with_url": 4,
        "urls": 4,
        "kept_candidates": 4,
    }


def test_mining_is_deterministic_and_order_independent() -> None:
    texts = [
        f"{p} https://x.example.com/{i}"
        for i, p in enumerate(["Steps here:", "More info here:"] * 4)
    ]
    assert mined(texts) == mined(list(reversed(texts)))


def test_render_line_and_load_phrases(tmp_path: pytest.TempPathFactory) -> None:
    assert lm.render_line("Steps here: {{link:n}}", 3) == "Steps here: {{link:3}}"
    path = tmp_path / "p.json"  # type: ignore[operator]
    path.write_text(json.dumps({"phrases": [{"template": "Steps here: {{link:n}}"}]}))
    assert lm.load_phrases(path) == ["Steps here: {{link:n}}"]
    path.write_text(json.dumps({"phrases": [{"template": "No placeholder"}]}))
    with pytest.raises(ValueError, match="exactly one"):
        lm.load_phrases(path)
    path.write_text(json.dumps({"phrases": []}))
    with pytest.raises(ValueError, match="exactly one"):
        lm.load_phrases(path)


def test_committed_resource_is_valid_generic_and_pii_free() -> None:
    doc = json.loads(lm.RESOURCE.read_text(encoding="utf-8"))
    phrases = lm.load_phrases()
    assert 3 <= len(phrases) <= lm.MAX_PHRASES
    assert len(set(phrases)) == len(phrases)
    for t in phrases:
        assert lm.reject_reason(t) is None, t  # the same filter the miner applies
    assert {p["template"] for p in doc["phrases"]} == set(phrases)
    assert all(p["count"] >= doc["params"]["min_count"] for p in doc["phrases"])
    assert set(doc["sources"]) == set(lm.SOURCES)
    assert all(doc["sources"][s]["turns_with_url"] > 0 for s in lm.SOURCES)

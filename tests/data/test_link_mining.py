"""Link-phrase mining and the committed phrase resource (G.5, spec 2.2 rule 3)."""

from __future__ import annotations

import json
from pathlib import Path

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
        ("Steps here: https://x.example.com/1", "asserts_page_content"),
        ("Here's how: https://x.example.com/1", "asserts_page_content"),
        ("Just follow the steps at https://x.example.com/1", "asserts_page_content"),
        ("See the instructions here: https://x.example.com/1", "asserts_page_content"),
        ("Here: https://x.example.com/1", "fragment"),  # one word
        ("Use https://x.example.com/1", "fragment"),  # a verb and a bare link
        ("Follow the next link: https://x.example.com/1", "non_generic_word"),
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
        "Details here: https://x.example.com/2"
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


def test_word_lists_are_consistent() -> None:
    assert lm.LINK_NOUNS <= lm.GENERIC_WORDS
    assert not lm.DENY_WORDS & lm.GENERIC_WORDS and not lm.DENY_WORDS & lm.LINK_NOUNS
    assert {"how", "steps", "instructions", "guide", "process"} <= lm.DENY_WORDS


def test_committed_resource_asserts_nothing_about_the_page_and_records_its_sources() -> None:
    doc = json.loads(lm.RESOURCE.read_text(encoding="utf-8"))
    for t in lm.load_phrases():
        assert (
            not {w.lower() for w in t.replace(lm.PLACEHOLDER, " ").replace(":", " ").split()}
            & lm.DENY_WORDS
        )
    assert doc["filtered"].get("asserts_page_content", 0) > 0
    assert set(doc["params"]["deny_words"]) == set(lm.DENY_WORDS)
    src = doc["source_data"]
    assert src["abcd"]["pinned"] is True and src["abcd"]["commit"]
    assert {src[k]["hf_id"] for k in ("twitter", "ubuntu")} and src["twitter"]["pinned"] is True


def test_owner_excluded_tone_phrases_are_filtered_with_their_own_reason() -> None:
    """Owner decision 2026-12-11: exactly these three are dropped; nothing broader."""
    assert {
        "Look here: {{link:n}}",
        "Check out: {{link:n}}",
        "Check this out: {{link:n}}",
    } == lm.OWNER_EXCLUDED
    for text in (
        "Look here: https://x.example.com/1",
        "check out: https://x.example.com/1",
        "Sure, check this out: https://x.example.com/1",
    ):
        doc = mined([text])
        assert doc["phrases"] == [] and doc["filtered"] == {"owner_excluded_tone": 1}  # type: ignore[comparison-overlap]
    for text in (
        "For more info, check out: https://x.example.com/1",  # not named by the owner
        "Check it out: https://x.example.com/1",
    ):
        assert len(mined([text])["phrases"]) == 1  # type: ignore[arg-type]


def test_committed_resource_has_no_owner_excluded_phrase() -> None:
    doc = json.loads(lm.RESOURCE.read_text(encoding="utf-8"))
    phrases = set(lm.load_phrases())
    assert not phrases & lm.OWNER_EXCLUDED
    assert "For more info, check out: {{link:n}}" in phrases
    assert len(phrases) == lm.MAX_PHRASES == 9
    assert doc["filtered"]["owner_excluded_tone"] > 0
    assert not {r["template"] for r in doc["runners_up"]} & (phrases | lm.OWNER_EXCLUDED)


def test_source_data_pins_follow_the_config(tmp_path: Path) -> None:
    rev = "a" * 40
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "data:\n  output_repo: org/x\n  sources:\n"
        "    abcd: {role: voice, url: 'https://github.com/asappresearch/abcd'}\n"
        f"    twitter: {{role: voice, hf_id: a/tw, revision: {rev}}}\n"
        "    ubuntu: {role: voice, hf_id: a/ub}\n"
        "  score: {judge: {backend: claude_cli, model: m}}\n",
        encoding="utf-8",
    )
    out = lm.source_data(cfg)
    assert out["twitter"]["pinned"] is True and out["twitter"]["revision"] == rev
    assert out["ubuntu"]["pinned"] is False

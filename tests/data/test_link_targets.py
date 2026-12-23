"""Target rules 1 to 4: URL -> {{link:n}}, drops, closing line, cap (G.5, spec 2.2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cx_voice.common.links import normalise_url
from cx_voice.common.schemas import (
    RagChunk,
    RetrievalRecord,
    link_problems,
    links_in,
    main_supporting_position,
    urls_in,
)
from cx_voice.data import link_targets as lt
from cx_voice.data.link_targets import (
    build_link_target,
    load_phrases,
    pick_template,
    render_line,
)

PHRASES = ["Here's the article: {{link:n}}", "More info here: {{link:n}}", "Steps here: {{link:n}}"]
SEED = 42
REPLY = "You can renew online up to 30 days early."


def chunk(cid: str, url: str | None = None, source: str | None = None) -> RagChunk:
    return RagChunk(id=cid, title=cid, content=f"content of {cid}", url=url, source_system=source)


def record(retrieved: list[str], distractors: list[str]) -> RetrievalRecord:
    return RetrievalRecord(
        backend="oscar_rag",
        index_version="t",
        query="q",
        top_k=3,
        called_at="2026-01-01T00:00:00Z",
        retrieved_ids=retrieved,
        distractor_ids=distractors,
    )


def build(
    reply: str, chunks: list[RagChunk], distractors: list[str], row_id: str = "r#1"
) -> lt.LinkTarget:
    rec = record([c.id for c in chunks], distractors)
    return build_link_target(reply, chunks, rec, PHRASES, seed=SEED, row_id=row_id)


FEES = chunk("fees")  # not linkable
RENEW = chunk("renew", "https://dmv.example.gov/renew")
OTHER = chunk("other", "https://dmv.example.gov/other")
MD2D = chunk("md", None, "multidoc2dial")


# --- rule 1: matching URL -> placeholder ------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://dmv.example.gov/renew",
        "http://dmv.example.gov/renew",  # other scheme
        "dmv.example.gov/renew",  # no scheme
        "https://www.DMV.example.gov/renew/",  # www, host case, trailing slash
        "https://dmv.example.gov/renew?utm_source=chat#top",  # tracking and fragment
    ],
)
def test_matching_url_becomes_the_placeholder_and_nothing_else_changes(url: str) -> None:
    got = build(f"Renew at {url}. It takes 5 minutes.", [FEES, RENEW], ["fees"])
    assert got.drop is None and got.mapped == 1 and got.appended is None
    assert got.target == "Renew at {{link:2}}. It takes 5 minutes."


def test_version_segment_url_matches() -> None:
    docs = chunk("docs", "https://docs.example.com/core/v5.2/install")
    got = build("See https://docs.example.com/core/5.3/install for steps.", [FEES, docs], ["fees"])
    assert got.target == "See {{link:2}} for steps." and got.mapped == 1
    assert normalise_url("https://docs.example.com/core/latest/install") == normalise_url(
        docs.url or ""
    )


def test_only_the_url_span_is_replaced_trailing_punctuation_kept() -> None:
    got = build("Go to (https://dmv.example.gov/renew).", [RENEW], [])
    assert got.target == "Go to ({{link:1}})."


def test_two_urls_map_to_two_chunks() -> None:
    reply = "Renew: https://dmv.example.gov/renew\nOther: https://dmv.example.gov/other"
    got = build(reply, [RENEW, OTHER], [])
    assert got.target == "Renew: {{link:1}}\nOther: {{link:2}}" and got.mapped == 2


def test_shared_url_links_the_main_supporting_chunk_not_the_distractor() -> None:
    dup = chunk("dup", "https://dmv.example.gov/renew")  # a distractor with the same url
    got = build("Renew at https://dmv.example.gov/renew", [dup, RENEW], ["dup"])
    assert got.target == "Renew at {{link:2}}"


# --- rule 2: other URL -> drop ----------------------------------------------------------------


def test_url_not_in_context_drops_the_row() -> None:
    got = build("Try https://elsewhere.example.org/page", [FEES, RENEW], ["fees"])
    assert got.target is None and got.drop == "url_not_in_context"


def test_one_unmatched_url_among_matched_drops_the_row() -> None:
    reply = "https://dmv.example.gov/renew or https://elsewhere.example.org/x"
    assert build(reply, [RENEW], []).drop == "url_not_in_context"


def test_bare_domain_counts_as_a_url() -> None:
    assert build("Visit ssa.gov for details.", [MD2D], []).drop == "url_not_in_context"


def test_multidoc2dial_chunk_has_no_url_so_any_url_drops() -> None:
    assert build("See https://ssa.gov/x", [MD2D], []).drop == "url_not_in_context"


def test_url_on_a_non_supporting_chunk_is_dropped_not_mapped() -> None:
    """Decision: a URL shared only by a distractor is not mapped (L2: the claim must be backed by
    the linked chunk, and a distractor never backs it); it is dropped, counted apart."""
    got = build("Fees: https://dmv.example.gov/other", [RENEW, OTHER], ["other"])
    assert got.target is None and got.drop == "url_not_supporting"


def test_glued_url_cannot_be_a_standalone_placeholder() -> None:
    got = build("link:https://dmv.example.gov/renew", [RENEW], [])
    assert got.drop == "link_malformed"


def test_reply_with_look_alike_placeholder_is_dropped() -> None:
    assert build("Use {{link:9}} please", [RENEW], []).drop == "link_malformed"
    assert build("Use {{ link:1 }} please", [RENEW], []).drop == "link_malformed"


# --- rule 4: at most 2 ------------------------------------------------------------------------


def test_three_links_drop_and_two_are_kept() -> None:
    u = "https://dmv.example.gov/renew"
    assert build(f"{u} and {u} and {u}", [RENEW], []).drop == "too_many_links"
    two = build(f"First {u} then {u}", [RENEW], [])
    assert two.drop is None and links_in(two.target or "") == [1, 1] and two.mapped == 2


# --- rule 3: appended line --------------------------------------------------------------------


def test_closing_line_is_appended_and_the_reply_is_byte_identical() -> None:
    got = build(REPLY, [FEES, RENEW], ["fees"])
    assert got.drop is None and got.mapped == 0 and got.appended in PHRASES
    assert got.target is not None
    line = got.appended.replace("{{link:n}}", "{{link:2}}")  # type: ignore[union-attr]
    assert got.target == REPLY + "\n" + line
    assert got.target[: -len("\n" + line)].encode() == REPLY.encode()
    assert (
        links_in(got.target) == [2]
        and link_problems(got.target, [FEES, RENEW], links_allowed=True) == []
    )
    assert urls_in(got.target) == []


def test_line_points_to_the_main_supporting_chunk() -> None:
    # retrieved order: other first, so it is the main supporting chunk although it comes second
    chunks = [RENEW, OTHER, FEES]
    rec = record(["other", "renew", "fees"], ["fees"])
    assert main_supporting_position(chunks, rec) == 2
    got = build_link_target(REPLY, chunks, rec, PHRASES, seed=SEED, row_id="x")
    assert links_in(got.target or "") == [2]


def test_multidoc2dial_main_chunk_is_linkable_so_the_line_is_appended() -> None:
    got = build(REPLY, [FEES, MD2D], ["fees"])
    assert got.appended is not None and links_in(got.target or "") == [2]


def test_nothing_is_appended_when_the_main_chunk_is_not_linkable() -> None:
    got = build(REPLY, [FEES, RENEW], ["renew"])  # fees (no url) is the only supporting chunk
    assert got.target == REPLY and got.appended is None and got.main_linkable is False


def test_no_line_is_appended_when_the_reply_already_links() -> None:
    got = build("Renew at https://dmv.example.gov/renew", [FEES, RENEW], ["fees"])
    assert got.appended is None and got.mapped == 1
    assert (got.target or "").count("{{link:") == 1


def test_multiline_reply_is_kept_byte_for_byte() -> None:
    reply = "Line one.\n\nLine  two  with   spaces.\tTab"
    got = build(reply, [RENEW], [])
    assert (got.target or "").startswith(reply + "\n")


def test_hard_check_drops_a_row_whose_reply_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lt, "append_line", lambda reply, line: reply + " \n" + line)
    got = build("Reply text.", [RENEW], [])
    assert got.target is None and got.drop == "link_line_not_identical"
    assert lt.is_reply_plus_line("a\nL {{link:1}}", "a", "L {{link:1}}")
    assert not lt.is_reply_plus_line("b\nL {{link:1}}", "a", "L {{link:1}}")
    assert not lt.is_reply_plus_line("a\nL {{link:1}}", "a", "L {{link:1}} x")


# --- deterministic phrase choice --------------------------------------------------------------


def test_phrase_choice_is_a_seeded_hash_of_the_row_id() -> None:
    first = [pick_template(PHRASES, SEED, f"c#{i}") for i in range(60)]
    assert first == [pick_template(PHRASES, SEED, f"c#{i}") for i in range(60)]
    assert set(first) == set(PHRASES)  # every phrase is used
    assert pick_template(PHRASES, SEED, "a#1") == pick_template(list(PHRASES), SEED, "a#1")
    other = [pick_template(PHRASES, SEED + 1, f"c#{i}") for i in range(60)]
    assert other != first  # the seed matters
    got = [build(REPLY, [RENEW], [], row_id=f"c#{i}").appended for i in range(10)]
    assert got == [pick_template(PHRASES, SEED, f"c#{i}") for i in range(10)]


def test_reply_that_already_holds_a_valid_placeholder_is_dropped() -> None:
    """Review nit: a real reply never holds ``{{link:1}}``; it is not "already linked"."""
    got = build("Renew here {{link:1}} today.", [RENEW], [])
    assert got.target is None and got.drop == "link_malformed"
    assert build("{{link:1}}", [RENEW], []).drop == "link_malformed"


def test_closing_line_over_the_cap_is_skipped_and_the_row_kept() -> None:
    rec = record(["renew"], [])
    reply = "x" * 990
    got = build_link_target(reply, [RENEW], rec, PHRASES, seed=SEED, row_id="r", max_chars=1000)
    assert got.drop is None and got.target == reply and got.appended is None
    assert got.append_skipped and got.main_linkable is True
    fits = build_link_target("x" * 10, [RENEW], rec, PHRASES, seed=SEED, row_id="r", max_chars=1000)
    assert fits.appended is not None and not fits.append_skipped
    exact = len(reply) + 1 + len(render_line(pick_template(PHRASES, SEED, "r"), 1))
    on_cap = build_link_target(reply, [RENEW], rec, PHRASES, seed=SEED, row_id="r", max_chars=exact)
    assert on_cap.appended is not None  # exactly at the cap still fits


def test_render_line_and_load_phrases(tmp_path: Path) -> None:
    assert render_line("Docs here: {{link:n}}", 3) == "Docs here: {{link:3}}"
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"phrases": [{"template": "Docs here: {{link:n}}"}]}))
    assert load_phrases(path) == ["Docs here: {{link:n}}"]
    for bad in ([{"template": "No placeholder"}], []):
        path.write_text(json.dumps({"phrases": bad}))
        with pytest.raises(ValueError, match="exactly one"):
            load_phrases(path)


def test_committed_phrases_are_distinct_and_hold_no_url_or_number() -> None:
    phrases = load_phrases()
    assert len(set(phrases)) == len(phrases) == 9
    for t in phrases:
        rest = t.replace(lt.PLACEHOLDER, "")
        assert urls_in(rest) == [] and not any(c.isdigit() for c in rest), t
    # owner decision 2026-12-11 (tone): exactly these three are not used
    assert not set(phrases) & {
        "Look here: {{link:n}}",
        "Check out: {{link:n}}",
        "Check this out: {{link:n}}",
    }

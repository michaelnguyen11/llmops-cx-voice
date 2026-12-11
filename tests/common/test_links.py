"""Link placeholders: render_links, normalise_url, chunk_for_url (ADR-018 amendment 5) [G.10]."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.links import (
    LEAD_IN_PHRASES,
    LINK_FLAGS,
    VERSION_TOKEN,
    RenderedReply,
    chunk_for_url,
    normalise_url,
    render_links,
)
from cx_voice.common.schemas import RagChunk

URL1 = "https://docs.example.com/core/v5.2/install"
URL3 = "https://docs.example.com/core/fees"
WITH_URL = RagChunk(id="c1", title="Install", url=URL1, content="Run the installer.")
NO_URL = RagChunk(id="c2", title="Renew", content="Renew online.")  # not linkable
MD2D = RagChunk(id="c4", title="Renew", content="Renew online.", source_system="multidoc2dial")
WITH_URL_3 = RagChunk(id="c3", title="Fees", url=URL3, content="The fee is 25 dollars.")
CHUNKS = [WITH_URL, NO_URL, WITH_URL_3]


def _r(reply: str, chunks: list[RagChunk] = CHUNKS) -> RenderedReply:
    return render_links(reply, chunks)


# --- resolvable placeholders -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "text", "linked"),
    [
        ("Here's the article: {{link:1}}", f"Here's the article: {URL1}", (1,)),
        ("Run the installer.\nGuide: {{link:1}}", f"Run the installer.\nGuide: {URL1}", (1,)),
        ("See {{link:1}}.", f"See {URL1}.", (1,)),
        ("Install {{link:1}}, fees {{link:3}}", f"Install {URL1}, fees {URL3}", (1, 3)),
        ("({{link:3}})", f"({URL3})", (3,)),
    ],
)
def test_placeholders_become_chunk_urls(reply: str, text: str, linked: tuple[int, ...]) -> None:
    out = _r(reply)
    assert out == RenderedReply(text=text, flags=(), linked=linked)
    assert out.ok


@pytest.mark.parametrize(
    "reply",
    [
        "Hi! How can I help?",
        "  spaces kept  \n\n\n",  # nothing to render: byte for byte
        "Renew at least 30 days early [1].",
        "",
    ],
)
def test_nothing_to_render_is_unchanged(reply: str) -> None:
    assert _r(reply) == RenderedReply(text=reply, flags=(), linked=())


# --- a link to a chunk that is not linkable: removed AND flagged ----------------------------


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        # a closing link line disappears completely, so no dangling lead-in is sent
        ("Renew online.\nHere's the article: {{link:2}}", "Renew online."),
        ("Renew online.\n\nYou can read more here: {{link:2}}.", "Renew online."),
        ("Renew online.\n{{link:2}}", "Renew online."),
        ("Renew online.\nMore info here {{link:2}}", "Renew online."),  # lead-in word, no colon
        ("Renew online.\nDetails - {{link:2}}", "Renew online."),
        # end of a sentence on the same line
        ("Renew online. Here's the article: {{link:2}}", "Renew online."),
        ("Renew online! See this article: {{link:2}}.", "Renew online!"),
        # a link line in the middle keeps the lines around it
        ("Renew online.\nArticle: {{link:2}}\nAnything else?", "Renew online.\nAnything else?"),
        # inline: only the placeholder goes, with its space and a colon right before it
        ("Renew online at {{link:2}} today.", "Renew online at today."),
        ("Renew online ({{link:2}}) today.", "Renew online today."),
        ("Renew via: {{link:2}} and pay.", "Renew via and pay."),
        ("Renew online {{link:2}}, then pay.", "Renew online, then pay."),
        # ends its sentence but the clause is content: keep the clause, drop the link
        ("You can renew your licence online at the state office {{link:2}}.",
         "You can renew your licence online at the state office."),
        ("Apply online at {{link:2}}.", "Apply online."),  # G.10: the dangling "at" goes too
        # review B2: a long clause is content even when it ends with a lead-in word
        ("You can apply for benefits on the SSA website {{link:2}}",
         "You can apply for benefits on the SSA website"),
        # a short lead-in after the last comma goes with its comma, the content stays
        ("You can renew your license online, see {{link:2}}", "You can renew your license online"),
        ("Renew online, check it out {{link:2}}.", "Renew online."),
        # short lead-ins (at most 3 words with a lead-in word) go whole
        ("Renew online.\nSee {{link:2}}", "Renew online."),
        ("Renew online. Here you go {{link:2}}", "Renew online."),
        ("Renew online. Check it out {{link:2}}!", "Renew online."),
    ],
)  # fmt: skip
def test_link_to_an_unlinkable_chunk_is_removed_and_flagged(reply: str, text: str) -> None:
    out = _r(reply)
    assert out.text == text
    assert out.flags == ("link_not_linkable",) and not out.ok
    assert out.linked == ()


def test_adjacent_placeholder_takes_the_conjunction() -> None:
    """A removed link right after a lead-in takes the ``and`` that joined it to the next one."""
    out = _r("See {{link:2}} and {{link:1}}")
    assert out.text == f"See {URL1}" and out.linked == (1,)
    assert out.flags == ("link_not_linkable",)


def test_a_clause_holding_a_valid_link_is_never_a_lead_in() -> None:
    """Re-review R1: removing the MultiDoc2Dial link must not take the valid link with it."""
    out = render_links("See {{link:1}} and {{link:2}}", [WITH_URL, MD2D])
    assert out.text == f"See {URL1}" and out.linked == (1,)
    assert out.flags == ("link_no_url",)


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        # re-review R1: only the LAST word makes a short clause a lead-in
        ("I'll check that, {{link:2}}", "I'll check that"),
        ("Check that today {{link:2}}", "Check that today"),
        # re-review: a comma left before punctuation goes
        ("More info here, {{link:2}}. Thanks!", "More info here. Thanks!"),
        # re-review: and / or stays before ordinary text
        ("Here you go {{link:2}} or call 555-1234.", "Here you go or call 555-1234."),
        ("Install {{link:1}} or {{link:2}}.", f"Install {URL1}."),
    ],
)
def test_tidy_keeps_content(reply: str, text: str) -> None:
    out = _r(reply)
    assert out.text == text and out.flags == ("link_not_linkable",)


def test_urlless_and_resolvable_in_one_reply() -> None:
    out = _r("Install it {{link:1}}.\nRenewal article: {{link:2}}")
    assert out.text == f"Install it {URL1}.\nRenewal article"  # G.10: "Renewal" is content
    assert out.linked == (1,) and out.flags == ("link_not_linkable",)
    out = _r("Install it {{link:1}}.\nSee the article: {{link:2}}")
    assert out.text == f"Install it {URL1}." and out.flags == ("link_not_linkable",)


def test_multidoc2dial_link_resolves_but_cannot_be_rendered_offline() -> None:
    """Resolve vs render: a MultiDoc2Dial page is linkable (the contract accepts the link)
    but has no url to substitute offline, so render removes it and flags link_no_url."""
    from cx_voice.common.schemas import link_problems

    chunks = [MD2D, RagChunk(id="c9", title="", content="Other.")]
    reply = "You can renew online up to 30 days early."
    linked = reply + "\nHere's the article: {{link:1}}"
    assert link_problems(linked, chunks, links_allowed=True) == []  # resolves
    out = render_links(linked, chunks)
    assert out.text == reply and out.flags == ("link_no_url",)
    assert render_links(reply, chunks) == RenderedReply(text=reply, flags=(), linked=())
    served = MD2D.model_copy(update={"url": "https://www.ssa.gov/apply"})  # /search/mop
    expected = reply + "\nHere's the article: https://www.ssa.gov/apply"
    assert render_links(linked, [served]).text == expected


# --- other flags -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "text", "flags"),
    [
        ("See {{link:4}}", "", ("unresolved_link", "empty_reply")),
        ("Renew online.\nArticle: {{link:7}}", "Renew online.", ("unresolved_link",)),
        ("Renew online.\nArticle: {{ link:1 }}", "Renew online.", ("malformed_link",)),
        ("Renew online. {{link:0}}", "Renew online.", ("malformed_link",)),
        ("Renew online. Link: {{link:n}}", "Renew online.", ("malformed_link",)),
        ("Renew online.\nSee https://evil.example.com/x", "Renew online.", ("raw_url",)),
        ("Renew at ssa.gov today.", "Renew at today.", ("raw_url",)),
        ("Renew online. Short link: bit.ly/abc", "Renew online. Short link", ("raw_url",)),  # G.10
        ("Renew online. See this link: bit.ly/abc", "Renew online.", ("raw_url",)),
        ("Renew online (https://x.gov/a).", "Renew online.", ("raw_url",)),
    ],
)
def test_flagged_links_are_removed(reply: str, text: str, flags: tuple[str, ...]) -> None:
    out = _r(reply)
    assert out.text == text
    assert out.flags == flags and not out.ok


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        # review B1: a placeholder glued to other text never renders as a longer URL
        ("Done.\nCheck {{link:1}}/extra", "Done."),
        ("Done. x{{link:1}} today", "Done. today"),
        ("Done. {{link:1}}.com", "Done."),
        # review N1: unclosed, plural and extra-brace look-alikes are malformed
        ("Done. {{link:1", "Done."),
        ("Done. {{links:1}}", "Done."),
        ("Done. {{link:1}}}", "Done."),
        ("Done. {{LINK:1}}", "Done."),
    ],
)
def test_glued_and_lookalike_placeholders_are_malformed(reply: str, text: str) -> None:
    from cx_voice.common.schemas import link_problems, links_in

    out = _r(reply)
    assert out.text == text and out.flags == ("malformed_link",)
    assert "{" not in out.text and "}" not in out.text and URL1 not in out.text
    assert links_in(reply) == []
    assert link_problems(reply, CHUNKS, links_allowed=True) == ["malformed_link"]


def test_placeholder_inside_a_url_goes_with_the_url() -> None:
    """Review B1: ``https://x.com/{{link:1}}`` is one URL token; no ``}}`` survives."""
    from cx_voice.common.schemas import link_problems

    reply = "Go to https://x.com/{{link:1}} now"
    out = _r(reply)
    assert out.text == "Go to now" and out.flags == ("raw_url",)
    assert "raw_url" in link_problems(reply, CHUNKS, links_allowed=True)


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ("({{link:1}})", f"({URL1})"),
        ('"{{link:1}}"', f'"{URL1}"'),
        ("{{link:1}}!", f"{URL1}!"),
        ("[{{link:1}}].", f"[{URL1}]."),
        ("A:\n{{link:1}}\nB", f"A:\n{URL1}\nB"),
    ],
)
def test_placeholders_next_to_punctuation_render(reply: str, text: str) -> None:
    assert _r(reply) == RenderedReply(text=text, flags=(), linked=(1,))


def test_raw_url_is_stripped_even_when_it_is_a_chunk_url() -> None:
    """The model never types URLs: a copied chunk url is still a raw URL."""
    out = _r(f"See the guide: {URL1}")
    assert out.text == "" and out.flags == ("raw_url", "empty_reply")
    # G.10: "Install guide" holds a content word, so it is not emptied (was "" before)
    out = _r(f"Install guide: {URL1}")
    assert out.text == "Install guide" and out.flags == ("raw_url",)


def test_too_many_links_are_flagged_but_rendered() -> None:
    out = _r("A {{link:1}}, B {{link:3}}, C {{link:1}}.")
    assert out.text == f"A {URL1}, B {URL3}, C {URL1}."
    assert out.flags == ("too_many_links",) and out.linked == (1, 3, 1)


def test_flags_are_unique_and_ordered() -> None:
    reply = "x.gov y.gov {{link:9}} {{link:9}} {{link:0}} {{link:2}} {{link:4}} {{link:1}}"
    out = render_links(reply, [*CHUNKS, MD2D])
    assert out.flags == (
        "raw_url",
        "malformed_link",
        "unresolved_link",
        "link_not_linkable",
        "link_no_url",
        "too_many_links",
    )
    assert set(out.flags) <= set(LINK_FLAGS)
    assert out.text == URL1


def test_no_chunks_small_talk() -> None:
    out = render_links("Hi! Here's our page: {{link:1}}", [])
    assert out.text == "Hi!" and out.flags == ("unresolved_link",)


def test_rendered_text_has_no_placeholder_left() -> None:
    reply = "A {{link:1}}. B {{link:2}}. C {{link:5}}. D {{Link:1}}. E www.x.com."
    out = _r(reply)
    assert "{{" not in out.text and "}}" not in out.text
    assert "www.x.com" not in out.text


def test_flag_names_match_the_contract_problems() -> None:
    from typing import get_args

    from cx_voice.common.schemas import LinkProblem

    assert set(LINK_FLAGS) - {"empty_reply", "link_no_url"} <= set(get_args(LinkProblem))


# --- normalise_url / chunk_for_url (target rule 1) -------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://ssa.gov/x", "http://ssa.gov/x"),  # scheme
        ("https://ssa.gov/x", "ssa.gov/x"),  # no scheme
        ("https://ssa.gov/x/", "https://ssa.gov/x"),  # trailing slash
        ("https://ssa.gov//x", "https://ssa.gov/x"),  # empty segment
        ("https://www.SSA.gov/x", "https://ssa.gov/x"),  # www and host case
        ("https://ssa.gov./x", "https://ssa.gov/x"),  # trailing dot of the host
        ("https://ssa.gov:443/x", "https://ssa.gov/x"),  # default port
        ("https://ssa.gov/x#apply", "https://ssa.gov/x"),  # fragment
        ("https://ssa.gov/x?utm_source=chat&a=1", "https://ssa.gov/x?a=1"),  # tracking
        ("https://ssa.gov/x?b=2&a=1", "https://ssa.gov/x?a=1&b=2"),  # query order
        ("https://ssa.gov/%7Euser", "https://ssa.gov/~user"),  # unreserved escape
        ("https://ssa.gov/a%2fb", "https://ssa.gov/a%2Fb"),  # escape case
        ("https://d.example.com/core/v5.2/install", "https://d.example.com/core/5.3.1/install"),
        ("https://d.example.com/core/latest/install", "https://d.example.com/core/v4/install"),
        ("https://d.example.com/core/5.x/install", "https://d.example.com/core/stable/install"),
        ("https://app.example.com/#/renew?x=1", "app.example.com#/renew?x=1"),  # route kept
    ],
)
def test_normalise_url_equal(a: str, b: str) -> None:
    assert normalise_url(a) == normalise_url(b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://ssa.gov/x", "https://ssa.gov/y"),
        ("https://ssa.gov/X", "https://ssa.gov/x"),  # path case is kept
        ("https://ssa.gov/x?a=1", "https://ssa.gov/x?a=2"),
        ("https://ssa.gov:8080/x", "https://ssa.gov/x"),  # non-default port
        ("https://a.ssa.gov/x", "https://ssa.gov/x"),  # sub-domain other than www
        ("https://ssa.gov/articles/12345", "https://ssa.gov/articles/12346"),  # ids, not versions
        ("https://ssa.gov/news/2024", "https://ssa.gov/news/2025"),  # a year is not a version
        ("https://ssa.gov/v5.2-notes", "https://ssa.gov/v5.3-notes"),  # whole segment only
        # review N3: the last segment names the page, so it is not a version
        ("https://ssa.gov/releases/5.2", "https://ssa.gov/releases/5.3"),
        ("https://ssa.gov/channels/stable", "https://ssa.gov/channels/latest"),
        ("https://ssa.gov/docs/current", "https://ssa.gov/docs/v4"),
        # hash routes name a page of a single-page app
        ("https://app.example.com/#/renew", "https://app.example.com/#/pay"),
        ("https://app.example.com/#!/faq", "https://app.example.com/"),
    ],
)
def test_normalise_url_different(a: str, b: str) -> None:
    assert normalise_url(a) != normalise_url(b)


def test_normalise_url_form() -> None:
    url = "https://www.Docs.example.com/core/v5.2/install/?utm_source=x#top"
    assert normalise_url(url) == f"docs.example.com/core/{VERSION_TOKEN}/install"
    assert normalise_url("https://x.com") == "x.com"
    assert normalise_url("https://x.com:bad/p") == "x.com/p"  # a bad port is ignored


def test_chunk_for_url() -> None:
    assert chunk_for_url("docs.example.com/core/v5.3/install/", CHUNKS) == 1
    assert chunk_for_url("http://www.docs.example.com/core/fees", CHUNKS) == 3
    assert chunk_for_url("https://docs.example.com/core/other", CHUNKS) is None
    assert chunk_for_url(URL1, [NO_URL]) is None  # a url-less chunk matches nothing
    assert chunk_for_url(URL1, []) is None


def test_chunk_for_url_prefers_the_supporting_chunk() -> None:
    """Review N4: a url shared by a distractor and a supporting chunk links the supporting one."""
    dup = WITH_URL.model_copy(update={"id": "c5"})
    chunks = [WITH_URL, NO_URL, dup]
    assert chunk_for_url(URL1, chunks) == 1
    assert chunk_for_url(URL1, chunks, prefer=[3]) == 3
    assert chunk_for_url(URL1, chunks, prefer=[2, 1]) == 1  # 2 does not match


def test_standard_library_and_contract_only() -> None:
    code = (
        "import sys, cx_voice.common.links\n"
        "bad = {'swift', 'vllm', 'trl', 'anthropic', 'unsloth'} & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# --- G.10 render tidy: colon / dash clauses keep content --------------------------------------


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ("Rates vary by state - {{link:2}}", "Rates vary by state"),
        ("The fee is $25 - {{link:2}}", "The fee is $25"),
        ("Your claim was approved: {{link:3}}", "Your claim was approved"),
        ("Rates vary by state \u2013 {{link:2}}.", "Rates vary by state."),
        # short lead-ins still go whole
        ("Hi! Here's the link: {{link:2}}", "Hi!"),
        ("Hi! More info here: {{link:2}}", "Hi!"),
        ("Hi! Details: {{link:2}}", "Hi!"),
        ("Hi!\nhere - {{link:2}}", "Hi!"),
        # artefacts of the #53 review
        ("Use {{link:2}}, {{link:1}} or call us.", f"Use {URL1} or call us."),
        ("Apply online at {{link:2}}.", "Apply online."),
        ("Pay via {{link:2}}, then wait.", "Pay, then wait."),
        # particles and meaningful words keep their preposition (review P1)
        ("Turn it on {{link:2}}.", "Turn it on."),
        ("Switch auto-pay on: {{link:2}}", "Switch auto-pay on"),
        ("Hold on {{link:2}}", "Hold on"),
        ("Log on {{link:2}}", "Log on"),
        ("Sign on {{link:2}}", "Sign on"),
        ("Where is this coming from {{link:2}}?", "Where is this coming from?"),
        ("It depends on {{link:2}}.", "It depends on."),
        ("Calls from {{link:2}}", "Calls from"),
        # a lead-in is looked for after the last comma only (review)
        ("Sure, here's the link: {{link:2}}", "Sure"),
        ("Sure, here you go, check it out: {{link:2}}", "Sure"),
        ("Sure, here you go, here's the link: {{link:2}}", "Sure"),
        # review C1: the text before the comma is content, whatever its last word
        ("Fill it out, see {{link:2}}", "Fill it out"),
        ("Print the page, see {{link:2}}", "Print the page"),
        ("Read more, see {{link:2}}", "Read more"),
        ("Before you go, check {{link:2}}", "Before you go"),
        # a closing phrase goes with its comma, as a whole-word suffix
        ("Renew online, for more information, please visit {{link:2}}", "Renew online"),
        ("Thanks! So, for more info, check out: {{link:2}}", "Thanks! So"),
        ("Please take a look here: {{link:2}}", "Please take a look here"),
        # a mid-line lead-in goes whole
        ("You can check here: {{link:2}} Thanks", "Thanks"),
        ("Hi. Details: {{link:2}} Thanks", "Hi. Thanks"),
        ("Sure, here's the link: {{link:2}} You need your ID.", "Sure. You need your ID."),
        ("See here - {{link:2}} - for rates.", "for rates."),
    ],
)
def test_render_tidy_keeps_content(reply: str, text: str) -> None:
    out = render_links(reply, [WITH_URL, MD2D, MD2D])
    assert out.text == text
    assert out.flags
    assert ("empty_reply" in out.flags) == (text == "")


def _resource() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[2] / "resources" / "link_phrases.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def test_lead_in_phrases_are_the_mined_phrases() -> None:
    data = _resource()
    templates = [p["template"] for p in data["phrases"]]
    keys = {t.replace("{{link:n}}", "").strip().rstrip(":").strip().casefold() for t in templates}
    assert keys == set(LEAD_IN_PHRASES)
    assert len(templates) == data["params"]["max_phrases"]


def test_every_mined_closing_phrase_is_removed_whole() -> None:
    for p in _resource()["phrases"]:
        template: str = p["template"]
        for prefix in ("", "Renew online. ", "Renew online.\n"):
            out = _r(prefix + template.replace("{{link:n}}", "{{link:2}}"))
            assert out.text == prefix.strip(), template
            assert out.flags[0] == "link_not_linkable"


# --- G.10: a render never turns a reply that holds content into an empty one ------------------


def _load_cases() -> Any:
    """``render_cases.py`` next to this file: the generators ``render_diff.py`` shares."""
    path = Path(__file__).resolve().parent / "render_cases.py"
    spec = importlib.util.spec_from_file_location("render_cases", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_cases"] = mod
    spec.loader.exec_module(mod)
    return mod


CASES = _load_cases()
UNRENDERABLE = CASES.SETUPS["unrenderable"]


def test_a_reply_with_content_is_never_rendered_empty() -> None:
    replies = CASES.content_replies()
    assert len(replies) > 2000
    for reply, content in replies:
        out = render_links(reply, UNRENDERABLE)
        assert out.text.strip(), reply
        assert "empty_reply" not in out.flags, reply
        assert content in out.text, (reply, out.text)


@pytest.mark.parametrize(
    "reply",
    [
        "Fill it out {{link:2}}",
        "Print the page {{link:2}}",
        "Print the page: {{link:2}}",
        "Fill it out - {{link:2}}",
        "Fill it out, see {{link:2}}",
        "Rates vary by state - {{link:2}}",
        "Your claim was approved: {{link:3}}",
        "Apply online at {{link:2}}.",
        "Install guide: {{link:2}}",
        "Call 555-1234 {{link:2}}",
    ],
)
def test_content_reply_is_not_empty_named_cases(reply: str) -> None:
    out = render_links(reply, UNRENDERABLE)
    assert out.text and "empty_reply" not in out.flags


@pytest.mark.parametrize(
    "reply",
    [
        "{{link:2}}",
        "Here's the link: {{link:2}}",
        "More info here: {{link:2}}",
        "See {{link:2}}",
        "Check it out {{link:2}}",
        "{{link:2}} {{link:3}}",
        "For more info, check out: {{link:2}}",
    ],
)
def test_a_reply_of_only_links_and_lead_ins_may_render_empty(reply: str) -> None:
    out = render_links(reply, UNRENDERABLE)
    assert out.text == "" and "empty_reply" in out.flags


def test_no_empty_render_before_after() -> None:
    assert render_links("Fill it out {{link:2}}", UNRENDERABLE).text == "Fill it out"
    assert render_links("Print the page {{link:2}}", UNRENDERABLE).text == "Print the page"


def test_content_is_kept_when_other_text_follows() -> None:
    """G.10 partial-content rule: every clause removal is strict, not only the rescue of an
    otherwise empty reply, so ``Fill it out {{link:2}}`` keeps its clause before a follower."""
    replies = CASES.followed_replies()
    assert len(replies) > 1000
    for reply, content in replies:
        out = render_links(reply, UNRENDERABLE)
        assert content in out.text, (reply, out.text)
        assert "{{" not in out.text, (reply, out.text)


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ("Fill it out {{link:2}}\nThanks", "Fill it out\nThanks"),
        ("Print the page {{link:2}}\nThanks", "Print the page\nThanks"),
        ("Print the page: {{link:2}}\n\nThanks!", "Print the page\n\nThanks!"),
        ("Fill it out {{link:2}}. Thanks", "Fill it out. Thanks"),
        ("Hi!\nFill it out {{link:2}}\nThanks", "Hi!\nFill it out\nThanks"),
        ("Fill it out - {{link:2}} Thanks", "Fill it out - Thanks"),
        ("Fill it out: {{link:2}} Thanks", "Fill it out: Thanks"),
        ("Renew via: {{link:2}} and pay.", "Renew via and pay."),
        ("Fill it out, see {{link:2}}\nThanks", "Fill it out\nThanks"),
        # a real lead-in still goes whole, whatever follows
        ("Here's the link: {{link:2}}\nThanks", "Thanks"),
        ("Renew online.\nCheck it out {{link:2}}\nThanks", "Renew online.\nThanks"),
    ],
)
def test_partial_content_is_kept(reply: str, text: str) -> None:
    assert render_links(reply, UNRENDERABLE).text == text


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ("Bring this: {{link:2}} ID and proof of address.", "Bring this: ID and proof of address."),
        ("Send it to: {{link:2}} SSA in Baltimore.", "Send it to: SSA in Baltimore."),
        (
            "Payments go to: {{link:2}} Treasury Dept for processing.",
            "Payments go to: Treasury Dept for processing.",
        ),
        ("The form is called - {{link:2}} Form I-9.", "The form is called - Form I-9."),
        ("Office hours: {{link:2}} Mon-Fri 9-5.", "Office hours: Mon-Fri 9-5."),
        ("Form name: {{link:2}} SS-5.", "Form name: SS-5."),
        ("Call: {{link:2}} John at ext 5.", "Call: John at ext 5."),
        ("Reach us at: {{link:2}} I can help too.", "Reach us at: I can help too."),
        ("Fees: {{link:2}} 25 dollars.", "Fees: 25 dollars."),
        # a lowercase continuation is the same sentence: the colon goes, as on main
        ("Renew via: {{link:2}} and pay.", "Renew via and pay."),
        # a lead-in still goes with its colon and keeps the sentence boundary
        ("Here's the link: {{link:2}} You need your ID.", "You need your ID."),
        ("Sure, here's the link: {{link:2}} You need your ID.", "Sure. You need your ID."),
        # review nit: "or" joins a lead-in like "and"
        ("Call us, or visit {{link:2}}", "Call us"),
    ],
)
def test_label_before_a_link_keeps_its_continuation(reply: str, text: str) -> None:
    assert render_links(reply, UNRENDERABLE).text == text


def test_a_label_and_its_continuation_both_survive() -> None:
    replies = CASES.continuation_replies()
    assert len(replies) > 300
    for reply, label, cont in replies:
        out = render_links(reply, UNRENDERABLE).text
        assert label in out and cont in out, (reply, out)
        assert out.count(".") <= reply.count("."), (reply, out)  # no sentence break invented


@pytest.mark.parametrize(
    ("reply", "text"),
    [
        ("Status: {{link:2}} pending review.", "Status: pending review."),
        ("Fees: {{link:2}} $25.", "Fees: $25."),
        (
            "Your claim was approved: {{link:2}} check your email.",
            "Your claim was approved: check your email.",
        ),
        ("Your claim was approved: {{link:2}}", "Your claim was approved"),
        # text that continues the sentence with a joiner: the colon goes with the link
        ("Renew via: {{link:2}} and pay.", "Renew via and pay."),
        ("Renew via - {{link:2}} then pay.", "Renew via then pay."),
        # closing punctuation after the link: nothing follows to belong to the label
        ("Fees: {{link:2}}, then pay.", "Fees, then pay."),
        # "us" is lead-in filler: "Visit us at:" goes whole like "Visit:"
        ("Visit us at: {{link:2}} Thanks", "Thanks"),
        ("Hi! Visit: {{link:2}} Thanks", "Hi! Thanks"),
        ("Hi! Visit us at: {{link:2}}", "Hi!"),
        ("Call us at: {{link:2}} 555-1234.", "Call us at: 555-1234."),
    ],
)
def test_content_label_keeps_its_colon_before_text(reply: str, text: str) -> None:
    assert render_links(reply, UNRENDERABLE).text == text

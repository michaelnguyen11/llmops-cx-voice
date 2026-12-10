"""Link placeholders: render_links, normalise_url, chunk_for_url (ADR-018 amendment 5) [G.10]."""

from __future__ import annotations

import subprocess
import sys

import pytest

from cx_voice.common.links import (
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
        ("Apply online at {{link:2}}.", "Apply online at."),  # "at" is not a lead-in word
    ],
)  # fmt: skip
def test_link_to_an_unlinkable_chunk_is_removed_and_flagged(reply: str, text: str) -> None:
    out = _r(reply)
    assert out.text == text
    assert out.flags == ("link_not_linkable",) and not out.ok
    assert out.linked == ()


def test_urlless_and_resolvable_in_one_reply() -> None:
    out = _r("Install it {{link:1}}.\nRenewal article: {{link:2}}")
    assert out.text == f"Install it {URL1}."
    assert out.linked == (1,) and out.flags == ("link_not_linkable",)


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
        ("Renew online. Short link: bit.ly/abc", "Renew online.", ("raw_url",)),
        ("Renew online (https://x.gov/a).", "Renew online.", ("raw_url",)),
    ],
)
def test_flagged_links_are_removed(reply: str, text: str, flags: tuple[str, ...]) -> None:
    out = _r(reply)
    assert out.text == text
    assert out.flags == flags and not out.ok


def test_raw_url_is_stripped_even_when_it_is_a_chunk_url() -> None:
    """The model never types URLs: a copied chunk url is still a raw URL."""
    out = _r(f"Install guide: {URL1}")
    assert out.text == "" and out.flags == ("raw_url", "empty_reply")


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


def test_standard_library_and_contract_only() -> None:
    code = (
        "import sys, cx_voice.common.links\n"
        "bad = {'swift', 'vllm', 'trl', 'anthropic', 'unsloth'} & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

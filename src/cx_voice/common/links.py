"""Link placeholders (spec 2.2, ADR-018 amendment 5) [G.10].

The model never types a URL. It links a document it was shown with ``{{link:n}}``, ``n`` the
1-based position of the chunk in the row's ``rag_context`` (the prompt shows it as
``<document id="n" link="yes">``, spec 2.7). Only a *linkable* chunk may be linked
(:attr:`~cx_voice.common.schemas.RagChunk.linkable`: it has a url, or it comes from a public
corpus whose documents are real pages). Before a reply reaches the customer, :func:`render_links`
puts the chunk's real url in its place, so the customer sees a pasted link as in a human chat.

Two steps, kept apart:

* **resolve** (validation): :func:`~cx_voice.common.schemas.link_problems` checks that every
  placeholder names a linkable chunk of the row. It needs no url, so a MultiDoc2Dial eval item
  (linkable, no url stored) resolves. The row contract and the eval L1 checks use it.
* **render** (substitution): :func:`render_links` puts the url in. It needs the url, so offline
  a linkable chunk without one cannot be rendered (``link_no_url``); at serving the url comes
  from ``/search/mop``.

Shared by the eval, the serving layer and the UAT app, so they all render a reply the same way.
The data build uses :func:`normalise_url` / :func:`chunk_for_url` to turn a URL in a real agent
reply into a placeholder (target rule 1). Standard library plus the row contract only: no
``swift``, ``vllm``, ``trl`` or ``anthropic``.

What :func:`render_links` does, in this order:

1. A raw URL typed by the model (:data:`~cx_voice.common.schemas.URL_RE`) is removed and flagged
   ``raw_url``: the serving layer never sends a link the model invented.
2. A placeholder look-alike (``{{ link:1 }}``, ``{{link:0}}``, ``{{link:n}}``, ``{{links:1}}``,
   an unclosed ``{{link:1``, a stray ``}}``) or a placeholder glued to other text
   (``{{link:1}}/extra``, ``x{{link:1}}``, ``{{link:1}}}``) is removed with its whole
   whitespace-separated token and flagged ``malformed_link``, so a placeholder can never render
   as part of a longer URL. A placeholder inside a URL token (``https://x.com/{{link:1}}``) goes
   with the URL in step 1.
3. A placeholder whose ``n`` names no chunk is removed and flagged ``unresolved_link``.
4. A placeholder whose chunk is not linkable is removed and flagged ``link_not_linkable`` (a
   model error: training never links one, the row contract rejects it).
5. A placeholder whose chunk is linkable but has no url is removed and flagged ``link_no_url``
   (nothing to substitute: a MultiDoc2Dial chunk offline; not a model error, and it resolves).
6. Every other placeholder becomes its chunk's url (``linked``).

More than :data:`~cx_voice.common.schemas.MAX_LINKS` placeholders are flagged
``too_many_links`` but all are rendered (every one is a shown chunk's url, so none is unsafe).

Every removal (steps 1-5) is flagged, and tidies its line so no dangling lead-in reaches the
customer:

* when the link ends its sentence (only closing punctuation after it on the line) and the clause
  before it, from the last sentence end on that line, is a *lead-in* (it holds no other
  placeholder, and it is empty, or is one of the :data:`LEAD_IN_PHRASES` (the closing phrases
  mined from real agents), or is made only of :data:`LEAD_IN_VOCAB` words and either ends with
  ``:`` or a dash with at most :data:`LEAD_IN_COLON_MAX_WORDS` words ending in a lead-in word
  ("Details:", "Here's the link:", "here -"), or has at most :data:`LEAD_IN_MAX_WORDS` words,
  no comma, ending with a :data:`LEAD_IN_WORDS` word: "See", "Here you go", "Check it out"), the
  whole clause goes:
  ``"Hope that helps. Here's the article: {{link:9}}"`` becomes ``"Hope that helps."``, and a
  line left empty is removed with its line break;
* when the clause is not a lead-in but its last comma- or semicolon-separated part is (``"You can
  renew online, see {{link:2}}"``), that part goes with its comma: ``"You can renew online"``;
* otherwise only the link goes, with the space before it, a ``:`` right before it, an empty
  ``()`` around it, a ``,`` / ``;`` left before punctuation, a ``,`` between the removed link and
  another link, a dangling ``:`` or dash, a preposition (:data:`DANGLING_PREPOSITIONS`) that
  directly preceded the link at the end of its clause, and an ``and`` / ``or`` only when it
  joined the removed link to another link (``"See {{link:2}} and {{link:1}}"`` and ``"See
  {{link:1}} and {{link:2}}"`` keep ``"See {{link:1}}"``; ``"Here you go {{link:2}} or call
  555-1234."`` keeps its ``or``): ``"You can apply on the SSA website {{link:2}}"`` becomes
  ``"You can apply on the SSA website"``.

One rule for every removal: a clause (or the last comma-separated part of one) goes only when it
is a lead-in in the sense above, a :data:`LEAD_IN_PHRASES` phrase or made only of
:data:`LEAD_IN_VOCAB` words. Any clause with another word is content and stays; only its
link goes, wherever the link sits and whatever follows: ``"Fill it out {{link:2}}\nThanks"``
becomes ``"Fill it out\nThanks"``. A content label's ``:`` or dash stays when text follows the
link on the same line (``"Fees: {{link:2}} $25."`` becomes ``"Fees: $25."``), because that text
belongs to the label; it goes with the link when the link ends the clause (``"Your claim was
approved: {{link:3}}"`` becomes ``"Your claim was approved"``) or the text continues the sentence
with a :data:`SENTENCE_JOINERS` word (``"Renew via: {{link:2}} and pay."`` becomes ``"Renew via
and pay."``). A lead-in label goes whole with its colon. So a render never loses
content, and never turns a reply that holds content into an empty one. (A token glued to a
placeholder, ``Thanks!{{link:1}}``, goes whole with the placeholder, step 2, and counts as part
of it.) A reply made of links, URLs and lead-ins alone renders empty and is flagged
``empty_reply``.

A reply with nothing to render is returned unchanged, byte for byte. That includes an empty or
blank generation: it gets no flag (nothing was removed), so serving must check ``not
rendered.text.strip()`` and not only ``empty_reply``.
"""

from __future__ import annotations

import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit

from cx_voice.common.schemas import (
    LINK_RE,
    MAX_LINKS,
    RagChunk,
    links_in,
    malformed_link_spans,
    token_bounds,
    url_spans,
)

LinkFlag = Literal[
    "raw_url",
    "malformed_link",
    "unresolved_link",
    "link_not_linkable",
    "link_no_url",
    "too_many_links",
    "empty_reply",
]
LINK_FLAGS: Final[tuple[LinkFlag, ...]] = (
    "raw_url",
    "malformed_link",
    "unresolved_link",
    "link_not_linkable",
    "link_no_url",
    "too_many_links",
    "empty_reply",
)
"""Every flag :func:`render_links` can raise, in the order it reports them. All but
``link_no_url`` and ``empty_reply`` carry the name of the matching
:data:`~cx_voice.common.schemas.LinkProblem` code; ``link_no_url`` is a render-only gap."""

LEAD_IN_WORDS: Final[frozenset[str]] = frozenset(
    {
        "here",
        "below",
        "link",
        "links",
        "article",
        "page",
        "website",
        "site",
        "guide",
        "see",
        "visit",
        "check",
        "read",
        "out",
        "go",
        "more",
    }
)
"""The LAST word of a short colon-less lead-in ("See {{link:1}}", "Here you go {{link:1}}",
"Check it out {{link:1}}", "Read more here {{link:1}}"). Only the last word counts: "I'll check
that, {{link:3}}" is content. Not "at": "Apply online at {{link:1}}" carries content, so only
the link goes."""
LEAD_IN_MAX_WORDS: Final = 3
"""A colon-less clause longer than this is content, not a lead-in, and is kept ("You can apply
for benefits on the SSA website {{link:2}}" keeps everything but the link)."""

LEAD_IN_FILLER: Final[frozenset[str]] = frozenset(
    {"it", "you", "this", "that", "these", "the", "a", "an", "your", "our", "is", "are", "here's",
     "there's", "please", "now", "for", "to", "can", "we", "i", "just", "also", "at", "on", "in",
     "of", "and", "or", "us", "about", "with", "some", "all", "look", "take", "find", "get",
     "further", "full",
     "info", "information", "details", "detail", "click", "open", "follow", "there", "docs",
     "documentation", "resource", "resources", "below", "above", "following", "useful", "helpful"}
)  # fmt: skip
"""Words a lead-in may hold besides :data:`LEAD_IN_WORDS`. A clause goes only if EVERY word is in
:data:`LEAD_IN_VOCAB` or it is a :data:`LEAD_IN_PHRASES` phrase ("Check it out", "Here you go",
"Here's the link"); "Fill it out" and "Print the page" hold a content word (``fill``,
``print``) and stay, minus the link."""
LEAD_IN_VOCAB: Final[frozenset[str]] = LEAD_IN_WORDS | LEAD_IN_FILLER

LEAD_IN_COLON_WORDS: Final[frozenset[str]] = LEAD_IN_WORDS | {
    "details",
    "info",
    "information",
    "at",
}
"""The last word of a clause that ends with ``:`` or a dash and is a lead-in ("Details:")."""
LEAD_IN_COLON_MAX_WORDS: Final = 4
"""A clause ending with ``:`` or a dash is a lead-in only up to this many words and with a
:data:`LEAD_IN_COLON_WORDS` last word. "Your claim was approved: {{link:3}}" is content: only
the link and the colon go."""
LEAD_IN_PHRASES: Final[frozenset[str]] = frozenset(
    {
        "for more info, check out",
        "more info here",
        "here's the link",
        "we have more info about this here",
        "for more information, please visit",
        "take a look here",
        "you can read more here",
        "here's more info",
        "you can check here",
    }
)
"""The closing phrases of ``resources/link_phrases.json`` (spec 2.2), lower case, without the
placeholder or the final ``:``. Longer than the word caps allow, they still go whole; a test
checks every phrase of the resource is here."""
DANGLING_PREPOSITIONS: Final[frozenset[str]] = frozenset({"at", "via"})
"""A preposition left at the end of a clause by a removed link ("Apply online at") goes too.
Only words that are never a particle: "Turn it on", "Hold on", "Where is this coming from",
"It depends on" keep theirs."""

SENTENCE_JOINERS: Final[frozenset[str]] = frozenset(
    {"and", "or", "but", "then", "so", "nor", "yet", "to"}
)
"""A word that starts the text after a removed link and continues the sentence the clause before
it began: the ``:`` or dash before the link goes with the link."""
_CLOSING = ".,;:!?)]}\"' \t"
"""What may follow a link that ends its sentence."""
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s+")
_LEAD_IN_END = (":", "-", "–", "—")


@dataclass(frozen=True)
class RenderedReply:
    """The customer-facing reply and what happened to its links."""

    text: str
    flags: tuple[LinkFlag, ...]
    """Problems, each at most once, in :data:`LINK_FLAGS` order; ``()`` for a clean reply."""
    linked: tuple[int, ...]
    """Chunk positions rendered as their url, in reply order."""

    @property
    def ok(self) -> bool:
        """No flag: nothing removed, and at most two links."""
        return not self.flags


def _sentence_start(left: str) -> int:
    """Offset in ``left`` where its last sentence starts (0 when it holds no sentence end)."""
    cut = 0
    for m in _SENTENCE_END.finditer(left):
        cut = m.end()
    return cut


def _phrase_key(clause: str) -> str:
    """``clause`` lower case, one space between words, curly quotes straight, no final ``:`` or
    punctuation: the form :data:`LEAD_IN_PHRASES` are written in."""
    c = clause.replace("\u2019", "'").casefold()
    return " ".join(c.split()).rstrip(":.!- ")


def _all_vocab(words: Sequence[str]) -> bool:
    """Every word is in :data:`LEAD_IN_VOCAB` (case, edge punctuation and a curly quote ignored)."""
    return all(
        w.strip(".!?,;:\"'()").replace("\u2019", "'").casefold() in LEAD_IN_VOCAB for w in words
    )


def _is_leaf_lead_in(c: str) -> bool:
    """``c`` (no comma, no placeholder) is made only of :data:`LEAD_IN_VOCAB` words and ends with
    ``:`` or a dash with at most :data:`LEAD_IN_COLON_MAX_WORDS` words ending in a
    :data:`LEAD_IN_COLON_WORDS` word, or has at most :data:`LEAD_IN_MAX_WORDS` words ending in a
    :data:`LEAD_IN_WORDS` word. A clause with any other word is content and stays."""
    if not c:
        return True
    if c.endswith(_LEAD_IN_END):
        words = c.rstrip("".join(_LEAD_IN_END) + " ").split()
        return not words or (
            len(words) <= LEAD_IN_COLON_MAX_WORDS
            and words[-1].strip(".!?\"'()").casefold() in LEAD_IN_COLON_WORDS
            and _all_vocab(words)
        )
    words = [w.strip(".!?\"'()").casefold() for w in c.split()]
    return len(words) <= LEAD_IN_MAX_WORDS and words[-1] in LEAD_IN_WORDS and _all_vocab(words)


def _phrase_head(c: str) -> str | None:
    """What stays of ``c`` when it ends with a :data:`LEAD_IN_PHRASES` phrase (whole words),
    that phrase and the comma before it removed; ``None`` when it does not. The phrase must be
    all of ``c`` or follow a comma or semicolon ("Renew online, for more information, please
    visit"); "Please take a look here" is not cut at the phrase."""
    for m in re.finditer(r"\S+", c):
        i = m.start()
        if _phrase_key(c[i:]) in LEAD_IN_PHRASES:
            head = c[:i].rstrip()
            if not head:
                return ""
            if head[-1] in ",;":
                return head[:-1].rstrip()
    return None


def _strip_lead_in(clause: str, *, leaf_ok: bool = True) -> str | None:
    """``clause`` without its lead-in: ``""`` when all of it is one, the part that stays when
    only a closing phrase or the part after the last comma is, ``None`` when it is content (or
    holds another placeholder: removing it would drop a valid link). ``leaf_ok=False`` (the text
    before a comma) does not apply the bare short-clause test: "Fill it out, see" keeps "Fill it
    out"; only a closing phrase or a lead-in after another comma goes."""
    c = clause.strip()
    if LINK_RE.search(c):
        return None
    head = _phrase_head(c)
    if head is not None:
        return _rest(head) if head else ""
    idx = max(c.rfind(","), c.rfind(";"))
    if idx < 0:
        return "" if leaf_ok and _is_leaf_lead_in(c) else None
    if c[idx + 1 :].strip() and _is_leaf_lead_in(c[idx + 1 :].strip()):
        return _rest(c[:idx].rstrip())
    return None


def _rest(head: str) -> str:
    """What stays of ``head`` once a lead-in after it is gone: ``head`` less its own trailing
    lead-in, but only a closing phrase or one after another comma ("Sure, here you go" gives
    "Sure"; "Fill it out" and "Here you go" stay)."""
    kept = _strip_lead_in(head, leaf_ok=False)
    return head if kept is None else kept


def _is_lead_in(clause: str) -> bool:
    """The whole ``clause`` is a lead-in (:func:`_strip_lead_in`)."""
    return _strip_lead_in(clause) == ""


_CONJ_AFTER_LINK = re.compile(r"(\}\})\s+(?:and|or)\s*$")
"""``... {{link:1}} and`` at the end of a head: the conjunction joined the removed link."""
_CONJ_BEFORE_LINK = re.compile(r"(?:and|or)\s+(?=\{\{link:)")
"""``and {{link:1}}`` at the start of a tail: the conjunction joined the removed link."""


_ORPHAN_DASH = re.compile(r"^[-\u2013\u2014]\s+")
"""A dash left at the start of a tail by a removed ``lead-in - link -``."""
_DANGLING = re.compile(r"(?:\s+[-\u2013\u2014]|:)$")
"""A ``:`` or a spaced dash left at the end of a head by a removed link."""
_LIST_COMMA = re.compile(r",\s*(?=\{\{link:)")
"""A ``,`` at the start of a tail that is followed by another link."""
_TRAILING_PREP = re.compile(
    r"(?<=\S)\s+(?:" + "|".join(sorted(DANGLING_PREPOSITIONS)) + r")$", re.IGNORECASE
)
"""A preposition directly before the removed link, at the end of its clause."""


def _join(head: str, tail: str) -> str:
    """``head`` and ``tail`` around a removed link: a ``:`` before it and an ``and`` / ``or``
    that only joined it to another link go; a ``,`` / ``;`` before punctuation goes."""
    head = _DANGLING.sub("", head.rstrip())
    tail = tail.lstrip()
    comma = _LIST_COMMA.match(tail)
    if head and comma:  # "Use {{link:2}}, {{link:1}}": the comma only joined two links
        tail = tail[comma.end() :]
    conj = _CONJ_BEFORE_LINK.match(tail)
    if conj and LINK_RE.search(tail):
        tail = tail[conj.end() :]
    elif not tail[:1].isalnum():
        head = _CONJ_AFTER_LINK.sub(r"\1", head)
    if not tail or tail[:1] in tuple(".,;:!?)"):
        head = _TRAILING_PREP.sub("", head.rstrip(",;").rstrip())
        return head + tail
    return head + (" " if head else "") + tail


def _ends_lead_in(left: str) -> bool:
    """``left`` ends with ``:`` or a spaced dash (the link followed it)."""
    return bool(_DANGLING.search(left.rstrip()))


def _continues_label(tail: str) -> bool:
    """The text after a removed link is what the label before it announces: it starts with a word
    or symbol, not closing punctuation, a dash, or a :data:`SENTENCE_JOINERS` word ("Renew via:
    {{link:2}} and pay." is one sentence, so the colon goes)."""
    first = tail.split(maxsplit=1)[0].strip(".,;:!?\"'()").casefold() if tail else ""
    return (
        bool(tail) and tail[0] not in _CLOSING + "-\u2013\u2014" and first not in SENTENCE_JOINERS
    )


def _remove(text: str, start: int, end: int) -> str:
    """``text`` without ``text[start:end]`` (a link), its line tidied (module docstring)."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    left, right = text[line_start:start], text[end:line_end]
    if left.endswith("(") and right.startswith(")"):
        left, right = left[:-1], right[1:]
    if not right.strip(_CLOSING):  # the link ends its sentence
        cut = _sentence_start(left)
        clause = left[cut:]
        kept = _strip_lead_in(clause)
        if kept == "":
            line = left[:cut].rstrip()
        elif kept is not None:
            line = left[:cut] + clause[: len(clause) - len(clause.lstrip())] + kept
            line += right.strip()
        else:
            line = _join(left, right.strip())
    elif _ends_lead_in(left):
        cut = _sentence_start(left)
        kept = _strip_lead_in(left[cut:])
        tail = right.lstrip()
        if kept is None and _continues_label(tail):
            # content label, text follows ("Fees: {{link:2}} $25."): only the link goes, the
            # ``:`` or dash stays because the text after it belongs to the label
            line = left.rstrip() + " " + tail
        elif kept is None:
            line = _join(left, right)
        else:  # "You can check here: {{link:2}} Thanks": the lead-in and its colon go
            head = _DANGLING.sub("", (left[:cut] + kept).rstrip())
            tail = _ORPHAN_DASH.sub("", tail)
            if head and head[-1] not in ".!?" and tail[:1].isupper():
                head += "."  # keep the sentence boundary the lead-in marked
            line = _join(head, tail)
    else:
        line = _join(left, right)
    if line.strip():
        return text[:line_start] + line + text[line_end:]
    if line_end < len(text):  # drop the line and its line break
        return text[:line_start] + text[line_end + 1 :]
    return text[: max(line_start - 1, 0)]


def _next_removal(text: str, chunks: Sequence[RagChunk]) -> tuple[int, int, LinkFlag] | None:
    """The first thing to remove, ``(start, end, flag)``; ``None`` when nothing is left."""
    spans = url_spans(text)
    if spans:
        return spans[0][0], spans[0][1], "raw_url"
    for s, e in malformed_link_spans(text):
        start, end = token_bounds(text, s, e)
        return (start, end, "malformed_link") if end > start else (s, e, "malformed_link")
    for m in LINK_RE.finditer(text):
        n = int(m.group(1))
        if n > len(chunks):
            return m.start(), m.end(), "unresolved_link"
        if not chunks[n - 1].linkable:
            return m.start(), m.end(), "link_not_linkable"
        if not chunks[n - 1].url:
            return m.start(), m.end(), "link_no_url"
    return None


def render_links(reply: str, chunks: Sequence[RagChunk]) -> RenderedReply:
    """The reply the customer sees: placeholders replaced by chunk urls, everything else that
    looks like a link removed and flagged (module docstring). ``chunks`` is the ``rag_context``
    the reply was generated with, in prompt order."""
    flags: set[LinkFlag] = set()
    if len(links_in(reply)) > MAX_LINKS:
        flags.add("too_many_links")
    text, changed = reply, False
    while (item := _next_removal(text, chunks)) is not None:
        start, end, flag = item
        flags.add(flag)
        text, changed = _remove(text, start, end), True
    linked: list[int] = []

    def _url(m: re.Match[str]) -> str:
        n = int(m.group(1))
        linked.append(n)
        return chunks[n - 1].url or ""  # url-less placeholders were removed above

    text = LINK_RE.sub(_url, text)
    if changed:
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text and reply.strip():
            flags.add("empty_reply")
    return RenderedReply(
        text=text, flags=tuple(f for f in LINK_FLAGS if f in flags), linked=tuple(linked)
    )


# --- URL matching for target rule 1 ----------------------------------------------------------

VERSION_SEGMENT_RE: Final = re.compile(
    r"v\d+(?:\.(?:\d+|x))*|\d+(?:\.(?:\d+|x))+|latest|current|stable", re.IGNORECASE
)
"""A path segment that names a documentation version, matched against the WHOLE segment:
``v5``, ``v5.2.1``, ``5.2``, ``5.x``, ``latest``, ``current``, ``stable``. A bare number (``12345``,
``2024``) is an id or a year, not a version, and is kept. Only a segment with a segment after it
is a version: the last segment names the page (``/releases/5.2``, ``/channels/stable``) and is
kept."""
VERSION_TOKEN: Final = "{version}"
"""What :func:`normalise_url` puts in place of a version segment."""
TRACKING_PARAMS: Final[frozenset[str]] = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid"})
"""Query keys dropped by :func:`normalise_url`, with every ``utm_*`` key."""
_UNRESERVED: Final = frozenset(string.ascii_letters + string.digits + "-._~")
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://", re.IGNORECASE)


def _pct(segment: str) -> str:
    """RFC 3986 6.2.2: decode percent-escaped unreserved characters, upper-case the rest."""

    def one(m: re.Match[str]) -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else "%" + m.group(1).upper()

    return _PCT.sub(one, segment)


def normalise_url(url: str) -> str:
    """The comparison key of ``url`` for target rule 1 (an agent URL that is a chunk's url).

    * scheme: dropped (``http``, ``https`` and no scheme are the same);
    * host: lower case, a leading ``www.`` and a trailing dot dropped, the default ports 80 and
      443 dropped, user info dropped;
    * path: empty segments dropped (so a trailing slash and ``//`` do not matter), percent
      escapes made canonical (RFC 3986 6.2.2), every version segment
      (:data:`VERSION_SEGMENT_RE`) that is not the last segment replaced by
      :data:`VERSION_TOKEN`; case is kept (paths are case-sensitive);
    * query: ``utm_*`` and :data:`TRACKING_PARAMS` keys dropped, the rest sorted;
    * fragment: dropped (an anchor in the same page links the same page), except a hash route
      (a fragment starting with ``/`` or ``!``, ``#/account/renew``, ``#!/faq``), which names a
      page of a single-page app and is kept.

    ``https://www.Docs.example.com/core/v5.2/install/?utm_source=x#top`` and
    ``docs.example.com/core/5.3/install`` both give ``docs.example.com/core/{version}/install``.
    """
    u = url.strip()
    if not _SCHEME.match(u):
        u = "//" + u
    parts = urlsplit(u)
    host = (parts.hostname or "").rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is not None and port not in (80, 443):
        host = f"{host}:{port}"
    segments = [_pct(s) for s in parts.path.split("/") if s]
    last = len(segments) - 1
    path = "".join(
        "/" + (VERSION_TOKEN if i < last and VERSION_SEGMENT_RE.fullmatch(s) else s)
        for i, s in enumerate(segments)
    )
    params = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    )
    query = "?" + urlencode(params) if params else ""
    route = "#" + parts.fragment if parts.fragment.startswith(("/", "!")) else ""
    return host + path + query + route


def chunk_for_url(
    url: str, chunks: Sequence[RagChunk], *, prefer: Sequence[int] = ()
) -> int | None:
    """The 1-based position of the chunk whose url matches ``url`` under :func:`normalise_url`;
    ``None`` when none does (a chunk without a url matches nothing).

    When several chunks match, the first of ``prefer`` that matches wins, else the first in
    prompt order. Target rule 1 passes the row's supporting positions, main first
    (:func:`~cx_voice.common.schemas.supporting_positions`), so a URL shared by a supporting
    chunk and a distractor links the supporting one (spec 2.2)."""
    key = normalise_url(url)
    hits = [n for n, c in enumerate(chunks, 1) if c.url and normalise_url(c.url) == key]
    for n in prefer:
        if n in hits:
            return n
    return hits[0] if hits else None

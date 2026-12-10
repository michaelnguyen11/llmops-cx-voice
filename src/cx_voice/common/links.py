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
2. A placeholder look-alike (``{{ link:1 }}``, ``{{link:0}}``, ``{{link:n}}``) is removed and
   flagged ``malformed_link``.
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
  before it, from the last sentence end on that line, is a *lead-in* (it is empty, ends with
  ``:`` or a dash, or has at most :data:`LEAD_IN_MAX_WORDS` words and ends with a
  :data:`LEAD_IN_WORDS` word such as "here"), the whole clause goes: ``"Hope that helps. Here's
  the article: {{link:9}}"`` becomes ``"Hope that helps."``, and a line left empty is removed with
  its line break;
* otherwise only the link goes, with the space before it, a ``:`` right before it, and an
  empty ``()`` around it.

A reply that is empty after removal is flagged ``empty_reply``. A reply with nothing to render
is returned unchanged, byte for byte.
"""

from __future__ import annotations

import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit

from cx_voice.common.schemas import (
    LINK_LIKE_RE,
    LINK_RE,
    MAX_LINKS,
    RagChunk,
    links_in,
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
    }
)
"""Last words of a lead-in clause without a colon ("You can read more here {{link:1}}", "See
{{link:1}}", "Check it out {{link:1}}"). Not "at": "Apply online at {{link:1}}" carries
content, so only the link goes."""
LEAD_IN_MAX_WORDS: Final = 12
"""A colon-less clause longer than this is content, not a lead-in, and is kept."""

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


def _is_lead_in(clause: str) -> bool:
    c = clause.strip()
    if not c or c.endswith(_LEAD_IN_END):
        return True
    words = c.split()
    last = words[-1].strip(".,;!?\"'()").casefold()
    return len(words) <= LEAD_IN_MAX_WORDS and last in LEAD_IN_WORDS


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
        lead_in = _is_lead_in(left[cut:])
        line = left[:cut].rstrip() if lead_in else left.rstrip() + right.strip()
    else:
        head = left.rstrip()
        if head.endswith(":"):
            head = head[:-1].rstrip()
        tail = right.lstrip()
        sep = "" if not head or tail[:1] in tuple(".,;:!?)") else " "
        line = head + sep + tail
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
    for m in LINK_LIKE_RE.finditer(text):
        if not LINK_RE.fullmatch(m.group(0)):
            return m.start(), m.end(), "malformed_link"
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
``2024``) is an id or a year, not a version, and is kept."""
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
      (:data:`VERSION_SEGMENT_RE`) replaced by :data:`VERSION_TOKEN`; case is kept (paths are
      case-sensitive);
    * query: ``utm_*`` and :data:`TRACKING_PARAMS` keys dropped, the rest sorted;
    * fragment: dropped (an anchor in the same page links the same page).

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
    path = "".join(
        "/" + (VERSION_TOKEN if VERSION_SEGMENT_RE.fullmatch(s) else s) for s in segments
    )
    params = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_PARAMS
    )
    query = "?" + urlencode(params) if params else ""
    return host + path + query


def chunk_for_url(url: str, chunks: Sequence[RagChunk]) -> int | None:
    """The 1-based position of the first chunk whose url matches ``url`` under
    :func:`normalise_url`; ``None`` when none does (a chunk without a url matches nothing)."""
    key = normalise_url(url)
    for n, c in enumerate(chunks, 1):
        if c.url and normalise_url(c.url) == key:
            return n
    return None

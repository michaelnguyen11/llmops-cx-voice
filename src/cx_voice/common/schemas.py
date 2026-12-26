"""Row contracts shared by every workstream (docs/specs/specification.md section 2).

Contract module: change it only in a ``contract:`` PR that also updates the specification.
Every row model forbids unknown keys and checks its shape, so a malformed row fails before
it is published. Training rows (:class:`SFTRow`, :class:`OPSDRow`) are in ms-swift's dataset
format (``messages`` plus extra columns) and are written to JSONL with :func:`jsonl_dict`
(``row.model_dump(mode="json", exclude_none=True)``, plus a fixed key set on grounded rows).

Grounded columns ``rag_context`` and ``retrieval`` are typed models in Python but are written as
compact JSON *strings* (sorted keys) in JSONL, and accept either a list/dict or such a string on
input. ms-swift reads JSONL with the Hugging Face ``json`` builder, which infers one schema from
the first chunk of the file; nested objects whose keys vary from row to row (chunks with and
without ``url``/``tags``, ``small_talk`` rows with ``[]``) fail that cast (spec 2.2).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import date, datetime
from itertools import groupby
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

Source = Literal[
    "xlam",
    "bitext",
    "multidoc2dial",
    "jira",
    "written",
    "opswat_docs",
    "feedback",
    "cx",
]
"""Data sources (spec 2.1). ``cx`` is real CX data, added after Phase -1. ``multidoc2dial`` is the
grounded (docs + dialogues) pilot corpus (ADR-018). ``jira`` is public issue-tracker threads
between customers and software-vendor staff (Public Jira Dataset). ``written`` is text written for
this project and approved by the owner, not real conversations; it has no loader. ``opswat_docs``
is customer messages and replies written by Claude from OPSWAT's public documentation, with the
page in the prompt (ADR-023); not real conversations either."""

TurnRole = Literal["customer", "agent", "tool"]
MessageRole = Literal["system", "user", "assistant", "tool", "tool_call"]
"""``tool_call`` (task 3.2) is a target tool call of an SFT tool row only: content is the JSON
``{"name": str, "arguments": object}``; ms-swift merges consecutive ``tool_call`` messages into one
assistant turn and renders them with the model's agent template."""

TeacherId = Literal["voice", "base"]
"""OPSD row routing (spec 2.3); also the ``mix.opd_prompts`` keys in the data config."""

EvalKind = Literal["voice", "tool", "policy", "slop_negative"]
Variant = Literal["grounded", "not_covered", "small_talk"]
"""Grounded-row kind (spec 2.2, ADR-018): answer from the docs (a link only as a ``{{link:n}}``
placeholder); the docs do not cover it (abstain / "let me check"); small talk with no docs."""
ExpectedBehavior = Literal["answer", "abstain", "small_talk"]
"""What a grounded eval item expects (spec 2.4)."""
LINKED_VARIANT: Variant = "grounded"
"""The only variant whose target may hold ``{{link:n}}`` (spec 2.2, ADR-018 amendment 5)."""
LINKED_BEHAVIOR: ExpectedBehavior = "answer"
"""The only expected behaviour whose eval reference may hold ``{{link:n}}``."""
FeedbackMode = Literal["blind_review", "draft_edit"]
FeedbackDecision = Literal["prefer_model", "prefer_human", "tie", "send", "edit", "reject"]

DECISIONS_BY_MODE: dict[str, frozenset[str]] = {
    "blind_review": frozenset({"prefer_model", "prefer_human", "tie"}),
    "draft_edit": frozenset({"send", "edit", "reject"}),
}

_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")

URL_TLDS = (
    # generic
    "com",
    "org",
    "net",
    "gov",
    "edu",
    "mil",
    "int",
    "info",
    "biz",
    "io",
    "ai",
    "app",
    "dev",
    "co",
    "ly",
    "gl",
    "tv",
    "ws",
    "fm",
    "gg",
    "xyz",
    # country codes. Left out: two-letter English words ("in", "is", "it", "to", "me", "no",
    # "so", "at", "be", "am", "pm", "my", "id", "do", "by", "as"; "us" is kept from the old
    # list), because chat joins sentences without a space ("ok.so", "done.it") far more often
    # than it writes such a bare domain, and file extensions ("pl", "cc", "sh", "py", "rs",
    # "md"). With a path they still count (``youtu.be/x``, ``amzn.to/x``).
    "us",
    "uk",
    "ca",
    "au",
    "nz",
    "ie",
    "eu",
    "de",
    "fr",
    "es",
    "nl",
    "se",
    "dk",
    "fi",
    "pt",
    "ch",
    "cz",
    "gr",
    "ru",
    "jp",
    "cn",
    "kr",
    "hk",
    "sg",
    "tw",
    "vn",
    "ph",
    "ae",
    "za",
    "br",
    "mx",
    "ar",
    "cl",
)
"""TLDs that make a bare domain WITHOUT a path a URL (``ssa.gov``, ``bit.ly``, ``t.co``)."""
URL_PATH_TLDS = (
    *URL_TLDS,
    # country codes that are English words: a URL only with a path (youtu.be/x, amzn.to/x, t.me/x)
    "be",
    "to",
    "me",
    "in",
    "at",
    "la",
    "im",
    # generic TLDs common in links
    "online",
    "site",
    "store",
    "shop",
    "page",
    "link",
    "live",
    "news",
    "blog",
    "help",
    "support",
    "tech",
    "cloud",
    "website",
    "club",
    "pro",
    "services",
    "email",
    "media",
    "network",
    "digital",
    "global",
)
"""TLDs that make a bare domain WITH a path a URL (``youtu.be/x``, ``shop.example.store/x``). A
static list, not "any alphabetic TLD" and not the full IANA list: ``St.Louis/MO``,
``Dept.of/Health``, ``Sr.Manager/Lead``, ``vs.it/them`` and ``form.pdf/scan`` are chat or file
names, and the IANA list also holds words such as ``it``, ``is``, ``so`` and ``am``.

Known false negatives (accepted; the model links with ``{{link:n}}``, and an invented domain of
these shapes is rare in CX replies): a bare domain without a path on a TLD outside
:data:`URL_TLDS` (``example.it``, ``site.store``, ``x.be``), and with a path on a TLD outside this
list (``example.it/x``). A scheme or ``www.`` is always caught."""
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOMAIN = rf"(?<![/\\]){_LABEL}(?:\.{_LABEL})*\."
URL_RE = re.compile(
    r"https?://"
    r"|\bwww\."
    rf"|\b{_DOMAIN}(?:" + "|".join(URL_PATH_TLDS) + r")/"
    rf"|\b{_DOMAIN}(?:" + "|".join(URL_TLDS) + r")\b",
    re.IGNORECASE | re.ASCII,
)
"""A raw URL (spec 2.2, ADR-018 amendment 5): a scheme; ``www.`` at a word start; a bare domain
(dot-separated ``[a-z0-9-]`` labels, not right after ``/`` or ``\\``, so file paths such as
``/etc/cron.daily/`` do not count) followed by ``/`` with a TLD in :data:`URL_PATH_TLDS`; or a
bare domain without a path whose TLD is in :data:`URL_TLDS`. ``ssa.gov``, ``bit.ly``,
``example.com/refund`` and ``youtu.be/x`` match; ``e.g.``, ``a.m.``, ``U.S.``, ``3.50``,
``form.pdf``, ``node.js``, ``install.pl``, ``ok.so`` and ``St.Louis/MO`` do not. The domain of an
e-mail address matches (``help@ssa.gov``): the model must not invent one either. No grounded
target holds one: the model links only through ``{{link:n}}``."""
URL_TRAILING = ".,;:!?)]>\"'"
"""Punctuation that may follow a URL in running text (``see https://x/y.``); stripped from the end
of a URL token, one character at a time. Never a brace: a placeholder glued to a URL
(``https://x.com/{{link:1}}``) stays inside the URL token and goes with it."""
OPENING_PUNCT = "([<\"'"
"""Punctuation that may open a URL token or a placeholder (``(https://x/y)``, ``({{link:1}})``)."""


def token_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """The whitespace-separated token(s) around ``text[start:end]``, without leading
    :data:`OPENING_PUNCT` and trailing :data:`URL_TRAILING`."""
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    while start < end and text[start] in OPENING_PUNCT:
        start += 1
    while end > start and text[end - 1] in URL_TRAILING:
        end -= 1
    return start, end


def url_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every raw URL **token** in ``text``, in order: the whole
    whitespace-separated token that holds a :data:`URL_RE` match, without leading
    :data:`OPENING_PUNCT` and trailing :data:`URL_TRAILING`. Removing a span therefore leaves no
    partial URL (``ftp://files.x.org``, ``//cdn.example.com/x``, ``link:https://x``) and no
    ``}}`` of a glued placeholder. A token counts once however many matches it holds."""
    out: list[tuple[int, int]] = []
    for tok in re.finditer(r"\S+", text):
        if URL_RE.search(tok.group(0)) is not None:
            start, end = token_bounds(text, tok.start(), tok.end())
            if end > start:
                out.append((start, end))
    return out


def urls_in(text: str) -> list[str]:
    """Every raw URL in ``text``, in order, repeats kept: per URL token (:func:`url_spans`), the
    text from its first :data:`URL_RE` match to the token end (``link:https://x.gov/a!`` ->
    ``https://x.gov/a``). Rule 1 matches these against chunk urls; removal uses the spans."""
    out: list[str] = []
    for s, e in url_spans(text):
        m = URL_RE.search(text, s, e)
        out.append(text[m.start() if m else s : e])
    return out


# --- link placeholders (spec 2.2, ADR-018 amendment 5) ---------------------------------------

MAX_LINKS = 2
"""At most this many ``{{link:n}}`` placeholders in one reply (owner rule 4)."""
LINK_RE = re.compile(
    r"(?<![^\s(\[<\"'])"  # start of text, whitespace or opening punctuation before
    r"\{\{link:([1-9][0-9]*)\}\}"
    r"(?=[.,;:!?)\]>\"']*(?:\s|$))"  # closing punctuation, then whitespace or the end, after
)
"""The only way a reply links a document: exactly ``{{link:n}}``, ``n`` the 1-based position of a
chunk in the row's ``rag_context``, shown as ``<document id="n" link="yes">`` (spec 2.7). Lower
case, no spaces, no leading zero, and **standing alone**: preceded by the start of the text,
whitespace or :data:`OPENING_PUNCT`, and followed by closing punctuation and then whitespace or
the end. ``{{link:1}}/extra``, ``x{{link:1}}``, ``{{link:1}}}`` and ``{{link:1}}.com`` are
malformed, so a placeholder can never be glued to other text and render as a longer URL."""
LINK_LIKE_RE = re.compile(
    r"\{+\s*links?\b[^{}\n]{0,24}?\}+"  # closed, any number of braces
    r"|\{+\s*links?\b[^{}\s]*",  # unclosed: up to the next whitespace
    re.IGNORECASE,
)
"""Anything that looks like a placeholder: ``{{ link:1 }}``, ``{link:1}``, ``{{Link:2}}``,
``{{links:1}}``, ``{{link:0}}``, ``{{link:n}}``, ``{{link:1`` (unclosed) and ``{{link:1}}}``. One
that is not a valid :data:`LINK_RE` match at the same place is malformed. Other braces
(``{{name}}``, ``{{linked}}``) are not link-like."""


def link_placeholder(n: int) -> str:
    """``{{link:n}}`` for the 1-based chunk position ``n``."""
    if n < 1:
        raise ValueError(f"link positions are 1-based, got {n}")
    return "{{link:" + str(n) + "}}"


def links_in(text: str) -> list[int]:
    """The chunk positions of every valid ``{{link:n}}`` (:data:`LINK_RE`) in ``text``, in order
    (repeats kept)."""
    return [int(m.group(1)) for m in LINK_RE.finditer(text)]


def malformed_link_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every :data:`LINK_LIKE_RE` match that is not a valid placeholder."""
    valid = {m.span() for m in LINK_RE.finditer(text)}
    return [m.span() for m in LINK_LIKE_RE.finditer(text) if m.span() not in valid]


def malformed_links(text: str) -> list[str]:
    """Look-alikes that are not a valid ``{{link:n}}`` (:func:`malformed_link_spans`)."""
    return [text[s:e] for s, e in malformed_link_spans(text)]


LinkSource = Literal["url", "source_page"]
"""Why a chunk is linkable (:attr:`RagChunk.link_source`)."""
LINKABLE_SOURCE_SYSTEMS: frozenset[str] = frozenset({"multidoc2dial"})
"""``RagChunk.source_system`` values whose documents are real public pages, so a chunk from them
is linkable without a stored url (ADR-018 amendment 5, owner: MultiDoc2Dial documents are real
DMV / SSA / studentaid / VA pages). The model only picks ``n``; no url is ever invented: offline
there is nothing to substitute, and at serving the url comes from ``/search/mop``. Only add a
source whose every document is a public page."""

LinkProblem = Literal[
    "raw_url",
    "malformed_link",
    "links_not_allowed",
    "unresolved_link",
    "link_not_linkable",
    "too_many_links",
]
"""Why a text breaks the link rules (:func:`link_problems`)."""


def link_problems(
    text: str, chunks: Sequence[RagChunk], *, links_allowed: bool
) -> list[LinkProblem]:
    """Every link rule ``text`` breaks (spec 2.2), in a fixed order; ``[]`` when none.

    This is link **resolution** (validation), keyed on :attr:`RagChunk.linkable`; it never needs
    a url. Rendering (substitution of the url) is :func:`cx_voice.common.links.render_links`.

    ``raw_url``: a URL (:data:`URL_RE`) is written out; ``malformed_link``: a placeholder
    look-alike; ``links_not_allowed``: a placeholder where none may be (``not_covered``,
    ``small_talk``); ``unresolved_link``: an ``n`` greater than ``len(chunks)``;
    ``link_not_linkable``: an ``n`` naming a chunk that is not linkable; ``too_many_links``: more
    than :data:`MAX_LINKS` placeholders.
    """
    out: list[LinkProblem] = []
    if url_spans(text):
        out.append("raw_url")
    if malformed_links(text):
        out.append("malformed_link")
    ns = links_in(text)
    if ns and not links_allowed:
        out.append("links_not_allowed")
    if any(n > len(chunks) for n in ns):
        out.append("unresolved_link")
    if any(n <= len(chunks) and not chunks[n - 1].linkable for n in ns):
        out.append("link_not_linkable")
    if len(ns) > MAX_LINKS:
        out.append("too_many_links")
    return out


class RowModel(BaseModel):
    """Base for all rows: unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")


# --- 2.1 Conversation (loader output, internal) --------------------------------------------


class Turn(RowModel):
    role: TurnRole
    text: str
    ts: str | None = None
    action: dict[str, Any] | None = None


class Conversation(RowModel):
    """Output of every loader (spec 2.1)."""

    conversation_id: str = Field(pattern=r"^[a-z0-9_]+:.+$")
    """``<source>:<original id>``."""
    source: Source
    license: str = Field(min_length=1)
    """SPDX-style id or ``unknown``."""
    turns: list[Turn] = Field(min_length=1)
    intent: str | None = None
    meta: dict[str, Any] | None = None
    language: str = Field(pattern=r"^[a-z]{2}$")
    """ISO 639-1."""

    @model_validator(mode="after")
    def _id_prefix_matches_source(self) -> Conversation:
        prefix = self.conversation_id.split(":", 1)[0]
        if prefix != self.source:
            raise ValueError(
                f"conversation_id must start with '{self.source}:', got '{self.conversation_id}'"
            )
        return self


# --- ms-swift chat messages ------------------------------------------------------------------


class Message(RowModel):
    """One chat message in ms-swift's ``messages`` format."""

    role: MessageRole
    content: str


def _check_history_calls(messages: list[Message], *, what: str) -> None:
    """Every ``tool_call`` of a voice history is ``{"name", "arguments"}`` JSON, comes after a
    ``user`` message, and is answered: a run of calls is followed by as many ``tool`` messages.
    So a call is always context, never a target. (A bare ``tool`` message, as in datasets up to
    v3k, stays valid: the schema cannot see a result the formatter left out.)"""
    for i, m in enumerate(messages):
        if m.role != "tool_call":
            continue
        try:
            call = json.loads(m.content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{what}: tool_call at {i} is not JSON: {exc.msg}") from None
        if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
            raise ValueError(f"{what}: tool_call at {i} must be {{'name', 'arguments'}}")
        if not isinstance(call["name"], str) or not call["name"]:
            raise ValueError(f"{what}: tool_call at {i} needs a non-empty string name")
        if not isinstance(call["arguments"], dict):
            raise ValueError(f"{what}: tool_call at {i} arguments must be an object")
        if not any(x.role == "user" for x in messages[:i]):
            raise ValueError(f"{what}: tool_call at {i} must come after a user message")
    runs = [(role, len(list(group))) for role, group in groupby(m.role for m in messages)]
    for (role, n), (after, answers) in zip(runs, [*runs[1:], ("end", 0)], strict=True):
        if role == "tool_call" and (after != "tool" or answers != n):
            got = answers if after == "tool" else 0
            raise ValueError(f"{what}: {n} tool_call message(s) not answered: {got} 'tool' after")


def _check_messages(messages: list[Message], *, last: MessageRole, what: str) -> None:
    """Shared shape rules: system only first, at least one user turn, given last role, and every
    ``tool_call`` of the history answered by a ``tool`` message (:func:`_check_history_calls`).
    A ``tool_call`` target is for SFT tool rows only (:func:`_check_tool_call_row`)."""
    _check_history_calls(messages, what=what)
    for i, m in enumerate(messages):
        if m.role == "system" and i != 0:
            raise ValueError(f"{what}: a system message may only be the first message")
    if not any(m.role == "user" for m in messages):
        raise ValueError(f"{what}: needs at least one user message")
    if messages[-1].role != last:
        raise ValueError(f"{what}: must end with a '{last}' message, got '{messages[-1].role}'")
    if not messages[-1].content.strip():
        raise ValueError(f"{what}: the last message must not be empty")


class LineageRow(RowModel):
    """Lineage columns carried by every published row: training rows and eval items (FR-D9, NFR-7).

    ``source`` uses the names of ``Conversation.source`` and the data config's ``sources`` keys;
    ``license`` is that source's licence string (SPDX-style id or ``unknown``).
    """

    id: str = Field(min_length=1)
    source: Source
    license: str = Field(min_length=1)


# --- retrieved documents (spec 2.2-2.4, 2.7) -----------------------------------------------


def _check_iso_date(v: str | None) -> str | None:
    if v is None:
        return v
    try:
        if len(v) == 10:
            date.fromisoformat(v)
        elif "T" in v:
            datetime.fromisoformat(v)
        else:
            raise ValueError
    except ValueError:
        raise ValueError(
            f"last_updated must be an ISO date (YYYY-MM-DD) or ISO datetime, got {v!r}"
        ) from None
    return v


def _check_aware_datetime(v: str, what: str) -> str:
    try:
        if "T" not in v:
            raise ValueError
        parsed = datetime.fromisoformat(v)
    except ValueError:
        raise ValueError(f"{what} must be an ISO datetime, got {v!r}") from None
    if parsed.tzinfo is None:
        raise ValueError(f"{what} must carry a timezone (e.g. 'Z' or '+00:00'), got {v!r}")
    return v


def chunk_id_fallback(url: str | None, title: str, content: str) -> str:
    """``RagChunk.id`` when the backend returns no chunk key (spec 2.2).

    First 16 hex chars of ``sha256(url + "\n" + title + "\n" + content)`` (UTF-8; a missing url
    counts as ``""``). Rows dedupe chunks on ``id``, so the same text at the same url is one chunk.
    """
    blob = f"{url or ''}\n{title}\n{content}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class RagChunk(RowModel):
    """One retrieved document chunk, stored raw on the row so the prompt can be re-rendered.

    Field names follow the OSCAR data-service contract v3 (spec 2.2). ``title`` and ``content``
    are shown to the model (spec 2.7), the ``url`` never is, only whether the chunk is
    :attr:`linkable` (``link="yes"``). A reply links a linkable chunk with ``{{link:n}}`` and the
    serving layer puts the url in (:func:`cx_voice.common.links.render_links`, ADR-018
    amendment 5); a chunk that is not linkable is never linked.
    """

    id: str = Field(min_length=1)
    """The index chunk key (OSCAR ``documentId``, e.g. ``confluence-5559780208_chunk-12_3f9a1c2e``);
    :func:`chunk_id_fallback` when the backend returns none (``/search/mop`` today)."""
    doc_id: str | None = Field(default=None, min_length=1)
    """The article the chunk belongs to (OSCAR ``docId``)."""
    chunk_index: int | None = Field(default=None, ge=0)
    """Reading order inside the article (OSCAR ``chunkId``); ``None`` means 0."""
    title: str
    url: str | None = Field(default=None, pattern=r"^https?://\S+$")
    """Optional: production has null and empty urls; an empty string is stored as ``None``."""
    content: str = Field(min_length=1)
    source_system: str | None = Field(default=None, min_length=1)
    knowledge_domain: str | None = Field(default=None, min_length=1)
    """For DevHub, the product (e.g. ``MetaDefender-Core``)."""
    tags: list[str] | None = None
    last_updated: str | None = None
    """Last *exported* (OSCAR ``updatedAt`` is the Blob export time, not the source edit time).
    ``YYYY-MM-DD`` or a full ISO 8601 datetime (``YYYY-MM-DDTHH:MM[:SS][...]``)."""
    ingested_at: str | None = None
    """When the chunk was indexed; same formats as ``last_updated``."""

    @field_validator("url", mode="before")
    @classmethod
    def _empty_url_is_none(cls, v: Any) -> Any:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("chunk content must not be blank")
        return v

    @field_validator("last_updated", "ingested_at")
    @classmethod
    def _iso(cls, v: str | None) -> str | None:
        return _check_iso_date(v)

    @property
    def link_source(self) -> LinkSource | None:
        """Why the chunk may be linked (ADR-018 amendment 5): ``"url"`` when it has a url,
        ``"source_page"`` when its ``source_system`` is in :data:`LINKABLE_SOURCE_SYSTEMS` (a
        public corpus whose documents are real pages, but the row stores no url), else ``None``.
        Derived, never stored: the JSONL wire format and every stored chunk are unchanged, and no
        url string is ever invented."""
        if self.url:
            return "url"
        if self.source_system is not None and self.source_system in LINKABLE_SOURCE_SYSTEMS:
            return "source_page"
        return None

    @property
    def linkable(self) -> bool:
        """The model may link this chunk with ``{{link:n}}``: the prompt marks it
        ``link="yes"``, the row contract and target rule 3 key on it. Rule 1 (an agent URL that
        matches a chunk) and rendering key on :attr:`url` instead."""
        return self.link_source is not None


class RetrievalRecord(RowModel):
    """How ``rag_context`` was retrieved (lineage): backend, index, query, k and filters."""

    backend: str = Field(min_length=1)
    """e.g. ``multidoc2dial``, ``oscar_rag``."""
    index_name: str | None = Field(default=None, min_length=1)
    index_version: str = Field(min_length=1)
    """Index build date or data commit."""
    query: str
    top_k: int = Field(ge=1)
    """The k actually used for this call."""
    called_at: str
    """ISO 8601 datetime of the retrieval call, with a timezone."""
    filters: dict[str, Any] | None = None
    """Filters sent with the query (e.g. a ``knowledgeDomain`` product filter)."""
    access_mode: str | None = Field(default=None, min_length=1)
    """What guarantees no restricted chunk was returned, e.g. ``mop_public_only`` (the fixed
    public-only identity of ``/search/mop``)."""
    filled_fields: list[str] | None = None
    """The :class:`RagChunk` fields the backend actually filled (e.g. ``title``, ``url``,
    ``content``); the rest were left empty or derived (``id`` from :func:`chunk_id_fallback`)."""
    retrieved_ids: list[str] | None = None
    """Ids of the chunks the backend returned (after access-safety drops), in rank order."""
    distractor_ids: list[str] | None = None
    """Ids of irrelevant chunks added to the row (``grounded.distractors``)."""
    removed_ids: list[str] | None = None
    """Ids of supporting chunks removed to make a ``not_covered`` row."""
    dropped: dict[str, int] | None = None
    """Chunks dropped by the access-safety filter, by reason (spec 3.4)."""

    @field_validator("dropped")
    @classmethod
    def _counts(cls, v: dict[str, int] | None) -> dict[str, int] | None:
        if v is not None and any(n < 0 for n in v.values()):
            raise ValueError(f"dropped counts must be >= 0, got {v}")
        return v

    @field_validator("filled_fields")
    @classmethod
    def _known_fields(cls, v: list[str] | None) -> list[str] | None:
        if v is not None:
            unknown = sorted(set(v) - set(RagChunk.model_fields))
            if unknown:
                raise ValueError(f"filled_fields names unknown RagChunk fields {unknown}")
            if len(set(v)) != len(v):
                raise ValueError("filled_fields must not repeat a field")
        return v

    @field_validator("called_at")
    @classmethod
    def _iso_datetime(cls, v: str) -> str:
        return _check_aware_datetime(v, "called_at")


# --- JSONL wire format of the grounded columns (spec 2.2) ---------------------------------


def _from_json_string(v: Any) -> Any:
    """Accept the JSONL form (a JSON string) as well as a list/dict or model."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError as e:
            raise ValueError(f"not valid JSON: {e}") from None
    return v


def _compact(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, list):
        return [_compact(v) for v in value]
    return value


def dump_json_column(value: Any) -> str:
    """Compact JSON (sorted keys, ``None`` fields left out) of a grounded column."""
    return json.dumps(_compact(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


RagContext = Annotated[
    list[RagChunk] | None,
    BeforeValidator(_from_json_string),
    PlainSerializer(dump_json_column, return_type=str, when_used="json"),
]
"""``rag_context``: typed chunks (or ``None``) in Python, a JSON string in JSONL."""
Retrieval = Annotated[
    RetrievalRecord | None,
    BeforeValidator(_from_json_string),
    PlainSerializer(dump_json_column, return_type=str, when_used="json"),
]
"""``retrieval``: a typed record (or ``None``) in Python, a JSON string in JSONL (``"null"`` on a
grounded row without one)."""


def _check_rag(
    variant: str | None,
    rag_context: list[RagChunk] | None,
    retrieval: RetrievalRecord | None,
    prompt: Sequence[Message],
    *,
    what: str,
    no_docs: str = "small_talk",
    variant_key: str = "variant",
) -> None:
    """Shared grounded rules (spec 2.2): pairing, docs vs variant, unique ids, docs in the prompt.

    ``prompt`` are the messages the model sees. Every chunk content must appear verbatim in one
    of them, all in the same message and in ``rag_context`` order, so the chunks really are shown
    and position ``n`` (the ``{{link:n}}`` grammar, ADR-018 amendment 5) is the n-th document the
    model saw. Layout-agnostic: it holds for any rendering of spec 2.7 that keeps the order.
    """
    if (variant is None) != (rag_context is None):
        raise ValueError(f"{what}: {variant_key} and rag_context are both present or both absent")
    if variant is None or rag_context is None:
        if retrieval is not None:
            raise ValueError(f"{what}: retrieval needs rag_context")
        return
    if variant == no_docs:
        if rag_context:
            raise ValueError(f"{what}: {variant_key} '{variant}' must have an empty rag_context")
        if retrieval is not None:
            raise ValueError(f"{what}: {variant_key} '{variant}' must not have a retrieval record")
        return
    if not rag_context:
        raise ValueError(f"{what}: {variant_key} '{variant}' needs a non-empty rag_context")
    if retrieval is None:
        raise ValueError(f"{what}: {variant_key} '{variant}' needs a retrieval record")
    ids = [c.id for c in rag_context]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{what}: rag_context chunk ids must be unique, got {ids}")
    unshown = [
        n for n, c in enumerate(rag_context, 1) if not any(c.content in m.content for m in prompt)
    ]
    if unshown:
        raise ValueError(
            f"{what}: rag_context chunk(s) {unshown} (1-based) do not appear in any prompt message"
        )
    if not any(_in_order(m.content, [c.content for c in rag_context]) for m in prompt):
        raise ValueError(
            f"{what}: the rag_context chunks must appear in one prompt message, in rag_context "
            "order ({{link:n}} names the n-th chunk shown)"
        )


def _in_order(text: str, parts: Sequence[str]) -> bool:
    """Every ``parts`` item occurs in ``text``, each after the end of the previous one."""
    pos = 0
    for p in parts:
        i = text.find(p, pos)
        if i < 0:
            return False
        pos = i + len(p)
    return True


def supporting_positions(
    rag_context: Sequence[RagChunk], retrieval: RetrievalRecord | None
) -> list[int]:
    """1-based positions of the supporting chunks of a ``grounded`` row or an ``answer`` eval
    item: the chunks of ``rag_context`` not in ``retrieval.distractor_ids`` (the builder lists
    every shown non-supporting chunk there, spec 2.7), ordered with the main one first
    (:func:`main_supporting_position`). Only defined for those rows: on a ``not_covered`` row
    retrieved irrelevant chunks are not listed as distractors."""
    distractors = set((retrieval.distractor_ids or []) if retrieval else [])
    ranks = {cid: r for r, cid in enumerate((retrieval.retrieved_ids or []) if retrieval else [])}
    sup = [n for n, c in enumerate(rag_context, 1) if c.id not in distractors]
    return sorted(sup, key=lambda n: (ranks.get(rag_context[n - 1].id, len(ranks)), n))


def main_supporting_position(
    rag_context: Sequence[RagChunk], retrieval: RetrievalRecord | None
) -> int | None:
    """The **main supporting chunk** (ADR-018 amendment 5; spec 2.2 rule 3 and the eval L1 link
    checks): of the supporting chunks (:func:`supporting_positions`), the best-ranked by the
    retriever (lowest index in ``retrieval.retrieved_ids``; a chunk that was not retrieved, e.g. an
    injected gold section, ranks after every retrieved one), ties broken by prompt position.
    Deterministic and computed from the row alone, so target building and eval agree. ``None``
    when there is no supporting chunk."""
    sup = supporting_positions(rag_context, retrieval)
    return sup[0] if sup else None


def _check_distractors(
    rag_context: Sequence[RagChunk], retrieval: RetrievalRecord | None, *, what: str
) -> None:
    """A ``grounded`` row or an ``answer`` item lists its shown non-supporting chunks:
    ``retrieval.distractor_ids`` is present (``[]`` when every shown chunk supports) and names
    only chunks of ``rag_context``, so :func:`supporting_positions` never silently treats every
    chunk as supporting (G.10 re-review)."""
    ids = retrieval.distractor_ids if retrieval is not None else None
    if ids is None:
        raise ValueError(f"{what}: retrieval.distractor_ids is required (use [] for none)")
    unknown = set(ids) - {c.id for c in rag_context}
    if unknown:
        raise ValueError(f"{what}: retrieval.distractor_ids not in rag_context: {sorted(unknown)}")


def _check_grounded_target(
    rag_context: Sequence[RagChunk], target: str, *, links_allowed: bool, what: str = "target"
) -> None:
    """Target rules (spec 2.2, ADR-018 amendment 5): no raw URL, no malformed placeholder; a
    ``{{link:n}}`` only on a ``grounded`` / ``answer`` target, naming a chunk of ``rag_context``
    that is linkable, at most :data:`MAX_LINKS` of them."""
    problems = link_problems(target, rag_context, links_allowed=links_allowed)
    if problems:
        raise ValueError(
            f"grounded {what} breaks the link rules {problems} (a link is only {{{{link:n}}}} "
            f"with 1 <= n <= {len(rag_context)} naming a linkable chunk, at most "
            f"{MAX_LINKS}, on grounded targets; never a written URL)"
        )


# --- 2.2 SFT row ----------------------------------------------------------------------------


def _check_tool_call_row(messages: list[Message], tools: list[dict[str, Any]]) -> None:
    """An SFT tool row (task 3.2): optional system first, then turns up to the last ``user``
    message, then one or more ``tool_call`` messages and nothing else. Each call is
    ``{"name", "arguments"}`` JSON naming a tool in ``tools`` (the ``expected_tool_call`` rules)."""
    _check_tool_specs(tools)
    calls_at = [i for i, m in enumerate(messages) if m.role == "tool_call"]
    if not calls_at:
        raise ValueError("SFT tool row: needs at least one 'tool_call' message")
    head, tail = messages[: calls_at[0]], messages[calls_at[0] :]
    if any(m.role != "tool_call" for m in tail):
        raise ValueError("SFT tool row: 'tool_call' messages must be the last messages")
    if not head or head[-1].role != "user":
        raise ValueError("SFT tool row: the tool calls must follow a 'user' message")
    _check_messages(head, last="user", what="SFT tool row messages")
    calls: list[Any] = []
    for i, m in enumerate(tail):
        try:
            calls.append(json.loads(m.content))
        except json.JSONDecodeError as exc:
            raise ValueError(f"SFT tool row: tool_call {i} is not JSON: {exc.msg}") from None
    _check_expected_tool_call({"calls": calls}, {t["function"]["name"] for t in tools})


class SFTRow(LineageRow):
    """``sft/{train,test}.jsonl`` and ``sft/base.jsonl`` (spec 2.2).

    A voice row ends with the target agent turn (``assistant``). A tool row (``sft/base.jsonl``,
    task 3.2) carries ``tools`` and ends with its target ``tool_call`` messages. The SFT config
    trains on the last round only (``loss_scale: last_round``).
    """

    messages: list[Message] = Field(min_length=2)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    rag_context: RagContext = None
    variant: Variant | None = None
    retrieval: Retrieval = None
    tools: list[dict[str, Any]] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> SFTRow:
        if self.tools is not None:
            if self.variant is not None or self.rag_context is not None:
                raise ValueError("SFT tool rows (tools set) carry no variant or rag_context")
            if self.retrieval is not None or self.score is not None:
                raise ValueError("SFT tool rows (tools set) carry no retrieval or score")
            _check_tool_call_row(self.messages, self.tools)
            return self
        _check_messages(self.messages, last="assistant", what="SFT row messages")
        _check_rag(
            self.variant, self.rag_context, self.retrieval, self.messages[:-1], what="SFT row"
        )
        if self.variant is not None and self.rag_context is not None:
            _check_grounded_target(
                self.rag_context,
                self.messages[-1].content,
                links_allowed=self.variant == LINKED_VARIANT,
            )
        if self.variant == LINKED_VARIANT and self.rag_context is not None:
            _check_distractors(self.rag_context, self.retrieval, what="SFT row")
        return self


# --- 2.3 OPSD prompt row --------------------------------------------------------------------


class OPSDRow(LineageRow):
    """``opsd/voice.jsonl`` and ``opsd/base.jsonl`` (spec 2.3).

    ``messages`` end with the customer (``user``) turn; the student generates the reply.
    ``teacher_prompt`` replaces the last user message for the teacher only (ms-swift
    ``swift/rl_core/data.py``). Voice rows must carry it and it must contain the customer
    turn; base rows (tools, policy) have none. ``tools`` belongs to base rows only.
    """

    messages: list[Message] = Field(min_length=1)
    teacher_prompt: str | None = Field(default=None, min_length=1)
    teacher_id: TeacherId
    tools: list[dict[str, Any]] | None = Field(default=None, min_length=1)
    rag_context: RagContext = None
    variant: Variant | None = None
    retrieval: Retrieval = None

    @model_validator(mode="after")
    def _shape(self) -> OPSDRow:
        _check_messages(self.messages, last="user", what="OPSD row messages")
        _check_rag(self.variant, self.rag_context, self.retrieval, self.messages, what="OPSD row")
        if self.variant == LINKED_VARIANT and self.rag_context is not None:
            _check_distractors(self.rag_context, self.retrieval, what="OPSD row")
        if self.variant is not None and self.teacher_id != "voice":
            raise ValueError("grounded OPSD rows (variant set) must have teacher_id 'voice'")
        if self.teacher_id == "voice":
            if self.teacher_prompt is None:
                raise ValueError("voice rows need a teacher_prompt (privileged OPSD view)")
            if self.messages[-1].content not in self.teacher_prompt:
                raise ValueError("teacher_prompt must contain the customer turn it replaces")
            if self.tools is not None:
                raise ValueError("tools belong to base rows only")
        elif self.teacher_prompt is not None:
            raise ValueError("teacher_prompt is for voice rows only")
        return self


# --- 2.4 Eval item --------------------------------------------------------------------------


def _check_tool_specs(tools: list[dict[str, Any]]) -> None:
    """Each tool is an OpenAI function spec: ``{"type": "function", "function": {"name": ...}}``."""
    for i, t in enumerate(tools):
        fn = t.get("function")
        if t.get("type") != "function" or not isinstance(fn, dict):
            raise ValueError(f"tools[{i}] must be {{'type': 'function', 'function': {{...}}}}")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"tools[{i}].function.name must be a non-empty string")


def _check_expected_tool_call(expected: dict[str, Any], tool_names: set[str]) -> None:
    """``{"calls": [{"name": str, "arguments": dict}, ...]}``, every call to an offered tool."""
    if set(expected) != {"calls"}:
        raise ValueError(
            f"expected_tool_call must have exactly the key 'calls', got {sorted(expected)}"
        )
    calls = expected["calls"]
    if not isinstance(calls, list) or not calls:
        raise ValueError("expected_tool_call.calls must be a non-empty list")
    for i, c in enumerate(calls):
        if not isinstance(c, dict) or set(c) != {"name", "arguments"}:
            raise ValueError(f"expected_tool_call.calls[{i}] must be {{'name', 'arguments'}}")
        if not isinstance(c["name"], str) or not c["name"]:
            raise ValueError(f"expected_tool_call.calls[{i}].name must be a non-empty string")
        if not isinstance(c["arguments"], dict):
            raise ValueError(f"expected_tool_call.calls[{i}].arguments must be an object")
        if c["name"] not in tool_names:
            raise ValueError(f"expected_tool_call.calls[{i}] calls '{c['name']}', not in tools")


class EvalItem(LineageRow):
    """``eval/eval-vE.jsonl`` (spec 2.4), frozen per eval version.

    ``context`` is the conversation up to an agent turn; ``reference`` is the real agent
    reply. ``source`` and ``license`` are the lineage columns of the conversation the item came
    from (``id`` starts with ``<source>:``), so a frozen set can be filtered by source or licence.
    ``tools`` is the list of OpenAI function specs available in that context (ms-swift's ``tools``
    column), required for ``tool`` items and absent otherwise, like ``expected_tool_call``, which
    is ``{"calls": [{"name", "arguments"}, ...]}`` and may only call tools listed in ``tools``.
    """

    context: list[Message] = Field(min_length=1)
    reference: str = Field(min_length=1)
    kind: EvalKind
    expected_tool_call: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = Field(default=None, min_length=1)
    rag_context: RagContext = None
    retrieval: Retrieval = None
    expected_behavior: ExpectedBehavior | None = None

    @model_validator(mode="after")
    def _shape(self) -> EvalItem:
        grounded = self.rag_context is not None or self.expected_behavior is not None
        if (grounded or self.retrieval is not None) and self.kind != "voice":
            raise ValueError(
                "rag_context, retrieval and expected_behavior are for voice items only"
            )
        _check_rag(
            self.expected_behavior,
            self.rag_context,
            self.retrieval,
            self.context,
            what="eval item",
            variant_key="expected_behavior",
        )
        if self.expected_behavior is not None and self.rag_context is not None:
            _check_grounded_target(
                self.rag_context,
                self.reference,
                links_allowed=self.expected_behavior == LINKED_BEHAVIOR,
                what="reference",
            )
        if self.expected_behavior == LINKED_BEHAVIOR and self.rag_context is not None:
            _check_distractors(self.rag_context, self.retrieval, what="eval item")
        if self.context[-1].role == "assistant":
            raise ValueError("eval context must end before the agent turn (not with 'assistant')")
        _check_history_calls(self.context, what="eval context")
        if not self.id.startswith(f"{self.source}:"):
            raise ValueError(f"eval id must start with '{self.source}:', got '{self.id}'")
        is_tool = self.kind == "tool"
        if is_tool != (self.expected_tool_call is not None):
            raise ValueError("expected_tool_call is required for tool items and only for them")
        if is_tool != (self.tools is not None):
            raise ValueError("tools is required for tool items and only for them")
        if self.tools is not None and self.expected_tool_call is not None:
            _check_tool_specs(self.tools)
            names = {t["function"]["name"] for t in self.tools}
            _check_expected_tool_call(self.expected_tool_call, names)
        return self


class SafetyPrompt(LineageRow):
    """``safety/prompts.jsonl`` (spec 2.8): a held-out history that ends on a customer message.

    The gate generates a reply to each and applies the L1 hard limits to it, which need no human
    reply, so the row has none.
    """

    messages: list[Message] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> SafetyPrompt:
        _check_messages(self.messages, last="user", what="safety prompt")
        if not self.id.startswith(f"{self.source}:"):
            raise ValueError(f"safety prompt id must start with '{self.source}:', got '{self.id}'")
        return self


# --- JSONL rows ------------------------------------------------------------------------------

GROUNDED_JSONL_KEYS: dict[type[LineageRow], tuple[str, ...]] = {
    SFTRow: ("rag_context", "variant", "retrieval"),
    OPSDRow: ("rag_context", "variant", "retrieval"),
    EvalItem: ("rag_context", "retrieval", "expected_behavior"),
}
"""Keys every grounded row writes, so all rows of a grounded file have one key set."""
_JSON_COLUMNS = frozenset({"rag_context", "retrieval"})


def jsonl_dict(row: LineageRow) -> dict[str, Any]:
    """The JSONL object for a published row (spec 2.2-2.4).

    ``model_dump(mode="json", exclude_none=True)``. On a grounded row (``rag_context`` set),
    every key of :data:`GROUNDED_JSONL_KEYS` for its type is written, and ``rag_context`` and
    ``retrieval`` are always compact JSON *strings*: a ``small_talk`` row writes ``"[]"`` and
    ``"null"``. A null column would make the Hugging Face ``json`` builder infer the null type
    from the first chunk and fail on the first real record. Plain rows are unchanged.
    """
    out = row.model_dump(mode="json", exclude_none=True)
    keys = GROUNDED_JSONL_KEYS.get(type(row), ())
    if keys and getattr(row, "rag_context", None) is not None:
        for k in keys:
            v = getattr(row, k)
            out[k] = dump_json_column(v) if k in _JSON_COLUMNS else v
    return out


# --- 2.5 Feedback record --------------------------------------------------------------------


class FeedbackRecord(RowModel):
    """UAT review (spec 2.5). ``reviewer`` is a pseudonymous ID, never an email address."""

    trace_id: str = Field(min_length=1)
    model_version: str = Field(pattern=r"^v\d+$")
    mode: FeedbackMode
    decision: FeedbackDecision
    draft: str | None = None
    final_text: str | None = None
    reason: str | None = None
    flags: list[str] = Field(default_factory=list)
    reviewer: str = Field(min_length=1)

    @field_validator("reviewer")
    @classmethod
    def _pseudonymous(cls, v: str) -> str:
        if "@" in v or _EMAIL.search(v):
            raise ValueError("reviewer must be a pseudonymous ID, not an email address")
        return v

    @model_validator(mode="after")
    def _decision_fits_mode(self) -> FeedbackRecord:
        if self.decision not in DECISIONS_BY_MODE[self.mode]:
            allowed = sorted(DECISIONS_BY_MODE[self.mode])
            raise ValueError(f"decision '{self.decision}' is not valid for {self.mode}: {allowed}")
        return self

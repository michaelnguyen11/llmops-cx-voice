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

Source = Literal["abcd", "twitter", "ubuntu", "xlam", "bitext", "multidoc2dial", "feedback", "cx"]
"""Data sources (spec 2.1). ``cx`` is real CX data, added after Phase -1. ``multidoc2dial`` is the
grounded (docs + dialogues) pilot corpus (ADR-018)."""

TurnRole = Literal["customer", "agent", "tool"]
MessageRole = Literal["system", "user", "assistant", "tool"]

TeacherId = Literal["voice", "base"]
"""OPSD row routing (spec 2.3); also the ``mix.opd_prompts`` keys in the data config."""

EvalKind = Literal["voice", "tool", "policy", "slop_negative"]
Variant = Literal["grounded", "not_covered", "small_talk"]
"""Grounded-row kind (spec 2.2, ADR-018): answer from the docs (a link only as a shown chunk's
verbatim url); the docs do not cover it (abstain / "let me check"); small talk with no docs."""
ExpectedBehavior = Literal["answer", "abstain", "small_talk"]
"""What a grounded eval item expects (spec 2.4)."""
FeedbackMode = Literal["blind_review", "draft_edit"]
FeedbackDecision = Literal["prefer_model", "prefer_human", "tie", "send", "edit", "reject"]

DECISIONS_BY_MODE: dict[str, frozenset[str]] = {
    "blind_review": frozenset({"prefer_model", "prefer_human", "tie"}),
    "draft_edit": frozenset({"send", "edit", "reject"}),
}

_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")

URL_TLDS = ("com", "org", "net", "gov", "edu", "io", "co", "us", "uk", "info", "biz", "mil")
URL_RE = re.compile(
    r"https?://"
    r"|\bwww\."
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:" + "|".join(URL_TLDS) + r")\b(?:/\S*)?",
    re.IGNORECASE | re.ASCII,
)
"""A URL in a reply: a scheme, ``www.`` at a word start, or a bare domain (word, dot, a common
TLD from :data:`URL_TLDS`, optional path) at word boundaries. ``ssa.gov`` and
``example.com/refund`` match; ``Awww.`` and ``e.g. this`` do not. A grounded target may contain
one only as the verbatim ``url`` of a shown chunk (:func:`unprovenanced_urls`, ADR-018 amendment
3)."""
URL_TRAILING = ".,;:!?)]}>\"'"
"""Punctuation that may follow a URL in running text (``see https://x/y.``); stripped from the end
of a URL token, one character at a time, when matching it against chunk urls."""


def _url_tokens(text: str) -> list[str]:
    """One string per whitespace-separated token that holds a :data:`URL_RE` match: the token from
    its first match to its end (``(https://x/y).`` -> ``https://x/y).``)."""
    out: list[str] = []
    for tok in text.split():
        m = URL_RE.search(tok)
        if m is not None:
            out.append(tok[m.start() :])
    return out


def urls_in(text: str) -> list[str]:
    """Every URL in ``text``, in order (repeats kept), one per whitespace-separated token.

    A token counts once however many :data:`URL_RE` matches it holds (``https://www.ssa.gov/x``
    is one URL, ``ssa.gov or www.va.gov`` two); the URL runs from the token's first match to its
    end, without trailing :data:`URL_TRAILING` punctuation.
    """
    return [t.rstrip(URL_TRAILING) for t in _url_tokens(text)]


def _provenanced(token: str, allowed: set[str]) -> bool:
    """``token`` is a chunk url, possibly followed by trailing punctuation."""
    t = token
    while True:
        if t in allowed:
            return True
        if not t or t[-1] not in URL_TRAILING:
            return False
        t = t[:-1]


def unprovenanced_urls(text: str, chunks: Sequence[RagChunk]) -> list[str]:
    """The URLs of ``text`` (:func:`urls_in`) that are not the verbatim ``url`` of a chunk.

    Provenance rule (spec 2.2, ADR-018 amendment 3): the model may write a link only by copying
    the ``url`` of a chunk it was shown, character for character (trailing sentence punctuation
    after it is allowed). A bare domain, a shortened, re-cased or edited url, or any URL when no
    chunk has a url (``[]``: small talk, or MultiDoc2Dial, which has no urls) is unprovenanced.
    """
    allowed = {c.url for c in chunks if c.url}
    return [t.rstrip(URL_TRAILING) for t in _url_tokens(text) if not _provenanced(t, allowed)]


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


def _check_messages(messages: list[Message], *, last: MessageRole, what: str) -> None:
    """Shared shape rules: system only first, at least one user turn, given last role."""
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

    Field names follow the OSCAR data-service contract v3 (spec 2.2). ``title``, ``url`` (when
    present) and ``content`` are shown to the model (spec 2.7); a reply may link a chunk only by
    copying its ``url`` verbatim, and a chunk without a url gets no link (ADR-018 amendment 3).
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

    ``prompt`` are the messages the model sees. Every chunk content must appear verbatim in at
    least one of them, so the chunks really are shown (layout-agnostic: it holds for any rendering
    of spec 2.7).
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


def _check_grounded_target(
    rag_context: Sequence[RagChunk], target: str, *, what: str = "target"
) -> None:
    """Target rule (spec 2.2, ADR-018 amendment 3): every URL is a shown chunk's verbatim url."""
    bad = unprovenanced_urls(target, rag_context)
    if bad:
        raise ValueError(
            f"grounded {what} has {len(bad)} URL(s) that are not the verbatim url of a shown "
            "chunk (copy a chunk's url or write no link)"
        )


# --- 2.2 SFT row ----------------------------------------------------------------------------


class SFTRow(LineageRow):
    """``sft/{train,dev}.jsonl`` (spec 2.2). The last message is the target agent turn.

    The SFT config trains on that turn only (``loss_scale: last_round``).
    """

    messages: list[Message] = Field(min_length=2)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    rag_context: RagContext = None
    variant: Variant | None = None
    retrieval: Retrieval = None

    @model_validator(mode="after")
    def _shape(self) -> SFTRow:
        _check_messages(self.messages, last="assistant", what="SFT row messages")
        _check_rag(
            self.variant, self.rag_context, self.retrieval, self.messages[:-1], what="SFT row"
        )
        if self.variant is not None and self.rag_context is not None:
            _check_grounded_target(self.rag_context, self.messages[-1].content)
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
            _check_grounded_target(self.rag_context, self.reference, what="reference")
        if self.context[-1].role == "assistant":
            raise ValueError("eval context must end before the agent turn (not with 'assistant')")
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

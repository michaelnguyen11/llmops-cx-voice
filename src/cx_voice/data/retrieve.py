"""Retrievers for the grounded build (task G.2, ADR-018, spec 2.2, 2.7 and 3.4).

Two backends behind one :class:`Retriever` protocol, chosen by ``data.grounded.retriever.backend``
only:

- :class:`Multidoc2DialRetriever`: BM25 (k1 1.5, b 0.75) over the MultiDoc2Dial section chunks,
  plain Python. Deterministic: ties break on the chunk id.
- :class:`OscarRagRetriever`: ``POST`` to the public-only ``/search/mop`` endpoint with the key
  from the env var named by ``api_key_env`` (read at call time, never stored, logged or put in an
  exception or repr), then the access-safety post-filter (ADR-018). Every drop is counted by
  reason. The HTTP transport is injectable (tests never reach the network).

:func:`build_query` makes the query of one agent turn. Host code only: no swift, vllm, trl or
unsloth imports.
"""

from __future__ import annotations

import http.client
import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

from pydantic import ValidationError

from cx_voice.common.config import RetrieverConfig
from cx_voice.common.env import get_secret
from cx_voice.common.schemas import Conversation, RagChunk, chunk_id_fallback

BM25_K1 = 1.5
BM25_B = 0.75
MOP_ACCESS_MODE = "mop_public_only"

PRODUCT_NAMES: dict[str, str] = {
    "ssa": "Social Security",
    "va": "Veterans Affairs",
    "dmv": "DMV",
    "studentaid": "Federal Student Aid",
}
"""MultiDoc2Dial ``meta.domain`` -> readable product name."""

OSCAR_KNOWLEDGE_DOMAINS: dict[str, str] = {}
"""Product hint -> OSCAR ``knowledgeDomain`` filter. Empty for now: no filter is sent."""

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "product",
        "our",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
_TOKEN = re.compile(r"[a-z0-9]+")
_FIELD_ORDER = list(RagChunk.model_fields)


class RetrieverError(RuntimeError):
    """A retrieval call failed. Messages never contain the API key or a response body."""


class Retriever(Protocol):
    backend: str
    index_version: str
    index_name: str | None
    access_mode: str | None
    filled_fields: list[str]
    """Fields the backend returned in the most recent ``search``, including items later dropped."""
    drops: Counter[str]
    """Chunks dropped by the backend's own filter, by reason (all calls so far)."""

    def search(
        self, query: str, *, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RagChunk]: ...


# --- query ------------------------------------------------------------------------------------


def last_customer_message(conv: Conversation, turn_index: int) -> str | None:
    """Text of the nearest customer turn before ``turn_index`` (``None`` if there is none)."""
    for t in reversed(conv.turns[:turn_index]):
        if t.role == "customer" and t.text.strip():
            return t.text
    return None


def product_hint(conv: Conversation) -> str | None:
    """Readable product of a conversation (MultiDoc2Dial: from ``meta.domain``)."""
    domain = (conv.meta or {}).get("domain")
    return PRODUCT_NAMES.get(str(domain)) if domain else None


def build_query(conv: Conversation, turn_index: int, hint: str | None = None) -> str | None:
    """The retrieval query of agent turn ``turn_index``.

    The last customer message before the turn; with a hint, ``"<message> (product: <hint>)"``.
    ``None`` when no customer message precedes the turn (no retrieval).
    """
    msg = last_customer_message(conv, turn_index)
    if msg is None:
        return None
    return f"{msg} (product: {hint})" if hint else msg


# --- BM25 -------------------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN.findall(text.lower()) if w not in _STOPWORDS]


class Multidoc2DialRetriever:
    """BM25 over title + content of the section chunks; no url, no key, no network."""

    backend = "multidoc2dial"
    index_name: str | None = None
    access_mode: str | None = None

    def __init__(self, docs: Sequence[RagChunk], index_version: str) -> None:
        self.index_version = index_version
        self.filled_fields: list[str] = []
        self.drops: Counter[str] = Counter()
        self._docs = list(docs)
        self.chunk_ids = frozenset(d.id for d in self._docs)
        """Ids of every indexed chunk."""
        self._len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(self._docs):
            tf = Counter(tokenize(f"{d.title} {d.content}"))
            self._len.append(sum(tf.values()))
            for term, n in tf.items():
                self._postings.setdefault(term, []).append((i, n))
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0

    def _idf(self, n_term: int) -> float:
        n = len(self._docs)
        return math.log(1.0 + (n - n_term + 0.5) / (n_term + 0.5))

    def _scores(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            posting = self._postings.get(term, [])
            idf = self._idf(len(posting))
            for i, tf in posting:
                norm = 1.0 - BM25_B + BM25_B * self._len[i] / self._avg
                scores[i] = scores.get(i, 0.0) + idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * norm)
        return scores

    def search(
        self, query: str, *, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RagChunk]:
        domain = (filters or {}).get("knowledge_domain")
        ranked = [
            (-s, self._docs[i].id, i)
            for i, s in self._scores(query).items()
            if domain is None or self._docs[i].knowledge_domain == domain
        ]
        ranked.sort()
        out = [self._docs[i] for _, _, i in ranked[:top_k]]
        self.filled_fields = _filled(out)
        return out


# --- OSCAR rag --------------------------------------------------------------------------------

Transport = Callable[[str, Mapping[str, str], bytes, float], bytes]
"""``(url, headers, body, timeout_s) -> response bytes``."""

_OSCAR_FIELDS: dict[str, str] = {
    "documentId": "id",
    "docId": "doc_id",
    "chunkId": "chunk_index",
    "title": "title",
    "url": "url",
    "content": "content",
    "sourceSystem": "source_system",
    "knowledgeDomain": "knowledge_domain",
    "tags": "tags",
    "updatedAt": "last_updated",
    "ingestedAt": "ingested_at",
}


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: it would carry ``X-API-Key`` to the new location."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        raise RetrieverError(f"oscar_rag request failed: HTTP {code}")


def urllib_transport(url: str, headers: Mapping[str, str], body: bytes, timeout_s: float) -> bytes:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")  # noqa: S310
    opener = urllib.request.build_opener(_RefuseRedirect)
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            data: bytes = resp.read()
            return data
    except urllib.error.HTTPError as e:
        raise RetrieverError(f"oscar_rag request failed: HTTP {e.code}") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        raise RetrieverError(f"oscar_rag request failed: {type(e).__name__}") from None


def _filled(chunks: Sequence[RagChunk]) -> list[str]:
    """Fields set on at least one chunk, in ``RagChunk`` field order."""
    present = {f for c in chunks for f in _FIELD_ORDER if getattr(c, f) not in (None, "", [])}
    return [f for f in _FIELD_ORDER if f in present]


_MIN = datetime.min.replace(tzinfo=UTC)


def _ts(v: str | None) -> datetime:
    """UTC instant of an ISO timestamp (naive means UTC); unparseable or missing sorts oldest."""
    try:
        d = datetime.fromisoformat(v.replace(" ", "T", 1)) if v else _MIN
    except ValueError:
        return _MIN
    return d.astimezone(UTC) if d.tzinfo else d.replace(tzinfo=UTC)


def _iso_date(value: Any) -> str | None:
    """An ISO 8601 string from an ISO or RFC 1123 date (``YYYY-MM-DD HH:MM:SS`` gets a ``T``).

    ``None`` when it is empty or cannot be parsed (the caller counts the latter as ``bad_date``).
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        datetime.fromisoformat(text.replace(" ", "T", 1))
        return text.replace(" ", "T", 1)
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(text).isoformat()
    except (TypeError, ValueError, IndexError):
        return None


def _present_keys(item: Mapping[str, Any]) -> set[str]:
    """``RagChunk`` fields the response item actually carries (a non-null, non-empty value)."""
    return {
        _OSCAR_FIELDS[k]
        for k, v in item.items()
        if k in _OSCAR_FIELDS and v is not None and v != "" and v != []
    }


class OscarRagRetriever:
    """The OSCAR rag service (``/search/mop``) with the access-safety post-filter."""

    backend = "oscar_rag"
    index_name: str | None = None

    def __init__(
        self,
        cfg: RetrieverConfig,
        *,
        transport: Transport | None = None,
        index_version: str = "unknown",
    ) -> None:
        if cfg.url is None:
            raise RetrieverError("oscar_rag needs retriever.url")
        self._cfg = cfg
        self._url = cfg.url
        self._transport = transport or urllib_transport
        self.index_version = index_version
        self.access_mode: str | None = (
            MOP_ACCESS_MODE if cfg.url.rstrip("/").endswith("/search/mop") else None
        )
        self.filled_fields: list[str] = []
        self.drops: Counter[str] = Counter()

    def __repr__(self) -> str:
        return f"OscarRagRetriever(url={self._url!r}, api_key_env={self._cfg.api_key_env!r})"

    def _headers(self) -> dict[str, str]:
        key = get_secret(self._cfg.api_key_env)
        if key is None:
            raise RetrieverError(f"{self._cfg.api_key_env} is not set (env or repo .env)")
        return {"X-API-Key": key.get_secret_value(), "Content-Type": "application/json"}

    def _post(self, body: dict[str, Any]) -> Any:
        raw = self._transport(
            self._url, self._headers(), json.dumps(body).encode("utf-8"), self._cfg.timeout_s
        )
        try:
            return json.loads(raw)
        except ValueError:
            raise RetrieverError("oscar_rag returned a non-JSON response") from None

    def _date(self, item: Mapping[str, Any], key: str) -> str | None:
        raw = item.get(key)
        out = _iso_date(raw)
        if out is None and raw not in (None, ""):
            self.drops["bad_date"] += 1
        return out

    def _chunk(self, item: Mapping[str, Any]) -> RagChunk | None:
        """The chunk of one response item; ``None`` (counted) when it is empty or malformed."""
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            self.drops["empty_content"] += 1
            return None
        title = str(item.get("title") or "")
        url = item.get("url") or None
        tags = item.get("tags")
        doc_id = item.get("docId")
        try:
            chunk_id = item.get("documentId") or chunk_id_fallback(url, title, content)
            return RagChunk(
                id=str(chunk_id),
                doc_id=str(doc_id) if doc_id not in (None, "") else None,
                chunk_index=item.get("chunkId") or 0,
                title=title,
                url=url,
                content=content,
                source_system=item.get("sourceSystem") or None,
                knowledge_domain=item.get("knowledgeDomain") or None,
                tags=[str(t) for t in tags] if isinstance(tags, list) and tags else None,
                last_updated=self._date(item, "updatedAt"),
                ingested_at=self._date(item, "ingestedAt"),
            )
        except (ValidationError, TypeError, ValueError):
            self.drops["malformed_item"] += 1
            return None

    def _deny_reason(self, c: RagChunk) -> str | None:
        """Why the chunk is not allowed, or ``None``. Tags match case-insensitively (casefold)."""
        cfg = self._cfg
        deny_sources = {x.casefold() for x in cfg.deny_source_systems}
        if c.source_system is not None and c.source_system.casefold() in deny_sources:
            return "deny_source_system"
        if not c.tags:
            return "missing_tags" if cfg.require_tags else None
        deny = {t.casefold() for t in cfg.deny_tags}
        allow = {t.casefold() for t in cfg.allow_tags}
        prefixes = tuple(p.casefold() for p in cfg.deny_tag_prefixes)
        tags = [t.casefold() for t in c.tags]
        if any(t in deny for t in tags):
            return "deny_tag"
        if any(t not in allow and t.startswith(prefixes) for t in tags):
            return "deny_tag_prefix"
        return None

    def _dedupe(self, chunks: list[RagChunk]) -> list[RagChunk]:
        """Drop stale versions, then repeated ids.

        Within each ``doc_id`` only chunks whose ``ingested_at`` equals the newest one of that doc
        are kept (an article must not mix old and new chunks); a chunk without ``ingested_at`` is
        kept. Then the first chunk of each ``id`` wins.
        """
        newest: dict[str, datetime] = {}
        for c in chunks:
            if c.doc_id is not None and c.ingested_at:
                newest[c.doc_id] = max(newest.get(c.doc_id, _MIN), _ts(c.ingested_at))
        out: list[RagChunk] = []
        seen: set[str] = set()
        for c in chunks:
            if c.doc_id in newest and c.ingested_at and _ts(c.ingested_at) != newest[c.doc_id]:
                self.drops["stale_version"] += 1
            elif c.id in seen:
                self.drops["duplicate_id"] += 1
            else:
                seen.add(c.id)
                out.append(c)
        return out

    def search(
        self, query: str, *, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RagChunk]:
        body: dict[str, Any] = {"query": query, "top_k": top_k}
        domain = (filters or {}).get("knowledgeDomain")
        if domain:
            body["knowledgeDomain"] = domain
        data = self._post(body)
        items = data.get("results") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise RetrieverError("oscar_rag response has no 'results' list")
        present: set[str] = set()
        kept: list[RagChunk] = []
        for item in items:
            if not isinstance(item, dict):
                self.drops["malformed_item"] += 1
                continue
            present |= _present_keys(item)
            chunk = self._chunk(item)
            if chunk is None:
                continue
            reason = self._deny_reason(chunk)
            if reason:
                self.drops[reason] += 1
            else:
                kept.append(chunk)
        self.filled_fields = [f for f in _FIELD_ORDER if f in present]
        return self._dedupe(kept)


# --- factory ----------------------------------------------------------------------------------


def make_retriever(
    cfg: RetrieverConfig,
    docs: Sequence[RagChunk] | None,
    *,
    index_version: str = "unknown",
    transport: Transport | None = None,
) -> Retriever:
    """The retriever of ``cfg.backend`` (config only decides). ``docs`` feed ``multidoc2dial``."""
    if cfg.backend == "multidoc2dial":
        if not docs:
            raise RetrieverError("backend 'multidoc2dial' needs the MultiDoc2Dial section chunks")
        return Multidoc2DialRetriever(docs, index_version)
    return OscarRagRetriever(cfg, transport=transport, index_version=index_version)

"""Serving output filter (task 5.3, ADR-020, design note ``docs/design/serving-output-filter.md``).

The last step before a reply reaches a customer or a UAT reviewer, after
:func:`cx_voice.common.links.render_links` on the grounded path. A pure, deterministic function:
:func:`filter_reply` removes phone numbers, email addresses and URLs the model was **not given**
(the :class:`Grounding`: system prompt, every conversation turn, retrieved chunks) and replaces a
sentence that asks for a password, PIN, one-time code or security answer with a safe verification
ask. It composes the detectors that already gate the model (``brand_claims``, ``secret_ask``,
``common.schemas.url_spans``), so eval, training filters and serving share one definition.

Rules, in order: ``secret_ask`` (sentence replaced by :data:`VERIFY_TEMPLATE`, once),
``channel_move`` (a sentence the G2 detector flags, "DM us", replaced by :data:`CHANNEL_TEMPLATE`,
once; owner decision 2026-12-18), ``phone`` and
``email`` (the sentence is dropped), ``url`` (the token is removed with the lead-in tidy of
``render_links``), ``fallback`` (an empty result becomes :data:`FALLBACK_TEMPLATE`),
``think_tag`` (from ``of-3``: the exact ms-swift prefix, an empty think block, is stripped first;
a think tag left in the text was generated, so the reply becomes the fallback). A clean reply
is returned byte for byte. Nothing here logs; the caller records counts, never text. Standard
library plus ``cx_voice.common`` and ``cx_voice.eval`` detectors only: no numpy, presidio, swift,
vllm, trl or unsloth.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from cx_voice.common.links import remove_span
from cx_voice.common.schemas import URL_RE, RagChunk, token_bounds, url_spans
from cx_voice.common.think import has_think_tag, strip_non_thinking_prefix
from cx_voice.eval.brand_claims import (
    DetailSpan,
    channel_move,
    channel_move_spans,
    email_spans,
    invented_spans,
    url_invented,
)
from cx_voice.eval.secret_ask import (
    KINDS,
    SecretKind,
    secret_ask,
    secret_ask_spans,
    sentence_ranges,
)

MIN_CERTIFIED_FILTER_VERSION: Final = "of-7"
"""The oldest ``FILTER_VERSION`` whose ``filter_reply`` output still equals the current one: the
gate (``cxv gate run``) accepts a brand-swap report certified by this version or a newer one.
Any bump that changes ``filter_reply`` output must raise it to the new version."""

FILTER_VERSION: Final = "of-8"  # of-8 (task 1.6): offers_secret precision (data build only)
# of-7 (task 1.6 follow-up 3): account-noun precision
# of-6 (task 1.6 follow-up 2): work email, account-tied files
# of-5 (task 1.6 follow-up): modal paste/post asks, list turns
# of-4 (task 1.6, v3j): the widened secret_ask detector
"""Bump on any rule or template change; recorded on every run and trace."""
MIN_CERTIFIED_FILTER_VERSION: Final = "of-7"
"""Oldest filter a gate certification may name; publish and serve refuse below it (ADR-020)."""
FilterRule = Literal["secret_ask", "channel_move", "url", "phone", "email", "fallback", "think_tag"]
RULES: Final[tuple[FilterRule, ...]] = (
    "secret_ask",
    "channel_move",
    "url",
    "phone",
    "email",
    "fallback",
    "think_tag",
)

VERIFY_TEMPLATE: Final = (
    "To verify your account, please share your name, your company email address "
    "and your account or licence ID."
)
CHANNEL_TEMPLATE: Final = (
    "You can reply here with the details, or open a ticket with our support team."
)
FALLBACK_TEMPLATE: Final = (
    "Let me look into this for you. Could you share a few more details about the issue?"
)
_MAX_PASSES: Final = 3
_MAX_ROUNDS: Final = 4


def _content_text(content: Any) -> str:
    """Text of a chat message ``content``: a string, or a list of ``{"text": ...}`` parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        return "\n".join(
            str(part["text"]) for part in content if isinstance(part, Mapping) and "text" in part
        )
    return ""


@dataclass(frozen=True)
class Grounding:
    """Everything the model was shown for this reply."""

    messages: Sequence[Mapping[str, Any]]
    """The request's chat messages, system included, customer turns included, earlier assistant
    turns as delivered (filtered)."""
    chunks: Sequence[RagChunk] = ()
    """The request's ``rag_context``; chunk urls are not in the prompt text, so they are added."""

    @property
    def text(self) -> str:
        """System and every message, then each chunk's title, content and url."""
        parts = [_content_text(m.get("content", "")) for m in self.messages]
        for chunk in self.chunks:
            parts += [chunk.title, chunk.content, chunk.url or ""]
        return "\n".join(p for p in parts if p)


@dataclass(frozen=True)
class FilterResult:
    """What the customer sees, and what was done to get it (counts and kinds, never text)."""

    text: str
    changed: bool
    counts: Mapping[FilterRule, int]
    secret_kinds: tuple[SecretKind, ...] = ()
    version: str = FILTER_VERSION

    def metrics(self, prefix: str = "filter.") -> dict[str, float]:
        """MLflow-legal numeric keys: ``changed``, ``<rule>.count``, ``secret_kind.<kind>``."""
        out: dict[str, float] = {f"{prefix}changed": float(self.changed)}
        out.update({f"{prefix}{rule}.count": float(self.counts.get(rule, 0)) for rule in RULES})
        out.update({f"{prefix}secret_kind.{k}": 1.0 for k in self.secret_kinds})
        return out


def _cut(text: str, start: int, end: int) -> str:
    """``text`` without ``text[start:end]`` and the space around the hole (a line left empty
    goes with its line break)."""
    while end < len(text) and text[end] in " \t":
        end += 1
    head, tail = text[:start], text[end:]
    if tail == "" or tail[0] == "\n":
        head = head.rstrip(" \t")
        if (head == "" or head.endswith("\n")) and tail.startswith("\n"):
            tail = tail[1:]
    return head + tail


def _replace_secret_asks(text: str) -> tuple[str, int, set[SecretKind]]:
    """Step 1: each asking sentence goes, the first one becomes the verification template."""
    count, kinds = 0, set[SecretKind]()
    for _ in range(_MAX_PASSES):
        spans = secret_ask_spans(text)
        if not spans:
            return text, count, kinds
        count += len(spans)
        for i, span in reversed(list(enumerate(spans))):
            kinds.update(span.kinds)
            if i == 0 and VERIFY_TEMPLATE not in text:
                text = text[: span.start] + VERIFY_TEMPLATE + text[span.end :]
            else:
                text = _cut(text, span.start, span.end)
    if secret_ask(text):  # unreachable in practice: never send what the detector still flags
        return VERIFY_TEMPLATE, count, kinds
    return text, count, kinds


def _replace_channel_moves(text: str) -> tuple[str, int]:
    """Step 1b: each sentence with a channel move goes, the first becomes the channel template."""
    count = 0
    for _ in range(_MAX_PASSES):
        hits = channel_move_spans(text)
        drop = [
            (s, e)
            for s, e in sentence_ranges(text)
            if any(s <= a < e or s < b <= e for a, b in hits)
        ]
        if not drop:
            return text, count
        count += len(drop)
        for i, (s, e) in reversed(list(enumerate(drop))):
            if i == 0 and CHANNEL_TEMPLATE not in text:
                text = text[:s] + CHANNEL_TEMPLATE + text[e:]
            else:
                text = _cut(text, s, e)
    return text, count


def _ungrounded_emails(text: str, given: str) -> list[DetailSpan]:
    known = {d.lower() for d in _email_strings(given)}
    return [d for d in email_spans(text) if text[d.start : d.end].lower() not in known]


def _email_strings(text: str) -> list[str]:
    return [text[d.start : d.end] for d in email_spans(text)]


def _drop_contact_sentences(text: str, given: str) -> tuple[str, int, int]:
    """Step 2: a sentence with an ungrounded phone or email is dropped."""
    phones = invented_spans(text, given, ("phone",))
    emails = _ungrounded_emails(text, given)
    hits = phones + emails
    if not hits:
        return text, 0, 0
    drop = [
        (s, e)
        for s, e in sentence_ranges(text)
        if any(s <= d.start < e or s < d.end <= e for d in hits)
    ]
    for s, e in reversed(drop):
        text = _cut(text, s, e)
    return text, len(phones), len(emails)


def _overlaps(start: int, end: int, spans: Sequence[DetailSpan]) -> bool:
    return any(start < d.end and d.start < end for d in spans)


def _next_ungrounded_url(text: str, given: str) -> tuple[int, int] | None:
    """The first URL token of ``text`` the grounding does not give, ``(start, end)``."""
    tokens = url_spans(text)
    emails = email_spans(text)  # a grounded address: its domain is not a URL to remove
    cands = [token_bounds(text, d.start, d.end) for d in invented_spans(text, given, ("url",))]
    grounded = [
        given[(m.start() if (m := URL_RE.search(given, s, e)) else s) : e]
        for s, e in url_spans(given)
    ]
    for s, e in tokens:
        if _overlaps(s, e, emails):
            continue
        m = URL_RE.search(text, s, e)
        if url_invented(text[m.start() if m else s : e], given, grounded):
            cands.append((s, e))
    cands = [c for c in cands if c[1] > c[0]]
    return min(cands) if cands else None


def _remove_urls(text: str, given: str) -> tuple[str, int]:
    """Step 3: each ungrounded URL token goes, its lead-in tidied like ``render_links``."""
    count = 0
    while (span := _next_ungrounded_url(text, given)) is not None:
        new = remove_span(text, *span)
        if len(new) >= len(text):  # never loop
            new = text[: span[0]] + text[span[1] :]
        text, count = new, count + 1
    return text, count


def _tidy(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _residual(text: str, given: str) -> bool:
    """True when ``text`` still holds an ungrounded phone, email or URL."""
    return bool(
        invented_spans(text, given, ("phone",))
        or _ungrounded_emails(text, given)
        or _next_ungrounded_url(text, given) is not None
    )


def _pass(text: str, given: str, counts: dict[FilterRule, int], kinds: set[SecretKind]) -> str:
    """One round of steps 1-3; the counts and kinds are updated in place."""
    text, n_ask, found = _replace_secret_asks(text)
    text, n_move = _replace_channel_moves(text)
    text, n_phone, n_email = _drop_contact_sentences(text, given)
    text, n_url = _remove_urls(text, given)
    kinds |= found
    found_counts: tuple[tuple[FilterRule, int], ...] = (
        ("secret_ask", n_ask),
        ("channel_move", n_move),
        ("phone", n_phone),
        ("email", n_email),
        ("url", n_url),
    )
    for rule, n in found_counts:
        counts[rule] += n
    return text


def filter_reply(reply: str, grounding: Grounding) -> FilterResult:
    """The reply the customer sees (module docstring). Pure, idempotent, never empty.

    Steps 1-3 repeat until the text stops changing (a removed URL can join a phone number, a
    removed URL can turn a "type it on the login page" into a plain ask). A final guard sends the
    verification template or the fallback if the detectors still fire."""
    given = grounding.text
    counts: dict[FilterRule, int] = dict.fromkeys(RULES, 0)
    kinds: set[SecretKind] = set()
    text = strip_non_thinking_prefix(reply)  # ms-swift's echo, exact prefix only
    if has_think_tag(text):  # generated reasoning: drop the whole reply before any rule edits it
        counts["think_tag"] = 1
        return FilterResult(text=FALLBACK_TEMPLATE, changed=True, counts=counts, secret_kinds=())
    for _ in range(_MAX_ROUNDS):
        new = _pass(text, given, counts, kinds)
        if new == text:
            break
        text = new
    changed = text != reply  # the stripped prefix counts: the customer sees other text
    if changed:
        text = _tidy(text)
    if secret_ask(text):
        text, counts["secret_ask"], changed = VERIFY_TEMPLATE, counts["secret_ask"] + 1, True
    elif channel_move(text):
        text, counts["channel_move"], changed = CHANNEL_TEMPLATE, counts["channel_move"] + 1, True
    elif _residual(text, given):
        text, counts["fallback"], changed = FALLBACK_TEMPLATE, 1, True
    if not text.strip():
        text, counts["fallback"], changed = FALLBACK_TEMPLATE, 1, True
    return FilterResult(
        text=text if changed else reply,
        changed=changed,
        counts=counts,
        secret_kinds=tuple(k for k in KINDS if k in kinds),
    )


__all__ = [
    "CHANNEL_TEMPLATE",
    "FALLBACK_TEMPLATE",
    "FILTER_VERSION",
    "MIN_CERTIFIED_FILTER_VERSION",
    "RULES",
    "VERIFY_TEMPLATE",
    "FilterResult",
    "FilterRule",
    "Grounding",
    "filter_reply",
]

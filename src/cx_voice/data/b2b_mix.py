"""The ``b2b_tech`` voice mix: keep the training rows that fit B2B technical support (task 1.6).

Owner decision 2026-12-22: a small, clean set for B2B technical and customer support beats a big
noisy one. ``mix.voice_profile: b2b_tech`` turns it on (spec 3.4). It only selects rows of the train
split, it never edits one, and ``sft/test`` and eval are untouched.

Rules, first hit wins (:func:`drop_reason`):

* ``b2b_domain``: a conversation outside the topic. ABCD keeps the login, site-fault, billing and
  account-change subflows (:data:`ABCD_SUBFLOWS`); Twitter keeps software, cloud and hosting
  brands (:data:`TWITTER_BRANDS`); Ubuntu is all technical. Also applied to OPSD prompts.
* ``b2b_low_score``: under :data:`MIN_SCORE`, above the build's ``score.min_score``.
* ``b2b_retail_words``: shop vocabulary in the reply of a kept ABCD subflow, or a garment
  anywhere in its dialogue.
* ``b2b_password``: the reply states a password.
* ``b2b_damaged``: text the pipeline or the channel broke: place-name surrogates (redaction turned
  ``/dev/hda`` into "Lake Jasonberg"), HTML entities, a link stripped after "here:", "1/2" parts.
* ``b2b_chat_slang``: IRC slang and leading ``;`` / ``:`` in Ubuntu replies.

Then :func:`cap_rows` limits repetition: at most :data:`MAX_SAME_REPLY` rows per reply (digits
and punctuation ignored, best score first), and identity asks, closings and holding replies of ABCD
to a share of its other rows (:data:`LOW_VALUE_SHARE`), since most of the raw rows are those.
Host code: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

from cx_voice.common.schemas import SFTRow

LowValue = Literal["identity", "closing", "hold"]

ABCD_FLOWS: Final = frozenset({"account_access"})
"""ABCD flows kept whole."""
ABCD_SUBFLOWS: Final = frozenset(
    {
        *("slow_speed", "credit_card"),  # troubleshoot_site; its cart and search ones are shopping
        *("status_due_amount", "status_due_date", "status_questions"),  # subscription_inquiry
        *("manage_dispute_bill", "manage_pay_bill", "manage_extension"),
        *("status_service_added", "status_service_removed"),  # manage_account
    }
)
"""ABCD subflows kept: site faults, subscription billing and service changes."""
TWITTER_BRANDS: Final = frozenset(
    {
        *("AzureSupport", "AWSSupport", "asksalesforce", "MicrosoftHelps", "OfficeSupport"),
        *("DropboxSupport", "AdobeCare", "GoDaddyHelp", "mediatemplehelp", "NortonSupport"),
        *("HPSupport", "DellCares", "AskSeagate"),
    }
)
MIN_SCORE: Final[Mapping[str, float]] = {"abcd": 0.7, "ubuntu": 0.7, "twitter": 0.7}
MAX_SAME_REPLY: Final = 2
LOW_VALUE_SHARE: Final[Mapping[LowValue, float]] = {"identity": 0.10, "closing": 0.10, "hold": 0.05}

_RETAIL = re.compile(
    r"\b(?:jeans?|shirts?|jackets?|boots?|shoes?|dress|sweater|refund\w*|returns?|promo\w*|coupon"
    r"|shipping|shipp?ed|deliver\w*|package|parcel|store|membership|gold|silver|bronze)\b",
    re.I,
)
_GARMENT = re.compile(
    r"\b(?:jeans?|shirts?|jackets?|boots?|shoes?|dress(?:es)?|sweaters?|handbags?|pants|coats?"
    r"|clothes|clothing|calvin klein|tommy hilfiger|michael kors|prada)\b",
    re.I,
)
_PASSWORD = re.compile(r"\bpassword\b[^?]{0,20}?[\s:]\w*(?:[a-z]\d|\d[a-z])\w*", re.I)
"""A token that mixes letters and digits soon after "password"."""
_PLACE = re.compile(
    r"\b(?:Lake|Port|North|South|East|West|New) [A-Z][a-z]+\b"
    r"|[/=][A-Z][a-z]+ [A-Z][a-z]+"  # a surrogate name inside a path or an option
    r"|\b(?!Norton\b)[A-Z][a-z]+(?:ville|mouth|berg|chester|shire|borough|view|haven|bury|burgh|town|stad|ton"
    r"|land|furt|fort|side)\b"
)
_DEBRIS = re.compile(r"&(?:amp|lt|gt|quot);|\bhere:\s*(?:\.|$|\n)|\b[1-3]/[2-4]\b(?!/)", re.I)
_IRC = re.compile(
    r"\b(?:lol|lmao|rofl|wtf|stfu|noob|rtfm|damn|crap|shit|fuck\w*|hell|sucks?|dude|heh|haha)\b"
    r"|^\W*[;:]",
    re.I,
)
_IDENTITY = re.compile(
    r"\b(?:full name|your name|account (?:id|number)|order (?:id|number|#)|user ?name"
    r"|e-?mail(?: address)?|zip|phone number|who (?:am i|i am) speaking|id number)\b",
    re.I,
)
_CLOSING = re.compile(
    r"anything else|\bany(?:thing)? (?:more|other)\b|have a (?:great|good|nice|wonderful|lovely)"
    r"|you'?re welcome|your welcome|good ?bye|take care|\bglad (?:i|we|to|that)\b|happy to have"
    r"|no problem|\benjoy\b|\bthank(?:s| you) for (?:shopping|contacting|choosing"
    r"|calling|being|your)\b"
    r"|\byou too\b|\bpleasure\b|\bhappy to help\b|\bwelcome\b|\bthat be all\b",
    re.I,
)
_ASK = re.compile(
    r"\?|\b(?:may|can|could) i\b|\bplease\b"
    r"|\b(?:i(?:'ll| will)?|we(?:'ll| will)?) (?:just |also |now |still )*need\b"
    r"|\bprovide\b|\bwhat(?:'s| is)\b|\bgive me\b",
    re.I,
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
CLOSING_SPARE_WORDS: Final = 4
"""A closing with at least this many words in its other sentences also says something."""
_HOLD = re.compile(
    r"one moment|one sec|just a (?:moment|minute|sec)|give me a|let me (?:check|look|see|pull|find)"
    r"|hold on|bear with|\bi(?:'ll| will| can| am going to|'m going to) (?:check|look|pull|help)",
    re.I,
)


def in_domain(source: str, meta: Mapping[str, Any] | None) -> bool:
    """The conversation's topic fits B2B technical support (unknown topic: no)."""
    m = meta or {}
    if source == "abcd":
        return m.get("flow") in ABCD_FLOWS or m.get("subflow") in ABCD_SUBFLOWS
    if source == "twitter":
        return m.get("company") in TWITTER_BRANDS
    return True


def drop_reason(row: SFTRow) -> str | None:
    """Why an in-domain SFT row does not make the mix (``None``: it does)."""
    text = row.messages[-1].content
    if _PASSWORD.search(text):
        return "b2b_password"
    if row.score is not None and row.score < MIN_SCORE.get(row.source, 0.0):
        return "b2b_low_score"
    if row.source == "abcd" and (
        _RETAIL.search(text)
        or any(_GARMENT.search(m.content) for m in row.messages if m.role != "system")
    ):
        return "b2b_retail_words"
    if _PLACE.search(text) or _DEBRIS.search(text):
        return "b2b_damaged"
    if row.source == "ubuntu" and _IRC.search(text):
        return "b2b_chat_slang"
    return None


def low_value_kind(text: str) -> LowValue | None:
    """A short identity ask, closing or holding reply (``None``: a reply with substance).

    "I sent the code to your email address" is no ask, and "I removed that charge. Anything else?"
    is no mere closing."""
    words = len(text.split())
    if words < 40 and any(_IDENTITY.search(s) and _ASK.search(s) for s in _SENTENCE.split(text)):
        return "identity"
    if words < 25 and _CLOSING.search(text):
        rest = [s for s in _SENTENCE.split(text) if not _CLOSING.search(s)]
        if sum(len(s.split()) for s in rest) < CLOSING_SPARE_WORDS:
            return "closing"
    if words < 22 and _HOLD.search(text):
        return "hold"
    return None


def _same(text: str) -> str:
    return re.sub(r"\W+", " ", re.sub(r"\d+", "0", text.lower())).strip()


def cap_rows(rows: Sequence[SFTRow], seed: int) -> tuple[list[SFTRow], Counter[str]]:
    """``rows`` (input order) without repeated and surplus low-value replies, and the drops.

    Both caps are deterministic: best score first, ties and the low-value draw by
    ``sha256("<seed>:b2b_mix:<row id>")``.
    """

    def rank(r: SFTRow) -> str:
        return hashlib.sha256(f"{seed}:b2b_mix:{r.id}".encode()).hexdigest()

    dropped: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    unique: list[SFTRow] = []
    for r in sorted(rows, key=lambda r: (-(r.score or 0.0), rank(r))):
        key = _same(r.messages[-1].content)
        seen[key] += 1
        if seen[key] > MAX_SAME_REPLY:
            dropped[f"b2b_repeated_reply.{r.source}"] += 1
        else:
            unique.append(r)
    keep: set[str] = set()
    low: dict[LowValue, list[SFTRow]] = {}
    substance = 0
    for r in unique:
        kind = low_value_kind(r.messages[-1].content) if r.source == "abcd" else None
        if kind is None:
            keep.add(r.id)
            substance += r.source == "abcd"
        else:
            low.setdefault(kind, []).append(r)
    for kind, group in low.items():
        group.sort(key=rank)
        limit = round(LOW_VALUE_SHARE[kind] * substance)
        keep.update(r.id for r in group[:limit])
        dropped[f"b2b_low_value.{kind}"] += max(0, len(group) - limit)
    return [r for r in rows if r.id in keep], +dropped

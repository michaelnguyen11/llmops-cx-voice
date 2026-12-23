"""PII redaction with realistic surrogates over ``Conversation`` rows (task 1.3, FR-D3).

Detected spans are replaced by Faker surrogates (a plausible name, email, phone ...), not by
``[REDACTED]`` tokens, so the model keeps seeing natural text. Properties:

* Two passes per conversation. Pass 1 detects spans in every string (turn texts and string values
  in ``action`` arguments) and collects the original values. Pass 2 replaces each string's own
  spans plus a case-insensitive, word-bounded, longest-first literal match of every collected
  original, so a value found in one string is also replaced where the detector missed it (tool
  text, action args). A final regex sweep catches leftovers (emails, handles, phone-like groups,
  digit runs of 6+, SSN shapes, zip codes, dates of birth) and counts them as sweep hits.
* Consistent: the same original value maps to the same surrogate across the conversation (names
  are mapped token by token, so ``"Anna"`` matches the first token of ``"Anna Lee"``).
* Deterministic: a surrogate is a pure function of ``(seed, conversation_id, entity type, value)``
  (SHA-256 seeds the generator), independent of order. A surrogate never equals any original of
  the conversation, so two real values cannot merge.
* Obviously fake: test card numbers, 9xx SSNs (never issued), 555-01xx phones, ``example.*``
  emails, private IPs.
* Agent self-introductions ("this is Sarah from ...") map to ``AGENT_PERSONA_NAME``, never to a
  new human name (hard rule: the model never claims to be human; ADR-014).
* Sources in ``TECHNICAL_SOURCES`` (software support tickets) use :func:`technical_spans` instead:
  the general detectors read product names, log lines and ticket keys as PII there.
* Counts only: originals are never logged, stored or put in the report.

Detection is an :class:`Analyzer` (a callable returning :class:`Span` s). The default is Presidio
with spaCy ``en_core_web_lg`` (:func:`presidio_analyzer`, imported lazily). Regexes in
:func:`regex_spans` run on top of any analyzer. Overlaps are resolved by score, then length.

Known gaps (docs/runbooks/data-redaction.md): NER misses lowercase or unusual names and many
foreign addresses; countries and regions are replaced like cities; the English model is applied
to every language; the 6+ digit sweep also hits long numbers that are not ids.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import ipaddress
import logging
import math
import multiprocessing
import os
import random
import re
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any, Protocol

from cx_voice.common.config import RedactConfig
from cx_voice.common.schemas import Conversation, Turn

if TYPE_CHECKING:
    from faker import Faker

log = logging.getLogger(__name__)

AGENT_PERSONA_NAME = "Ozzy"
"""Name an agent's self-introduction is mapped to (the product persona; ADR-014)."""

# Presidio entity names (IBAN_CODE is Presidio's name for IBAN) plus our regex entities.
PERSON = "PERSON"
EMAIL = "EMAIL_ADDRESS"
PHONE = "PHONE_NUMBER"
CREDIT_CARD = "CREDIT_CARD"
IBAN = "IBAN_CODE"
IP = "IP_ADDRESS"
LOCATION = "LOCATION"
URL = "URL"
SSN = "US_SSN"
ORDER_ID = "ORDER_ID"
ADDRESS = "STREET_ADDRESS"
ZIP = "ZIP_CODE"
DOB = "DATE_OF_BIRTH"
USERNAME = "USERNAME"
HANDLE = "HANDLE"
NUMBER = "NUMBER"
SECRET = "SECRET"

PRESIDIO_ENTITIES = [PERSON, EMAIL, PHONE, CREDIT_CARD, IBAN, IP, LOCATION, URL, SSN]


@dataclass(frozen=True)
class Span:
    """A detected entity: ``text[start:end]`` is of type ``entity``."""

    entity: str
    start: int
    end: int
    score: float = 0.85


class Analyzer(Protocol):
    """Finds PII spans in text. Real one: :func:`presidio_analyzer`; tests pass a fake."""

    def __call__(self, text: str) -> list[Span]: ...


@dataclass
class RedactReport:
    """Counts for one redaction run. Never holds original values (only types and counts)."""

    seen: int = 0
    touched: int = 0
    agent_self_name: int = 0
    """Spans replaced by the persona name (agent self-introductions and later mentions)."""
    entities: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(source, entity type)`` to number of replaced spans."""
    sweep: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(source, entity type)`` to hits of the final sweep (what pass 2 missed)."""

    def merge(self, other: RedactReport) -> None:
        """Add the counters of ``other`` (a worker's report) to this one."""
        self.seen += other.seen
        self.touched += other.touched
        self.agent_self_name += other.agent_self_name
        self.entities.update(other.entities)
        self.sweep.update(other.sweep)

    @staticmethod
    def _by_entity(c: Counter[tuple[str, str]]) -> Counter[str]:
        out: Counter[str] = Counter()
        for (_, ent), n in c.items():
            out[ent] += n
        return out

    def by_entity(self) -> Counter[str]:
        return self._by_entity(self.entities)

    def as_metrics(self) -> dict[str, float]:
        """Flat ``redact.*`` metrics for MLflow: per entity, per source and sweep hits."""
        out: dict[str, float] = {
            "redact.seen": self.seen,
            "redact.touched": self.touched,
            "redact.agent_self_name": self.agent_self_name,
        }
        out.update({f"redact.entities.{e}": n for e, n in sorted(self.by_entity().items())})
        out.update({f"redact.by_source.{s}.{e}": n for (s, e), n in sorted(self.entities.items())})
        out.update({f"redact.sweep.{e}": n for e, n in sorted(self._by_entity(self.sweep).items())})
        out["redact.sweep.total"] = sum(self.sweep.values())
        return out


# --- detection -------------------------------------------------------------------------------

_ID_WORDS = (
    r"(?:order|account|acct|ticket|case|reference|ref|confirmation|invoice|tracking|booking|"
    r"cust(?:omer)?|member|policy|claim)"
)
_FILL = r"(?:\s+(?:is|was|are|ending in|ends in|ending|of))*\s*[:#=]?\s*"
# keyword, optional "number/no/id/#", filler ("is", "ending in", ":"), then the id (group "id").
_KEYWORD_ID = re.compile(
    rf"\b{_ID_WORDS}s?\b(?:\s+(?:number|num|no\.?|id|#))?{_FILL}"
    r"(?P<id>(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{3,})",
    re.IGNORECASE,
)
_HASH_ID = re.compile(r"(?<![\w&])#(?P<id>\d{5,})\b")
_PREFIXED_ID = re.compile(r"\b(?P<id>[A-Z]{2,5}-?\d{5,})\b")
_USERNAME = re.compile(
    rf"\b(?:user\s?name|user\s?id|login|log-in|screen\s?name|handle)\b{_FILL}"
    r"(?P<id>@?(?=[\w.@-]*[\d_.@])[A-Za-z0-9][\w.@-]{2,})",
    re.IGNORECASE,
)
_ZIP_KEYWORD = re.compile(
    rf"\b(?:zip(?:\s*code)?|postal\s*code|postcode)\b{_FILL}(?P<id>\d{{5}}(?:-\d{{4}})?)\b",
    re.IGNORECASE,
)
_ZIP_STATE = re.compile(r"\b[A-Z]{2},?\s+(?P<id>\d{5}(?:-\d{4})?)\b")
_DATE = (
    r"(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2}"
    r"|[A-Za-z]{3,9}\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4}"
    r"|\d{1,2}(?:st|nd|rd|th)? [A-Za-z]{3,9},? \d{4})"
)
_DOB = re.compile(
    rf"\b(?:dob|d\.o\.b\.?|date of birth|birth\s?date|birthday|born(?: on)?)\b{_FILL}"
    rf"(?P<id>{_DATE})",
    re.IGNORECASE,
)
_SSN_SHAPE = re.compile(r"(?<![\w-])\d{3}[ -]\d{2}[ -]\d{4}(?![\w-])")
_EMAIL_RX = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# "jane_doe(at)gmail(dot)com", "jane[at]gmail.com"
_AT = r"\s?[(\[{]\s?at\s?[)\]}]\s?"
_DOT = r"(?:\s?[(\[{]\s?dot\s?[)\]}]\s?|\.)"
_EMAIL_OBFUSCATED = re.compile(rf"(?<![\w.+-])[\w.+-]+{_AT}[\w-]+(?:{_DOT}[\w-]+)+", re.IGNORECASE)
_HANDLE_RX = re.compile(r"(?<![\w+\-.@])@[A-Za-z_]\w{0,49}")
_STREET_SUFFIX = (
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)"
)
_ADDRESS = re.compile(
    rf"\b\d{{1,5}}\s+(?:[A-Z][a-z]+\s+){{1,3}}{_STREET_SUFFIX}\b\.?"
    r"(?:,?\s+(?:Apt|Suite|Unit|#)\s*\w+)?"
)
_STREET_LOWER = (
    r"(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|court|circle|highway|hwy)"
)
_STATES = (
    "AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|"
    "NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
)
# Lowercase street ("2481 kennedy st monterey, wa 97444"), optionally with "city, ST zip".
_ADDRESS_LOWER = re.compile(
    rf"\b\d{{1,5}}\s+(?:[a-z]+\s+){{1,3}}{_STREET_LOWER}\b\.?"
    rf"(?:,?\s+[a-z]+(?:\s+[a-z]+)?,\s*(?:{_STATES})\s+\d{{5}}(?:-\d{{4}})?)?",
    re.IGNORECASE,
)
_ZIP_STATE_LOWER = re.compile(rf",\s*(?i:{_STATES})\s+(?P<id>\d{{5}}(?:-\d{{4}})?)\b")
_ADDRESS_FOREIGN = re.compile(
    r"\b\d{1,4},?\s+(?:bis\s+)?(?:Rue|Avenue|Boulevard|Via|Calle|Strasse|Straße|Platz)\s+"
    r"(?:(?:de|du|des|la|le|del|di|della)\s+)*[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)*"
    r"|\b[A-Z][a-z]+(?:straße|strasse|weg|platz)\s+\d{1,4}\b"
)
_URL_RX = re.compile(
    r"(?:https?://|\bwww\.|\b(?:bit\.ly|t\.co|goo\.gl|ow\.ly|tinyurl\.com)/)"
    r"[^\s<>\"']*[^\s<>\"'.,;:!?)\]]",
    re.IGNORECASE,
)
_URL_PII_KEYS = re.compile(
    r"[?&;](?:(?:user|username|email|e-mail|mail|account|acct|token|session|sid|uid|customer|"
    r"order|phone|name|key|code|auth|reset|num|track|ref)\w*|t)=",
    re.IGNORECASE,
)
_URL_OPAQUE_SEGMENT = re.compile(r"/(?=[A-Za-z0-9_=+-]*\d)[A-Za-z0-9_=+-]{16,}(?=[/?#]|$)")
_PHONE_LIKE = re.compile(r"(?<![\w.])(?:\+|\()?\d[\d ().-]{5,}\d(?!\w)")
_DIGIT_RUN = re.compile(r"(?<![\w.])\d{6,}(?!\w)")
_DATE_SHAPE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}[/.]\d{1,2}[/.]\d{2,4}")
_IPV4_SHAPE = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}")
_YEAR_RUN = re.compile(r"(?:(?:19|20)\d{2}[ ,/\u2013-]*)+")
_COMPACT_DATE = re.compile(r"(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])")
_PHONE_WORDS = re.compile(
    r"\b(?:phone|call|tel|telephone|mobile|cell|number|reach me at|text|fax|whatsapp)\b"
    r"[^\d]{0,25}$",
    re.IGNORECASE,
)
_NOT_PHONE_NUMBER = re.compile(
    r"\b(?:order|account|acct|tracking|serial|part|model|reference|ticket|case|confirmation|"
    r"invoice|policy|card|id|item|build|version)\s+(?:number|no\.?)\W*$",
    re.IGNORECASE,
)
_VERSION_BEFORE = re.compile(
    r"\b(?:v|version|build|kernel|release|rev|revision|patch|firmware|update)\W{0,3}$",
    re.IGNORECASE,
)
_UNIT_AFTER = re.compile(
    r"\s?(?:%|(?:users?|gb|mb|kb|tb|ms|items?|downloads?|views?|customers?|people|orders?|days?|"
    r"hours?|minutes?|seconds?|years?|units?|dollars?|usd|eur|points?|miles?|km|kg|lbs?|rows?|"
    r"requests?|times?|calls?|messages?|accounts?|subscribers?|visits?|bytes?)\b)",
    re.IGNORECASE,
)
_CURRENCY_BEFORE = re.compile(r"[$\u20ac\u00a3\u00a5]\s?$")


def _group_spans(rx: re.Pattern[str], entity: str, text: str, score: float) -> list[Span]:
    return [Span(entity, m.start("id"), m.end("id"), score) for m in rx.finditer(text)]


def _whole_spans(rx: re.Pattern[str], entity: str, text: str, score: float) -> list[Span]:
    return [Span(entity, m.start(), m.end(), score) for m in rx.finditer(text)]


def regex_spans(text: str) -> list[Span]:
    """Pattern detection (no NLP model): ids, addresses, zip, dob, usernames, handles, emails."""
    spans: list[Span] = []
    for rx in (_KEYWORD_ID, _HASH_ID, _PREFIXED_ID):
        spans += _group_spans(rx, ORDER_ID, text, 0.7)
    spans += _group_spans(_USERNAME, USERNAME, text, 0.75)
    spans += _group_spans(_ZIP_KEYWORD, ZIP, text, 0.75)
    spans += _group_spans(_ZIP_STATE, ZIP, text, 0.6)
    spans += _group_spans(_DOB, DOB, text, 0.8)
    spans += _whole_spans(_SSN_SHAPE, SSN, text, 0.75)
    spans += _whole_spans(_EMAIL_RX, EMAIL, text, 0.95)
    spans += _whole_spans(_EMAIL_OBFUSCATED, EMAIL, text, 0.95)
    spans += _whole_spans(_HANDLE_RX, HANDLE, text, 0.9)
    spans += _whole_spans(_ADDRESS, ADDRESS, text, 0.9)
    spans += _whole_spans(_ADDRESS_LOWER, ADDRESS, text, 0.9)
    spans += _group_spans(_ZIP_STATE_LOWER, ZIP, text, 0.6)
    spans += _whole_spans(_ADDRESS_FOREIGN, ADDRESS, text, 0.75)
    spans += _whole_spans(_URL_RX, URL, text, 0.7)
    return spans


def _neutral_number(v: str) -> bool:
    """Dates, IPv4 addresses and runs of years are never touched."""
    return bool(
        _DATE_SHAPE.fullmatch(v)
        or _IPV4_SHAPE.fullmatch(v)
        or _YEAR_RUN.fullmatch(v)
        or _COMPACT_DATE.fullmatch(v)
    )


def _phone_grouped(v: str) -> bool:
    """Separated digit groups shaped like a phone number: last group of 4, others of 1-4."""
    groups = [g for g in re.split(r"\D+", v.strip("()+ ")) if g]
    return len(groups) >= 3 and len(groups[-1]) == 4 and all(len(g) <= 4 for g in groups[:-1])


def _is_phone(text: str, m: re.Match[str]) -> bool:
    """A phone only with a leading + or (, grouped 10-15 digits, or next to a phone keyword."""
    v = m.group(0)
    n = len(_digits(v))
    if not 7 <= n <= 15 or _neutral_number(v):
        return False
    before = text[: m.start()]
    if v[0] in "+(":
        return True
    if _PHONE_WORDS.search(before[-45:]) and not _NOT_PHONE_NUMBER.search(before[-40:]):
        return True
    return n >= 10 and _phone_grouped(v)


def _exempt_number(text: str, m: re.Match[str]) -> bool:
    """Plain digit runs that are not ids: dates, versions/builds, money, counts with a unit."""
    before, after = text[: m.start()], text[m.end() :]
    return (
        _neutral_number(m.group(0))
        or _VERSION_BEFORE.search(before[-14:]) is not None
        or _CURRENCY_BEFORE.search(before[-3:]) is not None
        or _UNIT_AFTER.match(after) is not None
    )


def _numeric_spans(text: str) -> list[Span]:
    out = [
        Span(PHONE, m.start(), m.end(), 0.6)
        for m in _PHONE_LIKE.finditer(text)
        if _is_phone(text, m)
    ]
    out += [
        Span(NUMBER, m.start(), m.end(), 0.5)
        for m in _DIGIT_RUN.finditer(text)
        if not _exempt_number(text, m)
    ]
    return out


def sweep_spans(text: str) -> list[Span]:
    """Spans for the final sweep: all regexes plus phones (classified) and 6+ digit runs."""
    return [*regex_spans(text), *_numeric_spans(text)]


def _url_has_pii(url: str) -> bool:
    """URLs are replaced only when they carry PII: userinfo, an email, an id-like query key or an
    opaque path segment (16+ hex/base64 characters)."""
    return (
        "@" in url
        or "/@" in url
        or _URL_PII_KEYS.search(url) is not None
        or _URL_OPAQUE_SEGMENT.search(url) is not None
    )


def resolve(
    text: str, spans: Iterable[Span], url_has_pii: Callable[[str], bool] = _url_has_pii
) -> list[Span]:
    """Pick the spans to replace: PII URLs whole (they outrank what is inside), non-PII URLs left
    intact (nothing inside them is replaced), then higher score, then longer span; sorted."""
    spans = list(spans)
    keep = [
        s
        for s in spans
        if s.entity == URL
        and _URL_RX.fullmatch(text[s.start : s.end])
        and not url_has_pii(text[s.start : s.end])
    ]
    cand = [
        Span(URL, s.start, s.end, 1.0) if s.entity == URL else s
        for s in spans
        if s.entity != URL or url_has_pii(text[s.start : s.end])
    ]
    cand = [
        c
        for c in cand
        if c.entity == URL or all(c.end <= k.start or c.start >= k.end for k in keep)
    ]
    cand.sort(key=lambda s: (-s.score, -(s.end - s.start), s.start))
    kept: list[Span] = []
    for s in cand:
        if s.end > s.start and all(s.end <= k.start or s.start >= k.end for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s.start)


def presidio_analyzer(
    model: str = "en_core_web_lg", *, min_score: float = 0.4
) -> Analyzer:  # pragma: no cover - needs the spaCy model (tests marked ``presidio``)
    """Build the Presidio analyzer (imports presidio/spaCy now, not at module import)."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    nlp = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": model}],
        }
    ).create_engine()
    engine = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])

    def analyze(text: str) -> list[Span]:
        found = engine.analyze(
            text=text, language="en", entities=PRESIDIO_ENTITIES, score_threshold=min_score
        )
        return [Span(r.entity_type, r.start, r.end, float(r.score)) for r in found]

    return analyze


_default: Analyzer | None = None


def default_analyzer() -> Analyzer:
    """Process-wide Presidio analyzer, built on first use."""
    global _default
    if _default is None:
        _default = presidio_analyzer()
    return _default


# --- surrogates ------------------------------------------------------------------------------

_TEST_CARDS = (
    "4111111111111111",
    "4000000000000002",
    "4242424242424242",
    "5555555555554444",
    "5200828282828210",
    "6011111111111117",
    "3530111333300000",
)
"""Well-known payment-processor test numbers (Luhn-valid, never charge a real card)."""


def _seed(*parts: object) -> int:
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _digits(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def _key(entity: str, value: str) -> str:
    """Normalised value: the same person/number written differently maps to one surrogate."""
    if entity in (PHONE, CREDIT_CARD, SSN):
        return _digits(value)
    if entity == IBAN:
        return re.sub(r"\s+", "", value).upper()
    return _norm(value)


def _shape_id(value: str, rng: random.Random) -> str:
    """Same shape, new characters: digits to digits, letters to letters (case kept)."""
    out = []
    for c in value:
        if c.isdigit():
            out.append(str(rng.randrange(10)))
        elif c.isalpha():
            letter = chr(ord("a") + rng.randrange(26))
            out.append(letter.upper() if c.isupper() else letter)
        else:
            out.append(c)
    return "".join(out)


def _fake_card(value: str, rng: random.Random) -> str:
    num = _TEST_CARDS[rng.randrange(len(_TEST_CARDS))]
    sep = "-" if "-" in value else " " if " " in value else ""
    if not sep or len(num) != 16:
        return num
    return sep.join(num[i : i + 4] for i in range(0, 16, 4))


def _fake_ssn(rng: random.Random) -> str:
    return f"9{rng.randrange(100):02d}-{rng.randrange(1, 100):02d}-{rng.randrange(1, 10000):04d}"


def _fake_phone(rng: random.Random) -> str:
    return f"({rng.randrange(2, 10)}{rng.randrange(100):02d}) 555-01{rng.randrange(100):02d}"


def _fake_dob(value: str, rng: random.Random) -> str:
    d = date(rng.randrange(1940, 2005), rng.randrange(1, 13), rng.randrange(1, 29))
    if value[:1].isalpha():
        return d.strftime("%B %d, %Y")
    if re.match(r"\d{4}-", value):
        return d.isoformat()
    sep = "." if "." in value else "-" if "-" in value else "/"
    return sep.join((f"{d.month:02d}", f"{d.day:02d}", str(d.year)))


class Surrogates:
    """Per-conversation value to surrogate mapping (create one per conversation).

    ``forbidden`` holds the casefolded original values (and name tokens) of the conversation: a
    surrogate never equals one of them. ``persona_names`` are original person names (agent
    self-introductions) that map to ``AGENT_PERSONA_NAME``.
    """

    def __init__(
        self,
        faker: Faker,
        seed: int,
        conversation_id: str,
        *,
        realistic: bool = True,
        forbidden: frozenset[str] = frozenset(),
        persona_names: frozenset[str] = frozenset(),
        name_kinds: Mapping[str, str] | None = None,
    ):
        self._fake = faker
        self._seed = seed
        self._conv = conversation_id
        self._realistic = realistic
        self._forbidden = forbidden
        self._kinds = dict(name_kinds or {})
        self._map: dict[tuple[str, str], str] = {}
        self._persona = {n for p in persona_names for n in (p, p.split()[0])}
        self.issued: set[str] = {AGENT_PERSONA_NAME}
        """Every surrogate handed out (the sweep must not re-redact these)."""

    def is_persona(self, entity: str, value: str) -> bool:
        return self._realistic and entity == PERSON and _norm(value) in self._persona

    def surrogate(self, entity: str, value: str) -> str:
        if not self._realistic:
            return f"<{entity}>"
        if self.is_persona(entity, value):
            return AGENT_PERSONA_NAME
        key = (entity, _key(entity, value))
        if key not in self._map:
            out = self._person(value) if entity == PERSON else self._make(entity, value, key[1])
            self._map[key] = out
            self.issued.add(out)
        return self._map[key]

    def _bad(self, entity: str, out: str, norm: str) -> bool:
        return _key(entity, out) == norm or _norm(out) in self._forbidden

    def _make(self, entity: str, value: str, norm: str) -> str:
        out = value
        for attempt in range(20):  # never equal to the original or to another original
            out = self._generate(entity, value, norm, attempt)
            if not self._bad(entity, out, norm):
                break
        return out

    def _faker(self, entity: str, norm: str, attempt: int) -> Faker:
        self._fake.seed_instance(_seed(self._seed, self._conv, entity, norm, attempt))
        return self._fake

    def _rng(self, entity: str, norm: str, attempt: int) -> random.Random:
        return random.Random(_seed(self._seed, self._conv, entity, norm, attempt, "rng"))

    def _generate(self, entity: str, value: str, norm: str, attempt: int) -> str:
        rng = self._rng(entity, norm, attempt)
        simple: dict[str, Callable[[], str]] = {
            CREDIT_CARD: lambda: _fake_card(value, rng),
            SSN: lambda: _fake_ssn(rng),
            PHONE: lambda: _fake_phone(rng),
            DOB: lambda: _fake_dob(value, rng),
        }
        if entity in simple:
            return simple[entity]()
        f = self._faker(entity, norm, attempt)
        fake: dict[str, Callable[[], str]] = {
            EMAIL: f.safe_email,  # example.* domains: never a real mailbox
            IBAN: f.iban,
            IP: f.ipv4_private,
            LOCATION: f.city,
            ADDRESS: f.street_address,
            ZIP: f.zipcode,
            USERNAME: lambda: f"{f.user_name()}{rng.randrange(10, 100)}",
            HANDLE: lambda: f"@{f.user_name()}{rng.randrange(10, 100)}",
            URL: lambda: f"https://www.example.com/{f.slug()}",
        }
        if entity in fake:
            return fake[entity]()
        return _shape_id(
            value, rng
        )  # ORDER_ID, NUMBER, SECRET and anything unknown: keep the shape

    def _person(self, value: str) -> str:
        """Map name tokens one by one: first token a first name, later tokens last names."""
        tokens = [t for t in re.split(r"\s+", value.strip()) if t]
        out = []
        for i, tok in enumerate(tokens):
            norm = _norm(tok.strip(".,"))
            key = (PERSON, norm)
            if key not in self._map:
                default = "first_name" if i == 0 else "last_name"
                self._map[key] = self._name_token(self._kinds.get(norm, default), norm)
                self.issued.add(self._map[key])
            out.append(self._map[key])
        return " ".join(out)

    def _name_token(self, kind: str, norm: str) -> str:
        out = ""
        for attempt in range(20):
            f = self._faker(PERSON + kind, norm, attempt)
            out = str(getattr(f, kind)())
            if out.casefold() != norm and out.casefold() not in self._forbidden:
                break
        return out


def _new_faker() -> Faker:
    from faker import Faker

    return Faker("en_US")


# --- two-pass redaction ----------------------------------------------------------------------

_INTRO_BEFORE = re.compile(
    r"\b(?i:this is|my name is|my name's|i'm|i am|im|it's|it is)\s+"
    r"(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
)
_INTRO_AFTER = re.compile(r"\b(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+here\b")

StringFn = Callable[[str, bool], str]
"""Maps one string; the flag is True for the text of an agent turn."""


def _map_value(value: Any, fn: Callable[[str], str]) -> Any:
    """Apply ``fn`` to string values inside action arguments (keys and non-strings are kept)."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map_value(v, fn) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_value(v, fn) for v in value]
    return value


def _map_turn(turn: Turn, fn: StringFn) -> Turn:
    action = _map_value(turn.action, lambda s: fn(s, False)) if turn.action is not None else None
    return turn.model_copy(update={"text": fn(turn.text, turn.role == "agent"), "action": action})


LITERAL_SCORE = 0.95
"""Score of a literal match of a collected original: above the detectors' usual 0.85-0.9, so the
whole slot-derived value ("joseph banter") beats a partial NER span ("joseph")."""

_POSSESSIVE_TARGETS = re.compile(
    r"\s+(?:account|order|profile|ticket|case|refund|card|address|email|subscription|plan)\b",
    re.IGNORECASE,
)


def _fix_possessive_location(text: str, spans: list[Span]) -> list[Span]:
    """ "Crystal Minh's account": NER often tags the name as LOCATION, including the 's.
    Keep the 's out of the span and, before account/order/..., call it a person."""
    out = []
    for s in spans:
        if s.entity == LOCATION:
            end = s.end
            if text[end - 2 : end] in _POSSESSIVE:
                end -= 2
            if text[end : end + 2] in _POSSESSIVE and _POSSESSIVE_TARGETS.match(text, end + 2):
                s = Span(PERSON, s.start, end, s.score)
            elif end != s.end:
                s = Span(LOCATION, s.start, end, s.score)
        out.append(s)
    return out


FIELD_LABEL_WORDS = frozenset(
    {
        "order",
        "account",
        "acct",
        "username",
        "user",
        "email",
        "e-mail",
        "mail",
        "address",
        "adress",
        "zip",
        "zipcode",
        "postal",
        "code",
        "membership",
        "member",
        "id",
        "number",
        "phone",
        "password",
        "pin",
        "name",
        "full",
        "first",
        "last",
        "level",
        "status",
        # membership tiers ("I'm a Bronze member")
        "guest",
        "bronze",
        "silver",
        "gold",
        "platinum",
    }
)
"""Words of CX form-field labels ("Order ID", "Email Address", "Zip Code", "Membership level")
and membership tiers. spaCy tags them as PERSON or LOCATION; the literal pass would then replace
the word everywhere in the conversation (case-insensitive), so "order" became a fake name. A span
is dropped only when every token is a non-name word ("Nate Silver" is kept)."""

ABCD_STORE_WORDS = frozenset({"acme", "acmebrands"})
"""The fictional ABCD store name ("Thanks for contacting AcmeBrands"), read as PERSON."""

NON_NAME_WORDS = FIELD_LABEL_WORDS | ABCD_STORE_WORDS

_LABEL_ENTITIES = frozenset({PERSON, LOCATION})
_TOKEN_EDGE = ".,;:!?()[]\"'#"


def _label_token(tok: str) -> bool:
    t = tok.strip(_TOKEN_EDGE).casefold()
    for poss in _POSSESSIVE:
        t = t.removesuffix(poss)
    if not t or t in NON_NAME_WORDS:
        return True
    parts = t.split("-")  # "zip-code"
    return len(parts) > 1 and all(p in NON_NAME_WORDS for p in parts)


def _is_field_label(value: str) -> bool:
    toks = [t for t in value.split() if t.strip(_TOKEN_EDGE)]
    return bool(toks) and all(_label_token(t) for t in toks)


ABCD_BRANDS = re.compile(
    r"\b(?:calvin\s+kl(?:ei|i)ne?|mich(?:ae|ea)l\s+kore?s|tommy\s+hilf\w*)\b", re.IGNORECASE
)
"""ABCD product brands and their common typos, read as PERSON: "a Calvin Klein jacket"."""

PRODUCT_WORDS = frozenset(
    {"boot", "boots", "shirt", "shirts", "tshirt", "jacket", "jackets", "jean", "jeans", "coat"}
    | {"dress", "shoes"}
)
"""ABCD product words that follow a brand ("Calvin Klein Jeans"): not names either."""

_WORD = re.compile(r"[\w'\u2019-]+")


def _trim_brands(text: str, spans: list[Span]) -> list[Span]:
    """Keep PERSON/LOCATION spans off ABCD brand mentions. Such a span overlapping a brand keeps
    only the pieces outside it that still hold a capitalized non-label word ("Michael Kors Anna"
    -> "Anna"); "Calvin Klein jacket" or "Michael Kors Jeans" is dropped. Other entities stay."""
    brands = [m.span() for m in ABCD_BRANDS.finditer(text)]
    if not brands:
        return spans
    out: list[Span] = []
    for s in spans:
        cuts = [(a, b) for a, b in brands if a < s.end and b > s.start]
        if not cuts or s.entity not in _LABEL_ENTITIES:
            out.append(s)
            continue
        start = s.start
        pieces = []
        for a, b in sorted(cuts):
            pieces.append((start, max(start, a)))
            start = max(start, b)
        pieces.append((start, s.end))
        for a, b in pieces:
            words = [m for m in _WORD.finditer(text, a, b)]
            names = [
                m
                for m in words
                if m.group(0)[:1].isupper()
                and not _label_token(m.group(0))
                and m.group(0).casefold() not in PRODUCT_WORDS
            ]
            if names:
                out.append(Span(s.entity, names[0].start(), names[-1].end(), s.score))
    return out


def _drop_field_labels(text: str, spans: list[Span]) -> list[Span]:
    """Drop NER person/location spans made only of non-name words (``NON_NAME_WORDS``), and keep
    every span off ABCD brand mentions (:func:`_trim_brands`)."""
    kept = [
        s
        for s in spans
        if s.entity not in _LABEL_ENTITIES or not _is_field_label(text[s.start : s.end])
    ]
    return _trim_brands(text, kept)


class _Detector:
    """Cached detection: the analyzer runs once per distinct string."""

    def __init__(self, analyzer: Analyzer, *, technical: bool = False):
        self._analyzer = analyzer
        self.technical = technical
        self._cache: dict[str, list[Span]] = {}

    def spans(self, text: str) -> list[Span]:
        if text not in self._cache and self.technical:
            found = technical_spans(text, self._analyzer(text))
            self._cache[text] = resolve(text, found, _technical_url_has_pii)
        elif text not in self._cache:
            found = _drop_field_labels(text, self._analyzer(text))
            found = _fix_possessive_location(text, found)
            self._cache[text] = resolve(text, [*found, *regex_spans(text)])
        return self._cache[text]


@dataclass
class _Collected:
    originals: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Normalised original to ``(entity, original)``; first sighting wins."""
    self_names: set[str] = field(default_factory=set)
    ci_keys: set[str] = field(default_factory=set)
    """Originals from action slots (names and name tokens): always matched case-insensitively,
    ABCD action values are lowercased while the text is not."""


_POSSESSIVE = ("'s", "\u2019s")
SELF_INTRO_AGENT_TURNS = 2
"""A self-introduction counts only in the agent's first this-many turns (ADR-014)."""

# ABCD action slots (the loader keeps ``{"name", "values"}``; values are positional, no slot
# names). Name slots by action; any other string value is typed by its shape.
_NAME_ACTIONS_ALL = frozenset({"pull-up-account"})
_NAME_ACTIONS_FIRST = frozenset({"verify-identity", "validate-purchase"})
_NAME_VALUE = re.compile(r"[A-Za-z][A-Za-z .'-]{1,60}")
_ID_VALUE = re.compile(r"(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{4,}")


_ADDRESS_VALUE = re.compile(
    rf"\d{{1,5}}\s+\S.*\s{_STREET_LOWER}\b.*|\d{{1,5}}\s+\S.*,\s*[A-Za-z]{{2}}\s+\d{{5}}(?:-\d{{4}})?",
    re.IGNORECASE,
)
_FORMATTED_PHONE = re.compile(r"\+?\(?\d[\d ().-]{5,}\d")
# Positional slots (ABCD v1.1 ontology, checked on the cached data): values carry no slot names.
#   pull-up-account  [name]
#   verify-identity  [name, account id | zip, phone | email | order id]
#   validate-purchase [username, email, order id]
_POSITIONAL: dict[str, tuple[str, ...]] = {
    "pull-up-account": (PERSON,),
    "verify-identity": (PERSON, "id_or_zip", "contact"),
    "validate-purchase": (USERNAME, EMAIL, ORDER_ID),
}


def _slot_entity(value: str) -> str | None:
    """Entity of an action value by shape (address, email, zip, phone, id), else None.

    A bare digit string is an id (ABCD order ids are 10 digits), a phone only when formatted.
    """
    v = value.strip()
    if _EMAIL_RX.fullmatch(v):
        return EMAIL
    if _ADDRESS_VALUE.fullmatch(v):
        return ADDRESS
    if re.fullmatch(r"\d{5}(?:-\d{4})?", v):
        return ZIP
    if _FORMATTED_PHONE.fullmatch(v) and not v.isdigit() and 7 <= len(_digits(v)) <= 15:
        return PHONE
    if _ID_VALUE.fullmatch(v):
        return ORDER_ID
    return None


def _positional_entity(kind: str, value: str) -> str | None:
    v = value.strip()
    shaped = _slot_entity(v)
    if kind == PERSON:
        return shaped or (PERSON if _NAME_VALUE.fullmatch(v) else None)
    if kind == USERNAME:
        return shaped or (USERNAME if re.fullmatch(r"[\w.@-]{3,}", v) else None)
    if kind in (EMAIL, ORDER_ID):
        return shaped or (kind if re.fullmatch(r"[\w.@+-]{4,}", v) else None)
    return shaped  # "id_or_zip" and "contact": by shape, a bare plain word is not PII


def action_originals(action: dict[str, Any] | None) -> list[tuple[str, str]]:
    """``(entity, value)`` for the PII slots of an action (ABCD ontology; see runbook)."""
    if not action:
        return []
    values = action.get("values")
    if not isinstance(values, list):
        return []
    slots = _POSITIONAL.get(str(action.get("name")), ())
    out: list[tuple[str, str]] = []
    for i, raw in enumerate(values):
        if not isinstance(raw, str) or not raw.strip():
            continue
        ent = _positional_entity(slots[i], raw) if i < len(slots) else _slot_entity(raw)
        if ent is not None:
            out.append((ent, raw.strip()))
    return out


def _self_names(
    text: str, spans: list[Span], customer_names: set[str], agent_turn: int
) -> set[str]:
    """Person names an agent gives for itself ("this is Sarah", "Sarah here").

    Guards (ADR-014): only in the agent's first turns, not a possessive ("Maria's agent"), and
    not a name a customer already used.
    """
    if agent_turn >= SELF_INTRO_AGENT_TURNS:
        return set()
    persons = [s for s in spans if s.entity == PERSON]
    names: set[str] = set()
    for rx in (_INTRO_BEFORE, _INTRO_AFTER):
        for m in rx.finditer(text):
            a, b = m.span("name")
            if text[b : b + 2] in _POSSESSIVE:
                continue
            for s in persons:
                key = _norm(text[s.start : s.end])
                if s.start < b and s.end > a and not _seen(key, customer_names):
                    names.add(key)
    return names


def _seen(key: str, customer_names: set[str]) -> bool:
    return key in customer_names or any(tok in customer_names for tok in key.split())


def _collect(conv: Conversation, det: _Detector) -> _Collected:
    """Pass 1: every detected original in every string, plus PII slots of action values."""
    got = _Collected()
    customer_names: set[str] = set()
    agent_turns = 0
    for t in conv.turns:
        spans = det.spans(t.text)
        for sp in spans:
            v = t.text[sp.start : sp.end]
            got.originals.setdefault(_norm(v), (sp.entity, v))
        if t.role == "agent":
            got.self_names |= _self_names(t.text, spans, customer_names, agent_turns)
            agent_turns += 1
        elif t.role == "customer":
            for sp in spans:
                if sp.entity == PERSON:
                    key = _norm(t.text[sp.start : sp.end])
                    customer_names |= {key, *key.split()}
        _collect_action(t, det, got)
    return got


COMMON_WORD_NAMES = frozenset(
    {
        "will",
        "may",
        "mark",
        "bill",
        "grant",
        "rose",
        "king",
        "hope",
        "june",
        "april",
        "august",
        "dawn",
        "page",
        "long",
        "short",
        "young",
        "white",
        "brown",
        "green",
        "black",
        "grey",
        "gray",
        "gold",
        "stone",
        "fox",
        "wolf",
        "bird",
        "lamb",
        "hunt",
        "price",
        "rich",
        "reed",
        "wood",
        "cook",
        "baker",
        "bell",
        "dean",
    }
)
"""Name tokens that are also everyday words. A slot name's tokens are replaced on their own
(a lone surname leaks otherwise), except these: only the full name is replaced for them."""


def _name_tokens(name: str) -> list[str]:
    toks = (t.strip(".,;") for t in name.split())
    return [t for t in toks if len(t) >= 3 and t.casefold() not in COMMON_WORD_NAMES]


def _collect_action(turn: Turn, det: _Detector, got: _Collected) -> None:
    """Slot-derived values are authoritative: they replace what the detector guessed."""
    if turn.action is None:
        return
    for ent, v in action_originals(turn.action):
        got.originals[_norm(v)] = (ent, v)
        got.ci_keys.add(_norm(v))
        if ent == PERSON:
            for tok in _name_tokens(v):
                got.originals[_norm(tok)] = (PERSON, tok)
                got.ci_keys.add(_norm(tok))

    def visit(text: str) -> str:
        for sp in det.spans(text):
            v = text[sp.start : sp.end]
            got.originals.setdefault(_norm(v), (sp.entity, v))
        return text

    _map_value(turn.action, visit)


def _name_kinds(got: _Collected) -> dict[str, str]:
    """Token to ``first_name``/``last_name`` from multi-token person names, so a lone surname
    gets a last name and the same surrogate as inside the full name."""
    kinds: dict[str, str] = {}
    for ent, v in got.originals.values():
        toks = [_norm(t.strip(".,;")) for t in v.split()]
        if ent == PERSON and len(toks) > 1:
            for i, t in enumerate(toks):
                kinds.setdefault(t, "first_name" if i == 0 else "last_name")
    return kinds


def _forbidden(got: _Collected) -> frozenset[str]:
    out = set(got.originals)
    for key, (entity, _) in got.originals.items():
        if entity == PERSON:
            out |= {tok.strip(".,") for tok in key.split()}
    return frozenset(out)


NAME_LOCALES = (
    "en_US",
    "en_GB",
    "en_IE",
    "en_IN",
    "en_NZ",
    "en_PK",
    "es_ES",
    "es_MX",
    "fr_FR",
    "de_DE",
    "it_IT",
    "pt_BR",
    "nl_NL",
    "pl_PL",
    "tr_TR",
    "hi_IN",
    "vi_VN",
)
"""Faker locales whose ASCII first names make up the known-name lexicon."""


LEXICON_STOPWORDS = frozenset(
    {
        "server",
        "floor",
        "edit",
        "else",
        "said",
        "till",
        "ties",
        "chase",
        "forum",
        "canal",
        "kick",
        "harsh",
        "loot",
        "lope",
        "laze",
        "lore",
        "mart",
        "mats",
        "meta",
        "nail",
        "peer",
        "pier",
        "raid",
        "sole",
        "veer",
        "cord",
        "grit",
        "harm",
        "ante",
        "marine",
        "corona",
        "urban",
        "lucky",
        "destiny",
        "summer",
        "autumn",
        "angel",
        "diamond",
        "faith",
        "grace",
        "joy",
        "harmony",
        "melody",
        "pastor",
    }
)
"""Everyday words among Faker first names (checked against a dictionary): not known names."""


@functools.cache
def known_names() -> frozenset[str]:
    """Casefolded ASCII first names from Faker's ``NAME_LOCALES``, minus ``COMMON_WORD_NAMES`` and
    ``LEXICON_STOPWORDS``. Surnames are left out: many are everyday words ("best", "field",
    "street"). Names with a hyphen or apostrophe ("Mary-Jane") are left out too."""
    import importlib

    names: set[str] = set()
    for loc in NAME_LOCALES:
        provider = importlib.import_module(f"faker.providers.person.{loc}").Provider
        for attr in ("first_names", "first_names_male", "first_names_female"):
            for n in getattr(provider, attr, ()) or ():
                if n.isascii() and n.isalpha():
                    names.add(n.casefold())
    return frozenset(names - COMMON_WORD_NAMES - LEXICON_STOPWORDS)


@functools.cache
def known_surnames() -> frozenset[str]:
    """Casefolded ASCII last names from Faker's ``NAME_LOCALES``; many are everyday words, so use
    them only next to other evidence of a name."""
    import importlib

    names: set[str] = set()
    for loc in NAME_LOCALES:
        provider = importlib.import_module(f"faker.providers.person.{loc}").Provider
        names.update(n.casefold() for n in getattr(provider, "last_names", ()) if n.isascii())
    return frozenset(names - COMMON_WORD_NAMES)


# --- technical text --------------------------------------------------------------------------

TECHNICAL_SOURCES = frozenset({"jira"})
"""Sources of software support tickets: stack traces, logs, ticket keys and product names."""


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


TECHNICAL_NAMES = _words(
    """
    ada aurora bas carolina catalina chad conan conn crystal danish dev dex diego don florence
    francisco german geronimo gerrit guy hudson india iris israel ivy jackson jade jan jasper
    jessie job jordan julia kingston lot man mar maven max mina paris pascal phoenix roman ruby
    sad santiago sep sierra sofia sydney travis vienna virginia
    """
)
"""First names that mostly mean something else in tickets (months, words, software, places):
replaced only with a known surname."""

TICKET_NAMES = _words(
    """
    akira amit asya benoit bernie deepak didier dima dmitri dmitry doug eliot ernie gerry jörg
    kiran kris matt neal oren rajendra rob sergey vitaly yoav zbynek
    """
)
"""First names common in the tickets that Faker's lists lack."""

_NOT_A_CALLED_NAME = _words(
    """
    aborted additional after again all also and any artifactory as at atlassian bamboo best
    bitbucket but cheers clarification closed confluence crowd crucible dear docker done edit
    error everybody everyone false fisheye fixed folks for github gitlab greetings guys hello hey
    hi hiya how however if in is it java jenkins jfrog jira key linux madam mine mongo mongodb
    mysterious nexus no none note notes null oh ok okay on please python regards reproduced
    reproduction resolved shell similar sir so sonatype sorry sourcetree stash steps strange
    support sure team thank thanks thanx the there this thks thx to trace true ubuntu
    unfortunately unknown update we well what windows workaround yes you
    """
)
"""Words that stand where a called or signing name would, or inside a name-like span."""

_FENCE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]+`", re.S)
_NAME_TOKEN = re.compile(r"[^\W\d_a-z][^\W\d_]*(?:['\u2019-][^\W\d_]+)*")
_NAME_END = r"(?![\w/\\(=-]|[.:]\w)"
_TEXT_NAME = re.compile(  # the surname is looked at, not consumed: "Ask Thomas" still finds Thomas
    rf"(?<![\w./\\@:-])(?P<first>[A-Z][a-z]{{2,}}){_NAME_END}"
    rf"(?:(?= (?P<last>[A-Z][\w'-]+){_NAME_END}))?"
)
_CAP = r"[^\W\d_a-z][^\W\d_]*[^\W\d_A-Z]"  # "Matt", "KaiJun", "Jörg"
_CALLED_NAMES = (
    # "Thanks Rusi!", "Sorry, Kris.", "Thank you, Ernie for your effort"
    re.compile(
        r"\b(?i:hi|hello|hey|hallo|hola|ola|dear|thanks|thank you|thx|thanx|sorry|ok)[ ,]+"
        rf"(?P<id>{_CAP}(?: {_CAP})?)(?=\s*(?:[,.!?:;\n-]|$| for\b))"
    ),
    # "Regards, Jaap", "Thanks in advance,\nRomain"
    re.compile(
        r"\b(?i:regards|greetings|cheers|sincerely|br|thanks|thank you|thanx|thx|advance|again)"
        rf"[ ,.!]*\n*[ -]*(?P<id>{_CAP}(?: {_CAP})?)[ .]*(?=\n|$)"
    ),
    # "Roshan,\n\nWhen this problem ..." opens the turn
    re.compile(rf"\A(?P<id>{_CAP}(?: {_CAP})?) ?, *(?=\n)"),
    # the last line is only a name
    re.compile(rf"\n[ -]*(?P<id>{_CAP}(?: {_CAP})?)[ .]*\Z"),
)
_GIT_AUTHOR = re.compile(
    r"(?<![\w'-])(?P<id>[A-Z][\w'-]+(?: [A-Z][\w'.-]*){1,5})(?: [(\[]\w+[)\]])?\"? ?<[\w.+-]+@"
)
_MENTION = re.compile(
    r"(?<![\w.+@/-])@(?P<user>[A-Za-z][\w-]*(?:\.[A-Za-z]\w*)*)(?P<last> [A-Z][\w'-]+)?"
    r"(?![\w/(-]|\s*(?:=|\|\|))"  # a path, a call or a Ruby variable
)
_MENTION_BEFORE = re.compile(
    r"(?:\A|\n|\b(?:hi|hello|hey|thanks|thank you|cc|by|from|and))[\s,:]*$", re.I
)
_MENTION_AFTER = re.compile(r" |[,:!?]|\n\n|$")
_ANNOTATIONS = _words(
    """
    after author autowired before component deprecated entity id ignore override param return see
    since suppresswarnings test transactional
    """
)
_URL_USERINFO = re.compile(
    r"\b[a-z][a-z+]*://(?P<id>[^\s:/@<>\"'$*{\[]+(?::[^\s/<>\"'$*{]+)?)@(?=[\w.-])", re.I
)
_HOME_DIR = re.compile(r"(?:/home/|/Users/|\b[A-Z]:\\{1,2}Users\\{1,2})(?P<id>[A-Za-z][\w.-]*\w)")
_GENERIC_USERS = _words(
    """
    admin administrator app apps artifactory atlassian bamboo bar build centos confluence data
    default deploy dev ec2-user example foo gentoo git help hg info jboss jenkins jira master me
    mongo mongodb name nexus no-reply noreply notifications opt owner pass password postmaster
    public pwd reply root runner sales shared ssh support test tomcat travis ubuntu user username
    users usr vagrant web www www-data you your
    """
)
"""User names, mailboxes and placeholders that identify no person."""
_IP_IS_VERSION = re.compile(r"(?:\brv:|\bv|\bversion:?\s*|[\w)]/|[-_])$", re.I)
_PHONE_FORMATTED = re.compile(
    r"(?<![\w.+(-])(?:\+\d[\d ().-]{7,}\d"
    r"|(?:1[ .-])?(?:\([2-9]\d{2}\) ?|[2-9]\d{2}[ .-])\d{3}[ .-]\d{4})(?![\w:]|[.-]\d)"
)
_PHONE_LABELLED = re.compile(
    r"(?:\b(?:phone|tel|telephone|mobile|cell|fax|whatsapp|office|direct|desk|handy|"
    r"(?:call|reach) (?:me|us)(?: (?:at|on))?)\b|^[^\w\n]*[MPTOFC](?=[:.]))[^\d\n+(]{0,12}"
    r"(?P<id>[+(]?\d[\d ().-]{5,}\d)(?!\w)",
    re.I | re.M,
)
_IPV4 = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w]|\.\d)")
_SECRETS = (
    re.compile(
        r"(?:password|passwd|pwd|secret(?:[_-]?access)?(?:[_-]?key)?|api[_-]?key"
        r"|(?<![a-z])(?:[a-z]+[_-])?token)"
        r"(?:[\"']?[ \t]*(?:=>|[:=])[ \t]*|(?<=--password) +)[\"']?"
        r"(?P<id>(?=[^\s\"',;<>&]*\d)[^\s\"',;<>&(){}\[\]|$*]{4,}+)(?![(){}\[$*])",
        re.I,
    ),
    re.compile(r"Authorization[\"']?\s*[:=]\s*[\"']?(?:Basic|Bearer) +(?P<id>[\w+/=.-]{6,})", re.I),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?P<id>.+?)(?:-----END|\Z)", re.S),
    re.compile(r"\bSEN-(?P<id>[A-Z]?\d{4,})\b"),  # Atlassian support entitlement number
)
_SURNAME_PARTICLES = re.compile(
    r"(?: (?:van|von|de|der|den|del|della|di|da|dos|du|la|le|bin|ten|ter)){1,3} [A-Z][\w'-]+"
)
_CARD_BEFORE = re.compile(r"\bcard\b[^\d\n]{0,20}$", re.I)
_SHARED_FILE_URL = re.compile(r"//(?:docs|drive)\.google\.com/|//(?:www\.)?dropbox\.com/", re.I)
_URL_SECRET = re.compile(
    r"[?&;](?:user|username|email|e-mail|mail|token|access_token|session|sid|auth|api_?key|"
    r"\w*password|sig|signature)=",
    re.I,
)


def ticket_names() -> frozenset[str]:
    return known_names() | TICKET_NAMES


def _code_ranges(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _FENCE.finditer(text)]


def _technical_url_has_pii(url: str) -> bool:
    """Issue, commit and documentation links stay; emails, secrets and shared files do not."""
    url = re.sub(r"(?<=://)[^/]*@", "", url)  # a login is replaced on its own
    return any(rx.search(url) for rx in (_EMAIL_RX, _URL_SECRET, _SHARED_FILE_URL))


def _ner_name(text: str, span: Span) -> Span | None:
    """The person name an NER span starts with, if the name lexicon agrees with the model."""
    words: list[re.Match[str]] = []
    for m in re.finditer(r"\S+", text[span.start : span.end].split("\n")[0]):
        word = m[0].strip(_TOKEN_EDGE).removesuffix("'s")
        if not _NAME_TOKEN.fullmatch(word) or (len(word) > 1 and word.isupper()):
            break
        words.append(m)
    if not words or any(w[0].strip(_TOKEN_EDGE).casefold() in _NOT_A_CALLED_NAME for w in words):
        return None
    keys = [w[0].strip(_TOKEN_EDGE).removesuffix("'s").casefold() for w in words]
    ambiguous = keys[0] in TECHNICAL_NAMES | COMMON_WORD_NAMES
    if keys[0] not in ticket_names() or ambiguous:
        named = ambiguous or keys[0] not in NON_NAME_WORDS
        if len(keys) < 2 or not named or keys[-1] not in known_surnames():
            return None
        if span.entity == LOCATION:  # "New York"
            return None
    # not the start of an identifier ("Max.java", "Chris_1")
    first, last = words[0], words[-1]
    start = span.start + first.start() + len(first[0]) - len(first[0].lstrip(_TOKEN_EDGE))
    end = span.start + last.start() + len(last[0].rstrip(_TOKEN_EDGE).removesuffix("'s"))
    if re.match(r"[\w/\\(=]|[.:]\w", text[end:]) or re.search(r"[\w./\\@]$", text[:start]):
        return None
    return Span(PERSON, start, end, span.score)


def _called_names(text: str) -> list[Span]:
    """Names given away by their place: called ("Thanks Rusi!") or signing."""
    return [
        s
        for rx in _CALLED_NAMES
        for s in _group_spans(rx, PERSON, text, 0.9)
        if not any(
            w in _NOT_A_CALLED_NAME or w in NON_NAME_WORDS
            for w in text[s.start : s.end].casefold().split()
        )
    ]


def _text_names(text: str) -> list[Span]:
    """Known first names the model missed, with the surname when it is known too."""
    out = []
    for m in _TEXT_NAME.finditer(text):
        first, last = m["first"].casefold(), (m["last"] or "").casefold()
        with_last = last in known_surnames() - _NOT_A_CALLED_NAME  # "Job Jenkins"
        if first in ticket_names() and (with_last or first not in TECHNICAL_NAMES):
            out.append(Span(PERSON, m.start(), m.end("last" if with_last else "first"), 0.8))
    return out


def _mentions(text: str) -> list[Span]:
    """``@name`` of a person, not a Java annotation, Ruby variable or npm scope."""
    out = []
    for m in _MENTION.finditer(text):
        user, end = m["user"], m.end("user")
        known = user.split(".")[0].casefold() in ticket_names() | COMMON_WORD_NAMES
        greeted = _MENTION_BEFORE.search(
            text[max(0, m.start() - 24) : m.start()]
        ) and _MENTION_AFTER.match(text, end)
        if user.casefold() in _ANNOTATIONS or not (known or greeted):
            continue
        last = (m["last"] or "").strip().casefold()
        if last and (last in known_surnames() or re.match(r"[,.!?:]|\n|$", text[m.end() :])):
            end = m.end()
        out.append(Span(HANDLE, m.start(), end, 0.9))
    return out


def _public_ip(text: str, span: Span) -> bool:
    try:
        ip = ipaddress.ip_address(text[span.start : span.end])
    except ValueError:
        return False
    if re.search(r"[\w.]$", text[: span.start]):  # inside a longer version
        return False
    port = re.match(r":\d", text[span.end :])
    version = _IP_IS_VERSION.search(text[max(0, span.start - 12) : span.start])
    # "Rails 5.2.4.1", "SDK 1.11.68.1"
    small = ip.version == 4 and (max(ip.packed) < 32 or ip.packed[0] == 1 and ip.packed[1] < 32)
    return ip.is_global and (port is not None or not (version or small))


def _personal_email(value: str) -> bool:
    user, _, host = value.casefold().rpartition("@")
    tld = host.rsplit(".", 1)[-1]
    shared = any(part in _GENERIC_USERS for part in (user, *re.split(r"[-_.]", user)))
    return len(tld) > 1 and tld.isalpha() and not shared and not host.startswith("example.")


def technical_spans(text: str, ner: Iterable[Span] = ()) -> list[Span]:
    """PII in a software support ticket.

    Everywhere, code included: emails, credentials, home-directory user names, public IPs and the
    names in git author lines. Outside code only: names (the lexicon must confirm what NER
    found), mentions, phone numbers, card numbers and street addresses. Ticket
    keys, versions, timestamps, plain numbers, private IPs and place names are kept.
    """
    ner = list(ner)
    spans = [
        s
        for s in _whole_spans(_EMAIL_RX, EMAIL, text, 0.95)
        if _personal_email(text[s.start : s.end])
    ]
    for rx in (_URL_USERINFO, _HOME_DIR):
        for s in _group_spans(rx, USERNAME, text, 0.97):
            if not all(w in _GENERIC_USERS for w in text[s.start : s.end].casefold().split(":")):
                spans.append(s)
    for s in _group_spans(_GIT_AUTHOR, PERSON, text, 0.97):
        if not _NOT_A_CALLED_NAME & set(text[s.start : s.end].casefold().split()):
            spans.append(s)
    found = [s for s in ner if s.entity == IP] + _whole_spans(_IPV4, IP, text, 0.95)
    spans += [s for s in found if _public_ip(text, s)]
    for rx in _SECRETS:
        spans += _group_spans(rx, SECRET, text, 0.96)
    # a kept URL shields what is inside it, so leave out those with a login, secret or public IP
    inner = [s.start for s in spans if s.entity in (USERNAME, IP, SECRET)]
    spans += [
        u
        for u in _whole_spans(_URL_RX, URL, text, 0.7)
        if _technical_url_has_pii(text[u.start : u.end])
        or not any(u.start <= i < u.end for i in inner)
    ]

    prose = [n for s in ner if s.entity in _CASED_ENTITIES if (n := _ner_name(text, s))]
    prose += _text_names(text) + _called_names(text) + _mentions(text)
    prose += _whole_spans(_PHONE_FORMATTED, PHONE, text, 0.8)
    prose += _group_spans(_PHONE_LABELLED, PHONE, text, 0.8)
    prose += [s for s in ner if s.entity == CREDIT_CARD and _CARD_BEFORE.search(text[: s.start])]
    prose += [
        s
        for rx in (_ADDRESS, _ADDRESS_FOREIGN)
        for s in _whole_spans(rx, ADDRESS, text, 0.9)
        if "\n" not in text[s.start : s.end]
    ]
    prose = [
        Span(PERSON, s.start, m.end(), s.score)
        if s.entity == PERSON and (m := _SURNAME_PARTICLES.match(text, s.end))
        else s
        for s in prose
    ]
    code = _code_ranges(text)
    return spans + [s for s in prose if all(s.end <= a or s.start >= b for a, b in code)]


def _technical_names(originals: Iterable[tuple[str, str]]) -> re.Pattern[str] | None:
    """Exact-case match of every person name found in the conversation and of its parts."""
    names = {v for entity, v in originals if entity == PERSON}
    names |= {t for v in names for t in _name_tokens(v) if t.casefold() not in TECHNICAL_NAMES}
    if not names:
        return None
    body = "|".join(map(re.escape, sorted(names, key=lambda n: (-len(n), n))))
    return re.compile(rf"(?<![\w./\\@-])(?:{body})(?![\w/\\(=-]|[.:]\w)")


_CASED_ENTITIES = frozenset({PERSON, LOCATION})


def _literal_part(entity: str, v: str, ci_keys: frozenset[str]) -> str:
    """Pattern for one original.

    Case-insensitive for slot-derived values and for values of 4+ characters, except a one-word
    NER name or place found with a capital: that matches any casing except all-lowercase, which
    it matches only when it is a PERSON with a known first name (``known_names``); a place never.
    So "Order" tagged PERSON no longer turns every "order" into a name, while "anna" after "Anna"
    and "BhanuShankar" after "Bhanushankar" are still replaced.
    """
    body = re.escape(v).replace("\\ ", r"\s+")
    norm = _norm(v)
    if norm in ci_keys:
        return f"(?i:{body})"
    if len(v) < 4:
        return body
    one_word = entity in _CASED_ENTITIES and len(v.split()) == 1
    if one_word and v != v.lower() and not (entity == PERSON and norm in known_names()):
        # any casing but the all-lowercase one ("BhanuShankar" still matches "Bhanushankar")
        return f"(?!{re.escape(v.lower())}(?!\\w))(?i:{body})"
    return f"(?i:{body})"


def _literal_regex(
    originals: Iterable[tuple[str, str]], ci_keys: frozenset[str] = frozenset()
) -> re.Pattern[str] | None:
    """Longest-first alternation of ``(entity, value)`` originals, word-bounded; casing rules in
    :func:`_literal_part` (so "us" is not matched everywhere because "US" was a location)."""
    parts = [
        _literal_part(e, v, ci_keys)
        for e, v in sorted(set(originals), key=lambda x: (-len(x[1]), x[1], x[0]))
    ]
    if not parts:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)")


class _Redactor:
    """Pass 2 for one conversation."""

    def __init__(self, det: _Detector, sur: Surrogates, got: _Collected):
        self._det = det
        self._sur = sur
        self._url_has_pii = _technical_url_has_pii if det.technical else _url_has_pii
        self._sweep_spans = technical_spans if det.technical else sweep_spans
        self._entity = {k: e for k, (e, _) in got.originals.items()}
        self._literal = (
            _technical_names(got.originals.values())
            if det.technical
            else _literal_regex(got.originals.values(), frozenset(got.ci_keys))
        )
        self.counts: Counter[str] = Counter()
        self.sweep: Counter[str] = Counter()
        self.self_name = 0

    def __call__(self, text: str, _agent: bool = False) -> str:
        spans = list(self._det.spans(text))
        if self._literal is not None:
            code = _code_ranges(text) if self._det.technical else []
            for m in self._literal.finditer(text):
                if any(a < m.end() and m.start() < b for a, b in code):
                    continue
                ent = PERSON if self._det.technical else self._entity.get(_norm(m.group(0)))
                if ent is not None:
                    spans.append(Span(ent, m.start(), m.end(), LITERAL_SCORE))
        spans = _trim_brands(text, spans)
        text = self._replace(text, resolve(text, spans, self._url_has_pii), count=True)
        return self._sweep(text)

    def _replace(self, text: str, spans: list[Span], *, count: bool) -> str:
        for s in reversed(spans):
            value = text[s.start : s.end]
            if count and self._sur.is_persona(s.entity, value):
                self.self_name += 1
            elif count:
                self.counts[s.entity] += 1
            else:
                self.sweep[s.entity] += 1
            text = text[: s.start] + self._sur.surrogate(s.entity, value) + text[s.end :]
        return text

    def _protected(self, text: str) -> list[tuple[int, int]]:
        out = []
        for sur in self._sur.issued:
            i = text.find(sur)
            while i != -1:
                out.append((i, i + len(sur)))
                i = text.find(sur, i + 1)
        return out

    def _sweep(self, text: str) -> str:
        """Re-redact what is left, except inside surrogates we just wrote."""
        keep = self._protected(text)
        hits = [
            s
            for s in resolve(text, self._sweep_spans(text), self._url_has_pii)
            if all(s.end <= a or s.start >= b for a, b in keep)
        ]
        return self._replace(text, hits, count=False)


def redact_conversation(
    conv: Conversation,
    cfg: RedactConfig,
    *,
    report: RedactReport,
    seed: int,
    analyzer: Analyzer | None = None,
    faker: Faker | None = None,
) -> Conversation:
    """Redact every turn's text and the string values of ``action`` arguments.

    ``seed`` must be the dataset seed (``data.split.seed``). With ``surrogates: false`` spans
    become ``<ENTITY>`` placeholders. ``analyzer`` defaults to Presidio.
    """
    det = _Detector(
        analyzer if analyzer is not None else default_analyzer(),
        technical=conv.source in TECHNICAL_SOURCES,
    )
    got = _collect(conv, det)
    sur = Surrogates(
        faker if faker is not None else _new_faker(),
        seed,
        conv.conversation_id,
        realistic=cfg.surrogates,
        forbidden=_forbidden(got),
        persona_names=frozenset(got.self_names),
        name_kinds=_name_kinds(got),
    )
    red = _Redactor(det, sur, got)
    turns = [_map_turn(t, red) for t in conv.turns]
    report.seen += 1
    if red.counts or red.sweep or red.self_name:
        report.touched += 1
    report.agent_self_name += red.self_name
    for ent, n in red.counts.items():
        report.entities[(conv.source, ent)] += n
    for ent, n in red.sweep.items():
        report.sweep[(conv.source, ent)] += n
    return conv.model_copy(update={"turns": turns, "meta": _redact_answers(conv.meta, red)})


def _redact_answers(meta: dict[str, Any] | None, red: _Redactor) -> dict[str, Any] | None:
    """xLAM gold calls (``meta.answers[*].arguments``) get the same surrogates as the query.

    Without this the original PII reaches the eval reference and no longer matches the query.
    ``meta.tools`` (schemas, no user data) is left alone.
    """
    answers = (meta or {}).get("answers")
    if not isinstance(answers, list):
        return meta
    out: list[Any] = []
    for call in answers:
        if isinstance(call, dict) and "arguments" in call:
            call = {**call, "arguments": _map_value(call["arguments"], red)}
        out.append(call)
    assert meta is not None
    return {**meta, "answers": out}


AnalyzerFactory = Callable[[], Analyzer]
"""Builds an analyzer inside a worker process; must be picklable (a module-level callable)."""

ProgressFn = Callable[[int], None]
"""Called with the number of conversations just finished."""

MAX_CHUNK = 50


def redact_all(
    convs: Iterable[Conversation],
    cfg: RedactConfig,
    *,
    report: RedactReport,
    seed: int,
    analyzer: Analyzer | None = None,
    workers: int = 1,
    analyzer_factory: AnalyzerFactory | None = None,
    on_progress: ProgressFn | None = None,
) -> list[Conversation]:
    """Redact many conversations, in input order.

    ``workers=1`` (or an injected ``analyzer`` instance, which cannot be sent to another process)
    is the serial path: one Faker, one analyzer. With ``workers > 1`` the conversations are split
    over spawned processes, each building its own analyzer once (``analyzer_factory``, default
    :func:`presidio_analyzer`). A surrogate depends only on ``(seed, conversation_id, entity,
    value)``, so the output and the report are identical to the serial path.
    """
    items = list(convs)
    if workers > 1 and analyzer is None and len(items) > 1:
        return _redact_parallel(
            items, cfg, report, seed, workers, analyzer_factory or presidio_analyzer, on_progress
        )
    if workers > 1 and analyzer is not None:
        log.info("redact: injected analyzer instance, running serially")
    if analyzer is not None:
        an = analyzer
    else:
        an = analyzer_factory() if analyzer_factory is not None else default_analyzer()
    fk = _new_faker()
    out: list[Conversation] = []
    for c in items:
        out.append(redact_conversation(c, cfg, report=report, analyzer=an, seed=seed, faker=fk))
        if on_progress:
            on_progress(1)
    return out


# --- parallel path ---------------------------------------------------------------------------

_WORKER: tuple[Analyzer, Faker, RedactConfig, int] | None = None
"""Per-process state of a redaction worker (set by :func:`_init_worker`)."""


THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
"""One thread per worker: ``workers`` processes already use the cores."""

_PR_SET_PDEATHSIG = 1


PARENT_POLL_SECONDS = 1.0


def _set_pdeathsig() -> bool:
    """``prctl(PR_SET_PDEATHSIG, SIGKILL)``; False (and a warning) when it is unavailable."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        rc = int(libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0))
        err = ctypes.get_errno()
    except (OSError, AttributeError) as exc:  # pragma: no cover - no libc prctl
        log.warning("redact worker: prctl unavailable (%s); relying on the parent poll", exc)
        return False
    if rc != 0:
        log.warning("redact worker: prctl(PDEATHSIG) failed (errno %d); relying on the poll", err)
    return rc == 0


def _watch_parent(parent_pid: int, interval: float = PARENT_POLL_SECONDS) -> None:
    """Backstop: exit the worker when it is re-parented (the parent is gone)."""

    def loop() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(1)
            time.sleep(interval)

    threading.Thread(target=loop, name="parent-watch", daemon=True).start()


def _die_with_parent(parent_pid: int) -> None:
    """Exit when the parent dies (SIGKILL, OOM killer), so no worker is orphaned.

    Two layers: ``PR_SET_PDEATHSIG`` (immediate) and a daemon thread polling ``getppid`` about
    once a second (covers a failed or lost prctl). The ``getppid`` check here closes the race where
    the parent died before either was armed.
    """
    _set_pdeathsig()
    if os.getppid() != parent_pid:
        os._exit(1)
    _watch_parent(parent_pid)


def _drop_secrets() -> None:
    """Workers only run the analyzer: they get no Hub token and no MLflow login (inherited env)."""
    for var in [v for v in os.environ if v.startswith("MLFLOW_") or v == "HF_TOKEN"]:
        os.environ.pop(var, None)


def _init_worker(factory: AnalyzerFactory, cfg: RedactConfig, seed: int, parent_pid: int) -> None:
    """Runs once per worker: build the (large) analyzer. Ctrl-C is handled by the parent."""
    global _WORKER
    _die_with_parent(parent_pid)
    _drop_secrets()
    for var in THREAD_ENV:
        os.environ[var] = "1"
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _WORKER = (factory(), _new_faker(), cfg, seed)


def _redact_chunk(chunk: list[Conversation]) -> tuple[list[Conversation], RedactReport]:
    assert _WORKER is not None, "worker not initialised"
    an, fk, cfg, seed = _WORKER
    rep = RedactReport()
    out = [redact_conversation(c, cfg, report=rep, analyzer=an, seed=seed, faker=fk) for c in chunk]
    return out, rep


def _chunks(items: list[Conversation], workers: int) -> list[list[Conversation]]:
    size = max(1, min(MAX_CHUNK, math.ceil(len(items) / (workers * 4))))
    return [items[i : i + size] for i in range(0, len(items), size)]


@contextlib.contextmanager
def _sigterm_as_exit() -> Iterator[None]:
    """Turn SIGTERM into ``SystemExit`` so the ``finally`` blocks kill the workers."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    old = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


def _stop_workers(ex: ProcessPoolExecutor) -> None:
    """Cancel pending work and kill every worker process (no orphans after Ctrl-C or SIGTERM)."""
    # ``_processes`` is private (CPython 3.12: pid -> Process); the executor has no public way to
    # kill its workers. Missing attribute: the PDEATHSIG fallback still ends them with the parent.
    procs = list((getattr(ex, "_processes", None) or {}).values())
    ex.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join(5)
        if p.is_alive():
            p.kill()
            p.join(5)


def _collect_chunks(
    futures: list[Future[tuple[list[Conversation], RedactReport]]],
    chunks: list[list[Conversation]],
    report: RedactReport,
    on_progress: ProgressFn | None,
) -> list[Conversation]:
    out: list[Conversation] = []
    for fut, chunk in zip(futures, chunks, strict=True):  # in submission order: output order
        done, rep = fut.result()
        out.extend(done)
        report.merge(rep)
        if on_progress:
            on_progress(len(chunk))
    return out


def _redact_parallel(
    items: list[Conversation],
    cfg: RedactConfig,
    report: RedactReport,
    seed: int,
    workers: int,
    factory: AnalyzerFactory,
    on_progress: ProgressFn | None,
) -> list[Conversation]:
    chunks = _chunks(items, workers)
    n = min(workers, len(chunks))
    ctx = multiprocessing.get_context("spawn")  # no fork of a process that holds big models
    ex = ProcessPoolExecutor(
        max_workers=n,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(factory, cfg, seed, os.getpid()),
    )
    try:
        with _sigterm_as_exit():
            futures = [ex.submit(_redact_chunk, ch) for ch in chunks]
            out = _collect_chunks(futures, chunks, report, on_progress)
            ex.shutdown(wait=True)
    except BaseException:
        _stop_workers(ex)
        raise
    return out


def sample_for_review(convs: list[Conversation], n: int, *, seed: int) -> list[Conversation]:
    """Seeded random sample of ``n`` redacted conversations for the reviewer check.

    Sorted by id first, so the sample does not depend on input order.
    """
    ordered = sorted(convs, key=lambda c: c.conversation_id)
    return random.Random(seed).sample(ordered, min(n, len(ordered)))


# TODO(M4 4.1): L1 PII-leak check: plant canary strings in a held-out set and assert none
# survives redaction; Presidio re-scan of the published dataset and of model outputs.

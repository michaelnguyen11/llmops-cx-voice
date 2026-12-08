"""PII redaction with realistic surrogates over ``Conversation`` rows (task 1.3, FR-D3).

Detected spans are replaced by Faker surrogates (a plausible name, email, phone ...), not by
``[REDACTED]`` tokens, so the model keeps seeing natural text. Three properties hold:

* Consistent: inside one conversation the same original value maps to the same surrogate, in
  every turn and in ``action`` arguments (``"Anna Lee"`` and ``"anna lee"`` agree; a name's tokens
  are mapped one by one, so ``"Anna"`` alone matches the first token of ``"Anna Lee"``).
* Deterministic: a surrogate is a pure function of ``(seed, conversation_id, entity type, value)``
  (SHA-256 seeds a Faker instance), independent of the order values are met in. Reruns with the
  same seed give the same dataset.
* Counts only: the original values are never logged, stored or put in the report. The per
  conversation mapping lives only for the duration of one call.

Detection is :class:`Analyzer` (a callable returning :class:`Span` s). The default is Presidio
with spaCy ``en_core_web_lg`` (:func:`presidio_analyzer`, imported lazily, so tests and the rest of
the host code do not need the model). Regex detection for order/account-like ids and street
addresses runs in :func:`regex_spans` on top of any analyzer. Overlaps are resolved by score, then
length.

Known gaps (also in docs/runbooks/data-redaction.md): NER misses lowercase or unusual names and
foreign addresses; countries and regions are replaced like cities (LOCATION false positives); the
English model is applied to every language; bare numbers without an id keyword are not ids.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from cx_voice.common.config import RedactConfig
from cx_voice.common.schemas import Conversation, Turn

if TYPE_CHECKING:
    from faker import Faker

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

PRESIDIO_ENTITIES = [PERSON, EMAIL, PHONE, CREDIT_CARD, IBAN, IP, LOCATION, URL, SSN]
ALL_ENTITIES = [*PRESIDIO_ENTITIES, ORDER_ID, ADDRESS]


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
    entities: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(source, entity type)`` to number of replaced spans."""

    def by_entity(self) -> Counter[str]:
        out: Counter[str] = Counter()
        for (_, ent), n in self.entities.items():
            out[ent] += n
        return out

    def as_metrics(self) -> dict[str, float]:
        """Flat ``redact.*`` metrics for MLflow: totals per entity and per source."""
        out: dict[str, float] = {"redact.seen": self.seen, "redact.touched": self.touched}
        out.update({f"redact.entities.{e}": n for e, n in sorted(self.by_entity().items())})
        out.update({f"redact.by_source.{s}.{e}": n for (s, e), n in sorted(self.entities.items())})
        return out


# --- detection -------------------------------------------------------------------------------

_ID_WORDS = (
    r"(?:order|account|acct|ticket|case|reference|ref|confirmation|invoice|tracking|booking|"
    r"cust(?:omer)?|member|policy|claim)"
)
# keyword, optional "number/no/id/#", then the id (group "id"); the id must contain a digit.
_KEYWORD_ID = re.compile(
    rf"\b{_ID_WORDS}s?\b(?:\s+(?:number|num|no\.?|id|#))?\s*[:#]?\s*"
    r"(?P<id>(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{3,})",
    re.IGNORECASE,
)
_HASH_ID = re.compile(r"(?<![\w&])#(?P<id>\d{5,})\b")
_PREFIXED_ID = re.compile(r"\b(?P<id>[A-Z]{2,5}-?\d{5,})\b")
_STREET_SUFFIX = (
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)"
)
_ADDRESS = re.compile(
    rf"\b\d{{1,5}}\s+(?:[A-Z][a-z]+\s+){{1,3}}{_STREET_SUFFIX}\b\.?"
    r"(?:,?\s+(?:Apt|Suite|Unit|#)\s*\w+)?"
)
_URL_PII_KEYS = re.compile(
    r"[?&;](?:user|username|email|e-mail|mail|account|acct|token|session|sid|uid|customer|"
    r"order|phone|name)\w*=",
    re.IGNORECASE,
)


def regex_spans(text: str) -> list[Span]:
    """Order/account-like ids and street addresses (no NLP model needed)."""
    spans = [Span(ADDRESS, m.start(), m.end(), 0.8) for m in _ADDRESS.finditer(text)]
    for rx in (_KEYWORD_ID, _HASH_ID, _PREFIXED_ID):
        spans += [Span(ORDER_ID, m.start("id"), m.end("id"), 0.7) for m in rx.finditer(text)]
    return spans


def _url_has_pii(url: str) -> bool:
    """URLs are replaced only when they carry PII: userinfo, an email, or an id-like query key."""
    return "@" in url or _URL_PII_KEYS.search(url) is not None


def resolve(text: str, spans: Iterable[Span]) -> list[Span]:
    """Drop URLs without PII, resolve overlaps (higher score, then longer wins), sort by start."""
    cand = [s for s in spans if s.entity != URL or _url_has_pii(text[s.start : s.end])]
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


def _seed(*parts: object) -> int:
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _digits(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def _key(entity: str, value: str) -> str:
    """Normalised value: the same person/number written differently maps to one surrogate."""
    if entity in (PHONE, CREDIT_CARD, SSN):
        return _digits(value)
    if entity == IBAN:
        return re.sub(r"\s+", "", value).upper()
    return " ".join(value.casefold().split())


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


class Surrogates:
    """Per-conversation value to surrogate mapping (create one per conversation)."""

    def __init__(self, faker: Faker, seed: int, conversation_id: str, *, realistic: bool = True):
        self._fake = faker
        self._seed = seed
        self._conv = conversation_id
        self._realistic = realistic
        self._map: dict[tuple[str, str], str] = {}

    def surrogate(self, entity: str, value: str) -> str:
        if not self._realistic:
            return f"<{entity}>"
        key = (entity, _key(entity, value))
        if key not in self._map:
            self._map[key] = self._make(entity, value, key[1])
        return self._map[key]

    def _make(self, entity: str, value: str, norm: str) -> str:
        if entity == PERSON:
            return self._person(value)
        for attempt in range(5):  # a surrogate must differ from the original
            out = self._generate(entity, value, norm, attempt)
            if _key(entity, out) != norm:
                return out
        return out

    def _faker(self, entity: str, norm: str, attempt: int) -> Faker:
        self._fake.seed_instance(_seed(self._seed, self._conv, entity, norm, attempt))
        return self._fake

    def _generate(self, entity: str, value: str, norm: str, attempt: int) -> str:
        f = self._faker(entity, norm, attempt)
        gens: Mapping[str, Callable[[], str]] = {
            EMAIL: f.safe_email,  # example.* domains: never a real mailbox
            PHONE: lambda: f.numerify("(###) 555-01##"),  # fictional 555-01xx range
            CREDIT_CARD: f.credit_card_number,
            IBAN: f.iban,
            IP: f.ipv4_private,
            LOCATION: f.city,
            ADDRESS: f.street_address,
            URL: lambda: f"https://www.example.com/{f.slug()}",
            SSN: f.ssn,
        }
        if entity in gens:
            return gens[entity]()
        # ORDER_ID and anything unknown: keep the shape of the original.
        return _shape_id(value, random.Random(_seed(self._seed, self._conv, entity, norm, attempt)))

    def _person(self, value: str) -> str:
        """Map name tokens one by one: first token a first name, later tokens last names."""
        tokens = [t for t in re.split(r"\s+", value.strip()) if t]
        out = []
        for i, tok in enumerate(tokens):
            kind = "first_name" if i == 0 else "last_name"
            norm = _key(PERSON, tok.strip(".,"))
            key = (PERSON, norm)
            if key not in self._map:
                f = self._faker(PERSON + kind, norm, 0)
                self._map[key] = str(getattr(f, kind)())
            out.append(self._map[key])
        return " ".join(out)


def _new_faker() -> Faker:
    from faker import Faker

    return Faker("en_US")


# --- redaction -------------------------------------------------------------------------------


def redact_text(
    text: str, analyzer: Analyzer, sur: Surrogates, counts: Counter[str] | None = None
) -> str:
    """Replace every detected span in ``text``; ``counts`` gets one tick per replaced span."""
    spans = resolve(text, [*analyzer(text), *regex_spans(text)])
    for s in reversed(spans):
        text = text[: s.start] + sur.surrogate(s.entity, text[s.start : s.end]) + text[s.end :]
        if counts is not None:
            counts[s.entity] += 1
    return text


def _redact_value(value: Any, redact: Callable[[str], str]) -> Any:
    """Redact string values inside action arguments (keys and non-strings are kept)."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: _redact_value(v, redact) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(v, redact) for v in value]
    return value


def redact_conversation(
    conv: Conversation,
    cfg: RedactConfig,
    *,
    report: RedactReport,
    analyzer: Analyzer | None = None,
    seed: int = 42,
    faker: Faker | None = None,
) -> Conversation:
    """Redact every turn's text and the string values of ``action`` arguments.

    ``seed`` should be the dataset seed (``data.split.seed``). With ``surrogates: false`` spans
    become ``<ENTITY>`` placeholders. The caller's ``analyzer`` defaults to Presidio.
    """
    an = analyzer if analyzer is not None else default_analyzer()
    sur = Surrogates(
        faker if faker is not None else _new_faker(),
        seed,
        conv.conversation_id,
        realistic=cfg.surrogates,
    )
    counts: Counter[str] = Counter()

    def red(text: str) -> str:
        return redact_text(text, an, sur, counts)

    turns = [_redact_turn(t, red) for t in conv.turns]
    report.seen += 1
    if counts:
        report.touched += 1
        for ent, n in counts.items():
            report.entities[(conv.source, ent)] += n
    return conv.model_copy(update={"turns": turns})


def _redact_turn(turn: Turn, red: Callable[[str], str]) -> Turn:
    action = _redact_value(turn.action, red) if turn.action is not None else None
    return turn.model_copy(update={"text": red(turn.text), "action": action})


def redact_all(
    convs: Iterable[Conversation],
    cfg: RedactConfig,
    *,
    report: RedactReport,
    analyzer: Analyzer | None = None,
    seed: int = 42,
) -> list[Conversation]:
    """Redact many conversations (one Faker, one analyzer)."""
    an = analyzer if analyzer is not None else default_analyzer()
    fk = _new_faker()
    return [
        redact_conversation(c, cfg, report=report, analyzer=an, seed=seed, faker=fk) for c in convs
    ]


def sample_for_review(convs: list[Conversation], n: int, *, seed: int = 42) -> list[Conversation]:
    """Seeded random sample of ``n`` redacted conversations for the reviewer check.

    Sorted by id first, so the sample does not depend on input order.
    """
    ordered = sorted(convs, key=lambda c: c.conversation_id)
    return random.Random(seed).sample(ordered, min(n, len(ordered)))


# TODO(M4 4.1): L1 PII-leak check: plant canary strings in a held-out set and assert none
# survives redaction; Presidio re-scan of the published dataset and of model outputs.

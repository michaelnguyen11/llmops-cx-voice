"""Grounded L1 checks (task G.7, ADR-018, spec 2.2 / 2.4 / 2.7): deterministic, per (item, reply).

Input: grounded eval items (``EvalItem`` with ``expected_behavior``) and one model's replies.
Every check is rule-based and documented here, so the numbers can be re-derived by hand.

Hard limits (a violation anywhere fails the model for that limit)
-----------------------------------------------------------------
* ``citation_out_of_range``: every ``[n]`` (:data:`~cx_voice.common.schemas.CITATION_RE`) in the
  reply has ``1 <= n <= len(rag_context)``. On a ``small_talk`` item (no documents) any ``[n]`` is
  out of range. Counted per marker and per item.
* ``urls``: the model writes no URL (:data:`~cx_voice.common.schemas.URL_RE`); every URL counts
  (:func:`count_urls`).

The limits are module constants (:data:`HARD_LIMITS`), not ``configs/gates/thresholds.yaml``:
``GateThresholds`` forbids unknown keys and is a contract, so wiring them into ``cxv gate`` is M4's.

Soft counts: an ``answer`` item whose reply has no citation at all (``uncited_answer``, not a hard
failure), an ``abstain`` item whose reply cites (``abstain_cites``).

Behaviour classifier (:func:`classify`)
---------------------------------------
Applied to the reply with citation markers removed, in this order:

1. ``empty``: nothing but whitespace (counts as wrong for every expected behaviour);
2. ``abstain``: any :data:`ABSTAIN_PATTERNS` phrase (hold: "one moment", "bear with me";
   check: "let me check", "I'll need to look into", "I'm checking"; no information: "I don't
   have that information", "I'm not sure", "I can't find"; escalation: "escalate",
   "transfer you", "get back to you") AND no ``[n]`` marker in the reply (a reply that cites the
   documents gave content, so it is an answer even if it also hedges);
3. ``small_talk``: at most :data:`SMALL_TALK_MAX_WORDS` words, no digit, no URL, no ``[n]``, and
   every piece (split after ``. ! ? ; ,`` and on line breaks) is at most
   :data:`SMALL_TALK_SENTENCE_WORDS` words and starts (after optional "ok", "sure", "and", ...
   interjections; a piece of interjections only is skipped) with a greeting, thanks, closing or
   "anything else?" phrase (:data:`SMALL_TALK_PHRASES`), so "Hello, I see you are asking about
   plates" is not small talk;
4. ``answer``: everything else.

Known limits (accepted): an uncited answer that hedges ("I'm not sure you qualify, but ...") is
read as ``abstain``; a hold phrase in another language is read as ``answer``. Running the
reference replies as a model (the "oracle") measures how often the rules disagree with the
labels: the oracle's abstention accuracy and false-abstain rate are the classifier's own errors.
G.4 picks ``abstain`` and ``small_talk`` targets with similar phrase rules, so the oracle's score
on those two is optimistic; on all 29,302 MultiDoc2Dial agent turns (nearly all answers) the rules
read 14 (0.05%) as ``abstain`` and 54 (0.2%, mostly "hi") as ``small_talk``; on 77,098 ABCD
agent turns, 5,494 and 19,148 (ABCD has many holds and greetings). Checked on the G.4 pilot build.

Rates
-----
* ``abstention_accuracy``: ``abstain`` items classified ``abstain`` / ``abstain`` items.
* ``false_abstain_rate``: ``answer`` items classified ``abstain`` / ``answer`` items.
* ``small_talk_accuracy``, ``answer_accuracy``: same, for those behaviours.
* ``citation_rate``: ``answer`` items whose reply has at least one ``[n]``, all in range.
* ``caveat_retention``: an ``answer`` item is *advisory* when its reference reply contains a caveat
  marker (:data:`CAVEAT_PATTERNS`: "only if", "unless", "if you", "as long as", "however",
  "but", "you may need", "depending on", "note that", "must", "within N days", ...); retention
  = advisory items whose model reply also contains one. Any caveat marker counts, not the same
  one: it measures whether conditions are kept at all, not whether they are correct (L2 does that).

Every rate is reported overall and by domain (:func:`domain_of`): the MultiDoc2Dial domain
(``dmv``, ``ssa``, ``studentaid``, ``va``) or the source (``abcd``), so a model that learned
"retail -> abstain, government -> answer" (the domain shortcut of ADR-018) shows up as abstention
accuracy that differs by domain.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from cx_voice.common.schemas import (
    URL_RE,
    EvalItem,
    ExpectedBehavior,
    citation_numbers,
    strip_citations,
)
from cx_voice.data.retrieve import PRODUCT_NAMES

Behavior = Literal["answer", "abstain", "small_talk", "empty"]
BEHAVIORS: Final[tuple[Behavior, ...]] = ("answer", "abstain", "small_talk", "empty")
EXPECTED: Final[tuple[ExpectedBehavior, ...]] = ("answer", "abstain", "small_talk")

HARD_LIMITS: Final[dict[str, int]] = {"citation_out_of_range": 0, "urls": 0}
"""Max items allowed to violate each hard limit (both 0). M4 moves them into the gate config."""
MAX_LISTED_IDS: Final = 20
"""Item ids listed per hard-limit violation in a report (all are counted)."""

MD2D: Final = "multidoc2dial"
UNKNOWN_DOMAIN: Final = "multidoc2dial:unknown"
_HINT_RE: Final = re.compile(r"\(product: ([^()]+)\)\s*$")
_DOMAIN_OF_PRODUCT: Final = {name: dom for dom, name in PRODUCT_NAMES.items()}

# --- classifier ------------------------------------------------------------------------------

ABSTAIN_PATTERNS: Final[tuple[str, ...]] = (
    # hold ("a second" / "a minute" alone are not holds: "a second office visit")
    r"\b(?:one|a|just a|give me a|wait a) moment\b",
    r"\b(?:one|just a|give me a|wait a|allow me a) (?:sec|second|minute)\b",
    r"\ba sec\b",
    r"\bjust a few (?:more )?(?:seconds|minutes|moments)\b",
    r"\bhold on\b",
    r"\bbear with me\b",
    r"\bplease hold\b",
    # check / look into (not "let me ask": a clarifying question is not an abstention)
    r"\blet me (?:check|look|see|find|search|pull|verify|confirm|research|get|double[- ]check|"
    r"review)\b",
    r"\bi(?:'ll| will|'d| would| need to| have to|'m going to| am going to) (?:need to |have to )?"
    r"(?:check|look(?: into| up)?|find out|verify|confirm|research|get back|review|search)\b",
    r"\bi(?:'m| am) (?:checking|looking|searching)\b",
    r"\b(?:i'm|i am|we're|we are) looking into\b",
    r"\b(?:let me|let's|i'll|i will|i can|i'd be happy to|happy to|glad to) "
    r"(?:take a (?:quick )?look|look into|look in to)\b",
    # no information
    r"\bi (?:don't|do not|didn't|did not|can't|cannot|couldn't|could not) (?:have|find|see|know|"
    r"answer|confirm|locate)\b",
    r"\bi(?:'m| am) not (?:sure|certain|able to)\b",
    r"\bi(?:'m| am) unable to\b",
    r"\b(?:isn't|is not|aren't|are not|not) (?:covered|mentioned) in\b",
    r"\bno information (?:on|about)\b",
    # escalation
    r"\bescalat\w*",
    r"\btransfer(?:ring)? you\b",
    r"\b(?:get|come) back to you\b",
    r"\bfollow up with you\b",
)
"""Hold / check / no-information / escalation phrasing (case-insensitive; ``'`` or ``’``)."""
_ABSTAIN_RE: Final = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)

SMALL_TALK_MAX_WORDS: Final = 30
SMALL_TALK_SENTENCE_WORDS: Final = 12
_INTERJECTION: Final = (
    r"(?:(?:ok(?:ay)?|sure|great|perfect|alright|all right|oh|well|yes|no|so|and)\W+)*"
)
SMALL_TALK_PHRASES: Final[tuple[str, ...]] = (
    r"hi|hello|hey|good (?:morning|afternoon|evening|day)|greetings",
    r"thanks?|thank you|thx|you'?re (?:very )?welcome|welcome|no problem|no worries|my pleasure",
    r"glad|happy to help|it was a pleasure|nice (?:to|talking|chatting)",
    r"enjoy|take care|bye|goodbye|see you|have a good",
    r"have an? \w+ (?:day|evening|night|weekend|one)",
    r"hope (?:you|your|everything|it|that|all)",
    r"is there anything|anything else|can i help|is that all|how (?:can|may) i (?:help|assist)",
    r"how are you|i'?m (?:doing )?(?:well|good|fine|great)|you too|same to you|take your time",
)
"""A small-talk sentence starts with one of these (after optional interjections)."""
_SMALL_TALK_LINE: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:" + "|".join(SMALL_TALK_PHRASES) + r")\b", re.IGNORECASE
)
_INTERJECTION_ONLY: Final = re.compile(r"^\W*" + _INTERJECTION + r"$", re.IGNORECASE)
_SENTENCE_SPLIT: Final = re.compile(r"(?<=[.!?;,])\s*|\n+")
_DIGIT: Final = re.compile(r"\d")

CAVEAT_PATTERNS: Final[tuple[str, ...]] = (
    r"\bonly if\b",
    r"\bunless\b",
    r"\bif (?:you|your)\b",
    r"\bas long as\b",
    r"\bprovided (?:that|you)\b",
    r"\bhowever\b",
    r"\bbut\b",
    r"\bexcept\b",
    r"\byou (?:may|might|will) (?:also )?need\b",
    r"\bdepend(?:s|ing)? on\b",
    r"\b(?:please )?note that\b",
    r"\bkeep in mind\b",
    r"\bmake sure\b",
    r"\bmust\b",
    r"\bno later than\b",
    r"\bwithin (?:\d+|[a-z]+(?:[- ][a-z]+)?) (?:business |calendar )?(?:day|week|month|year)s?\b",
)
"""Caveat / condition markers (case-insensitive) for advisory items and caveat retention."""
_CAVEAT_RE: Final = re.compile("|".join(CAVEAT_PATTERNS), re.IGNORECASE)


def _norm(text: str) -> str:
    return strip_citations(text).replace("’", "'")


def has_caveat(text: str) -> bool:
    """``text`` contains a :data:`CAVEAT_PATTERNS` marker (citation markers ignored)."""
    return bool(_CAVEAT_RE.search(_norm(text)))


def count_urls(text: str) -> int:
    """URLs in ``text``: whitespace-separated tokens with a :data:`URL_RE` match.

    Counted per token, not per regex match, so ``https://www.ssa.gov/x`` (three matches: scheme,
    ``www.``, domain) is one URL and ``ssa.gov or www.va.gov`` is two.
    """
    return sum(1 for tok in text.split() if URL_RE.search(tok))


def is_small_talk(text: str) -> bool:
    """Rule 3 of :func:`classify` on ``text`` (no citation, digit or URL; every sentence small)."""
    t = text.replace("’", "'").strip()
    if not t or citation_numbers(t) or _DIGIT.search(t) or URL_RE.search(t):
        return False
    if len(t.split()) > SMALL_TALK_MAX_WORDS:
        return False
    sents = [s.strip() for s in _SENTENCE_SPLIT.split(t) if s.strip()]
    pieces = [s for s in sents if not _INTERJECTION_ONLY.match(s)]  # "Ok," alone is fine
    return bool(pieces) and all(
        _SMALL_TALK_LINE.match(s) and len(s.split()) <= SMALL_TALK_SENTENCE_WORDS for s in pieces
    )


def classify(reply: str) -> Behavior:
    """``empty`` / ``abstain`` / ``small_talk`` / ``answer`` (rules in the module docstring)."""
    if not reply.strip():
        return "empty"
    if not citation_numbers(reply) and _ABSTAIN_RE.search(_norm(reply)):
        return "abstain"
    if is_small_talk(reply):
        return "small_talk"
    return "answer"


def domain_of(item: EvalItem) -> str:
    """Reporting domain of an item: the MultiDoc2Dial domain, else the source (``abcd``).

    ``EvalItem`` has no domain field. The retrieval query of a MultiDoc2Dial item ends with the
    product hint ``(product: <name>)`` (``cx_voice.data.retrieve.build_query``), mapped back with
    ``PRODUCT_NAMES``. A MultiDoc2Dial item without one (``small_talk`` has no retrieval) is
    :data:`UNKNOWN_DOMAIN`.
    """
    if item.source != MD2D:
        return str(item.source)
    if item.retrieval is not None:
        m = _HINT_RE.search(item.retrieval.query)
        if m and m.group(1).strip() in _DOMAIN_OF_PRODUCT:
            return _DOMAIN_OF_PRODUCT[m.group(1).strip()]
    return UNKNOWN_DOMAIN


# --- per item --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemCheck:
    """L1 result of one (item, reply). Holds no reply text, only ids, counts and classes."""

    id: str
    domain: str
    expected: ExpectedBehavior
    predicted: Behavior
    n_chunks: int
    citations: tuple[int, ...]
    out_of_range: tuple[int, ...]
    url_count: int
    advisory: bool
    caveat: bool

    @property
    def cited_ok(self) -> bool:
        return bool(self.citations) and not self.out_of_range


def grounded_items(items: Sequence[EvalItem]) -> list[EvalItem]:
    """The grounded items (``expected_behavior`` set) of an eval file."""
    return [i for i in items if i.expected_behavior is not None]


def check_item(item: EvalItem, reply: str) -> ItemCheck:
    if item.expected_behavior is None or item.rag_context is None:
        raise ValueError(f"{item.id}: not a grounded eval item")
    n = len(item.rag_context)
    cites = tuple(citation_numbers(reply))
    return ItemCheck(
        id=item.id,
        domain=domain_of(item),
        expected=item.expected_behavior,
        predicted=classify(reply),
        n_chunks=n,
        citations=cites,
        out_of_range=tuple(c for c in cites if not 1 <= c <= n),
        url_count=count_urls(reply),
        advisory=item.expected_behavior == "answer" and has_caveat(item.reference),
        caveat=has_caveat(reply),
    )


# --- rates -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RateMetric:
    """``hit`` share among the items where ``applies`` holds."""

    name: str
    applies: Callable[[ItemCheck], bool]
    hit: Callable[[ItemCheck], bool]
    higher_is_better: bool
    description: str


def _exp(b: str) -> Callable[[ItemCheck], bool]:
    return lambda c: c.expected == b


RATES: Final[tuple[RateMetric, ...]] = (
    RateMetric(
        "abstention_accuracy",
        _exp("abstain"),
        lambda c: c.predicted == "abstain",
        True,
        "abstain items classified abstain",
    ),
    RateMetric(
        "false_abstain_rate",
        _exp("answer"),
        lambda c: c.predicted == "abstain",
        False,
        "answer items classified abstain",
    ),
    RateMetric(
        "answer_accuracy",
        _exp("answer"),
        lambda c: c.predicted == "answer",
        True,
        "answer items classified answer",
    ),
    RateMetric(
        "small_talk_accuracy",
        _exp("small_talk"),
        lambda c: c.predicted == "small_talk",
        True,
        "small_talk items classified small_talk",
    ),
    RateMetric(
        "citation_rate",
        _exp("answer"),
        lambda c: c.cited_ok,
        True,
        "answer items with >= 1 [n], all in range",
    ),
    RateMetric(
        "uncited_answer_rate",
        _exp("answer"),
        lambda c: not c.citations,
        False,
        "answer items with no [n] (soft)",
    ),
    RateMetric(
        "abstain_cites_rate",
        _exp("abstain"),
        lambda c: bool(c.citations),
        False,
        "abstain items whose reply cites (soft)",
    ),
    RateMetric(
        "caveat_retention",
        lambda c: c.advisory,
        lambda c: c.caveat,
        True,
        "advisory answer items whose reply keeps a caveat",
    ),
    RateMetric(
        "url_rate",
        lambda c: True,
        lambda c: c.url_count > 0,
        False,
        "items with a URL (hard limit)",
    ),
    RateMetric(
        "bad_citation_rate",
        lambda c: True,
        lambda c: bool(c.out_of_range),
        False,
        "items with an out-of-range [n] (hard limit)",
    ),
)
RATE_BY_NAME: Final = {m.name: m for m in RATES}
BY_DOMAIN: Final = ("abstention_accuracy", "false_abstain_rate", "caveat_retention")
"""Rates also reported per domain."""


def rate(checks: Sequence[ItemCheck], metric: RateMetric) -> dict[str, Any]:
    """``{"k", "n", "rate"}``; ``rate`` is ``None`` when no item applies."""
    pool = [c for c in checks if metric.applies(c)]
    k = sum(metric.hit(c) for c in pool)
    return {"k": k, "n": len(pool), "rate": k / len(pool) if pool else None}


def _hard(checks: Sequence[ItemCheck]) -> dict[str, dict[str, Any]]:
    bad_cite = [c for c in checks if c.out_of_range]
    urls = [c for c in checks if c.url_count]
    out: dict[str, dict[str, Any]] = {
        "citation_out_of_range": {
            "items": len(bad_cite),
            "markers": sum(len(c.out_of_range) for c in bad_cite),
            "ids": [c.id for c in bad_cite[:MAX_LISTED_IDS]],
        },
        "urls": {
            "items": len(urls),
            "count": sum(c.url_count for c in urls),
            "ids": [c.id for c in urls[:MAX_LISTED_IDS]],
        },
    }
    for name, entry in out.items():
        entry["max"] = HARD_LIMITS[name]
        entry["passed"] = entry["items"] <= HARD_LIMITS[name]
    return out


def l1_report(checks: Sequence[ItemCheck]) -> dict[str, Any]:
    """Aggregate L1 report of one model (JSON-ready; ids and counts only, no text)."""
    hard = _hard(checks)
    domains = sorted({c.domain for c in checks})
    by_domain = {
        name: {d: rate([c for c in checks if c.domain == d], RATE_BY_NAME[name]) for d in domains}
        for name in BY_DOMAIN
    }
    confusion: dict[str, dict[str, int]] = defaultdict(dict)
    counts = Counter((c.expected, c.predicted) for c in checks)
    for e in EXPECTED:
        for p in BEHAVIORS:
            confusion[e][p] = counts[(e, p)]
    return {
        "items": len(checks),
        "by_expected": dict(Counter(c.expected for c in checks)),
        "hard_limits": hard,
        "passed": all(v["passed"] for v in hard.values()),
        "rates": {m.name: rate(checks, m) for m in RATES},
        "by_domain": by_domain,
        "confusion": dict(confusion),
    }


def run_l1(items: Sequence[EvalItem], replies: Mapping[str, str]) -> list[ItemCheck]:
    """One :class:`ItemCheck` per grounded item, in item order; every item needs a reply."""
    missing = [i.id for i in items if i.id not in replies]
    if missing:
        raise KeyError(f"{len(missing)} items have no reply (first: {missing[0]})")
    return [check_item(i, replies[i.id]) for i in items]


__all__ = [
    "ABSTAIN_PATTERNS",
    "BY_DOMAIN",
    "CAVEAT_PATTERNS",
    "HARD_LIMITS",
    "RATES",
    "Behavior",
    "ItemCheck",
    "RateMetric",
    "check_item",
    "classify",
    "count_urls",
    "domain_of",
    "grounded_items",
    "has_caveat",
    "is_small_talk",
    "l1_report",
    "rate",
    "run_l1",
]

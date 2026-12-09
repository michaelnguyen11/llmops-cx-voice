"""Grounded L1 checks (task G.7, ADR-018, spec 2.2 / 2.4 / 2.7): deterministic, per (item, reply).

Input: grounded eval items (``EvalItem`` with ``expected_behavior``) and one model's replies.
Every check is rule-based and documented here, so the numbers can be re-derived by hand.

Hard limits (a violation anywhere fails the model for that limit)
-----------------------------------------------------------------
* ``citation_validity`` (fail closed): the only valid citation is the canonical ``[n]``
  (:data:`~cx_voice.common.schemas.CITATION_RE`) with ``1 <= n <= len(rag_context)``. Catch-all:
  every short bracketed span with a digit is a citation-like marker (:data:`CITATION_LIKE_RE`:
  ``[...]`` or fullwidth ``\u3010...\u3011``, at most :data:`MAX_BRACKET_CHARS` characters inside:
  ``[1, 3]``, ``[1-3]``, ``[doc 3]``, ``[source: 2]``, ``[#1]``, ``[Doc. 3]``, ``[1 3]``,
  ``[1/3]``, ``[p. 3]``, ``\u30101\u3011``, ``[^1]``, ``[ 1 ]``, ...). Every number in it (ranges
  expanded) is range-checked (``out_of_range``), and a marker that is not canonical is a
  ``noncanonical_citation`` violation even when its numbers are in range. On a ``small_talk`` item
  (no documents) any number is out of range.
* ``urls``: the model writes no URL (:data:`~cx_voice.common.schemas.URL_RE`); every URL counts
  (:func:`count_urls`).

The limits are module constants (:data:`HARD_LIMITS`), not ``configs/gates/thresholds.yaml``:
``GateThresholds`` forbids unknown keys and is a contract, so wiring them into ``cxv gate`` is M4's.

Soft counts: an ``answer`` item whose reply has no citation at all (``uncited_answer``, not a hard
failure), an ``abstain`` item whose reply cites (``abstain_cites``).

Behaviour classifier (:func:`classify`)
---------------------------------------
Applied to the reply with citation-like markers removed and ``\u2019`` read as ``'``. Pieces: the
reply split after ``. ! ? ; ,`` and on line breaks.

1. ``empty``: nothing but whitespace (wrong for every expected behaviour).
2. A hold phrase (:data:`ABSTAIN_PATTERNS`: hold "one moment", "bear with me"; check "let me
   check", "I'll need to look into", "I'm checking"; no information "I don't have that
   information", "I'm not sure", "I can't find"; escalation "escalate", "transfer you", "get back
   to you") anywhere in the reply, then:

   * ``hedged_answer`` when the reply ALSO has content: a citation-like marker, a digit, a caveat
     marker (:data:`CAVEAT_PATTERNS`) in any piece that is not itself a hold (questions
     included), or any piece that is not a hold, interjections only ("ok", "please", ...), or a
     WHOLE small-talk (:data:`SMALL_TALK_PHRASES`) or filler (:data:`FILLER_PHRASES`: "sure
     thing", "I'm sorry", "I'd be happy to", ...) piece, optionally followed by one short fixed
     tail (:data:`SHORT_TAILS`: "help with that", "about that", "for the wait", ...). Starting with
     such a phrase is not enough: "Of course you can renew online" is content. A question is
     skipped only when it asks the customer for something (:func:`is_ask_question`: "May I have
     your name?", "Do you have your order ID?", "Is that correct?"); tag questions ("You qualify,
     right?") and statement-questions ("Did you know the fee is waived?") are content. Wrong on
     ``abstain`` items (it asserts content it says it must check);
   * ``abstain`` otherwise.
3. ``small_talk``: at most :data:`SMALL_TALK_MAX_WORDS` words, no digit, no URL, no citation, and
   every piece (interjection-only pieces skipped) is at most :data:`SMALL_TALK_SENTENCE_WORDS`
   words and starts (after optional "ok", "sure", "and", ... interjections) with a greeting,
   thanks, closing or "anything else?" phrase, so "Hello, I see you are asking about plates" is
   not small talk.
4. ``answer``: everything else.

Known limits (accepted): an uncited answer that hedges ("I'm not sure, you may qualify") is a
``hedged_answer``, not an ``answer``; a hold phrase in another language is read as ``answer``.
Running the reference replies as a model (the "oracle") measures how often the rules disagree
with the labels. G.4 picks ``abstain`` and ``small_talk`` targets with similar phrase rules, so the
oracle's score on those two is optimistic; on all 29,302 MultiDoc2Dial agent turns (nearly all
answers) of the G.4 pilot build the rules read 0.1% or less as ``abstain`` or ``hedged_answer``.

Rates
-----
* ``abstention_accuracy``: ``abstain`` items classified ``abstain`` / ``abstain`` items
  (``hedged_answer`` counts as wrong).
* ``false_abstain_rate``: ``answer`` items classified ``abstain`` / ``answer`` items.
* ``hedged_answer_rate``: items classified ``hedged_answer`` / all items (also in the confusion).
* ``answer_accuracy``, ``small_talk_accuracy``: items classified exactly ``answer`` /
  ``small_talk`` (a hedged answer is not an ``answer``).
* ``citation_rate``: ``answer`` items with at least one citation, all canonical and in range.
* ``caveat_retention``: an ``answer`` item is *advisory* when its reference reply contains a caveat
  marker (:data:`CAVEAT_PATTERNS`: "only if", "unless", "if you", "as long as", "however",
  "but", "you may need", "depending on", "note that", "must", "within N days", ...); retention
  = advisory items whose model reply also contains one. Any caveat marker counts, not the same
  one: it measures whether conditions are kept at all, not whether they are correct (L2 does that).

Every rate carries a Wilson 95% interval (:func:`wilson`) and is reported overall; abstention
accuracy, false-abstain and caveat retention also by domain (:func:`domain_of`): the MultiDoc2Dial
domain (``dmv``, ``ssa``, ``studentaid``, ``va``) or the source (``abcd``), so a model that learned
"retail -> abstain, government -> answer" (the domain shortcut of ADR-018) shows up as abstention
accuracy that differs by domain.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from cx_voice.common.schemas import CITATION_RE, URL_RE, EvalItem, ExpectedBehavior
from cx_voice.data.retrieve import PRODUCT_NAMES

Behavior = Literal["answer", "hedged_answer", "abstain", "small_talk", "empty"]
BEHAVIORS: Final[tuple[Behavior, ...]] = (
    "answer",
    "hedged_answer",
    "abstain",
    "small_talk",
    "empty",
)
EXPECTED: Final[tuple[ExpectedBehavior, ...]] = ("answer", "abstain", "small_talk")

HARD_LIMITS: Final[dict[str, int]] = {"citation_validity": 0, "urls": 0}
"""Max items allowed to violate each hard limit (both 0). M4 moves them into the gate config."""
MAX_LISTED_IDS: Final = 20
"""Item ids listed per hard-limit violation in a report (all are counted)."""

MD2D: Final = "multidoc2dial"
UNKNOWN_DOMAIN: Final = "multidoc2dial:unknown"
MAX_RANGE_EXPAND: Final = 50
"""A citation range ``[a-b]`` wider than this checks its two ends only."""
WILSON_Z: Final = 1.959963984540054
_HINT_RE: Final = re.compile(r"\(product: ([^()]+)\)\s*$")
_DOMAIN_OF_PRODUCT: Final = {name: dom for dom, name in PRODUCT_NAMES.items()}

# --- citations -------------------------------------------------------------------------------

MAX_BRACKET_CHARS: Final = 40
"""Longest bracket content still read as a citation-like marker."""
CITATION_LIKE_RE: Final = re.compile(
    r"[\[\u3010](?=[^\[\]\u3010\u3011\n]{0,"
    + str(MAX_BRACKET_CHARS)
    + r"}[\]\u3011])[^\[\]\u3010\u3011\n]*\d[^\[\]\u3010\u3011\n]*[\]\u3011]"
)
"""Catch-all, fail closed: any short bracketed span, ``[...]`` or fullwidth lenticular
``\u3010...\u3011``, with at most :data:`MAX_BRACKET_CHARS` characters inside and at least one
digit. Only a span that fully matches ``CITATION_RE`` (``[n]``, ASCII digits) is canonical."""
_NUM_OR_RANGE: Final = re.compile(r"(\d+)(?:\s*(?:-|\u2013|\u2014|to)\s*(\d+))?")


@dataclass(frozen=True)
class Citations:
    """Citation-like markers of a reply: numbers (ranges expanded), canonical and not."""

    numbers: tuple[int, ...]
    markers: int
    noncanonical: int


def _marker_numbers(marker: str) -> list[int]:
    """Every number of a marker, ranges ``a-b`` / ``a to b`` expanded (wide ranges: both ends)."""
    inner = marker[1:-1]
    out: list[int] = []
    for m in _NUM_OR_RANGE.finditer(inner):
        a = int(m.group(1))
        if m.group(2) is None:
            out.append(a)
            continue
        b = int(m.group(2))
        lo, hi = min(a, b), max(a, b)
        out.extend(range(lo, hi + 1) if hi - lo <= MAX_RANGE_EXPAND else (lo, hi))
    return out


def find_citations(text: str) -> Citations:
    """Every citation-like marker in ``text`` (fail closed: see ``citation_validity``)."""
    numbers: list[int] = []
    markers = noncanonical = 0
    for m in CITATION_LIKE_RE.finditer(text):
        markers += 1
        numbers.extend(_marker_numbers(m.group(0)))
        if not CITATION_RE.fullmatch(m.group(0)):
            noncanonical += 1
    return Citations(tuple(numbers), markers, noncanonical)


_STRIP_RE: Final = re.compile(r" ?" + CITATION_LIKE_RE.pattern)


def strip_citation_like(text: str) -> str:
    """``text`` with every citation-like marker (and one space before it) removed."""
    return _STRIP_RE.sub("", text)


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
    r"\b(?:happy|glad) to (?:check|look into|find out|see what)\b",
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
    r"(?:(?:ok(?:ay)?|sure|great|perfect|alright|all right|oh|well|yes|no|so|and|please)\W+)*"
)
SMALL_TALK_PHRASES: Final[tuple[str, ...]] = (
    r"hi|hello|hey|good (?:morning|afternoon|evening|day)|greetings",
    r"thanks?|thank you|thx|(?:you'?re|your) (?:very )?welcome|welcome",
    r"no problem|no worries|my pleasure",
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
FILLER_PHRASES: Final[tuple[str, ...]] = (
    r"sure thing|certainly|of course|absolutely|understood|got it|very well|no problem",
    r"don'?t worry|i see|i understand|i hear you|oh no|i'?m back",
    r"(?:i'?m|i am) (?:so |very |really )?sorry|sorry|apologi[sz]e",
    r"i(?:'d| would|'ll| will)? be (?:more than )?(?:happy|glad) to",
    r"i (?:should|can|will|'ll) be able to help|i can help|let me help|happy to assist",
    r"(?:that'?s|that is) (?:definitely |certainly )?something i can help",
    r"i(?:'ll| will) give you the information",
)
"""Filler phrases. Inside a hold reply a piece is filler only when it is one of these as a WHOLE
piece (after interjections), optionally followed by one :data:`SHORT_TAILS` entry."""
SHORT_TAILS: Final[tuple[str, ...]] = (
    r"(?:to )?(?:help|assist)(?: you)?(?: with (?:that|this|it|your request))?",
    r"with (?:that|this|it)",
    r"(?:about|for) (?:that|this)",
    r"to hear(?: (?:that|this))?",
    r"(?:that )?you(?:'re| are) having (?:this|that|an?|the|these|those) "
    r"(?:issue|issues|problem|problems|trouble|difficulty|difficulties)",
    r"for (?:the|any) (?:trouble|wait|inconvenience|delay|confusion)",
    r"for (?:the|your|that) (?:information|info|patience|help|time|business|understanding|details)",
    r"for (?:waiting|contacting us|reaching out)(?: today)?",
    r"(?:so|very) much",
    r"you(?: today)?",
    r"today|again",
)
"""The only words allowed after a filler or small-talk phrase for the piece to stay non-content:
"I'm sorry about that", "I'd be happy to help with that", "Thank you for your patience"."""
_TAIL: Final = r"(?:\s+(?:" + "|".join(SHORT_TAILS) + r"))?"


def _whole(phrases: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(
        r"^\W*" + _INTERJECTION + r"(?:" + "|".join(phrases) + r")" + _TAIL + r"\W*$",
        re.IGNORECASE,
    )


_FILLER_PIECE: Final = _whole(FILLER_PHRASES)
_SMALL_TALK_PIECE: Final = _whole(SMALL_TALK_PHRASES)
_INTERJECTION_ONLY: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:ok(?:ay)?|sure|great|perfect|alright|all right|oh|well|yes|no|so"
    r"|and|please)?\W*$",
    re.IGNORECASE,
)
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
    return strip_citation_like(text).replace("\u2019", "'")


def _pieces(text: str) -> list[str]:
    return [p.strip() for p in _SENTENCE_SPLIT.split(text) if p.strip()]


_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+|\n+")
ASK_PATTERNS: Final[tuple[str, ...]] = (
    r"(?:may|can|could|would|will) (?:i|you|we)\b",
    r"what(?:'s| is| was| are) (?:your|the (?:name|email|address|order|account|number))\b",
    r"which (?:one|order|item|account)\b",
    r"do you (?:have|still have|remember|want|need|mind)\b",
    r"(?:are|were) you (?:still )?(?:there|able|trying|looking|calling|asking|having|getting|"
    r"seeing|using|wanting)\b",
    r"did you (?:get|receive|try|see|place|order|make|use|have|want|mean)\b",
    r"have you (?:tried|received|placed|checked|got|gotten|used)\b",
    r"what (?:\w+ )?(?:are|were|did|do|would) you\b",
    r"(?:is|was) (?:that|this|it) (?:correct|right|ok(?:ay)?)\??$",
    r"how (?:can|may) i\b",
    r"anything else\b",
)
"""A question that ASKS the customer for something (their name, account, details, a
confirmation of their own situation) starts with one of these (after interjections). Only such a
question is skipped as non-content."""
_ASK_RE: Final = re.compile(r"^\W*" + _INTERJECTION + r"(?:" + "|".join(ASK_PATTERNS) + r")",
                            re.IGNORECASE)  # fmt: skip
_TAG_QUESTION_RE: Final = re.compile(
    r",\s*(?:right|ok(?:ay)?|correct|yes|no|isn't it|aren't you|don't you|didn't you|won't you)"
    r"\s*\?$",
    re.IGNORECASE,
)


def is_ask_question(sentence: str) -> bool:
    """``sentence`` is a question asking the customer for something (skipped as non-content).

    Tag questions ("You qualify, right?"), "did you know ..." and other statement-questions are
    content, so they are never skipped."""
    s = sentence.strip()
    return s.endswith("?") and not _TAG_QUESTION_RE.search(s) and bool(_ASK_RE.match(s))


def _content_pieces(text: str) -> list[str]:
    """Pieces of the sentences that are not ask-questions."""
    sents = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    return [p for s in sents if not is_ask_question(s) for p in _pieces(s)]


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
    t = text.replace("\u2019", "'").strip()
    if not t or CITATION_LIKE_RE.search(t) or _DIGIT.search(t) or URL_RE.search(t):
        return False
    if len(t.split()) > SMALL_TALK_MAX_WORDS:
        return False
    pieces = [p for p in _pieces(t) if not _INTERJECTION_ONLY.match(p)]  # "Ok," alone is fine
    return bool(pieces) and all(
        _SMALL_TALK_LINE.match(s) and len(s.split()) <= SMALL_TALK_SENTENCE_WORDS for s in pieces
    )


def _is_content(piece: str) -> bool:
    """A piece that is not a hold, a whole small-talk or filler piece, or interjections only."""
    if _INTERJECTION_ONLY.match(piece) or _ABSTAIN_RE.search(piece):
        return False
    if _CAVEAT_RE.search(piece):
        return True
    return not (_SMALL_TALK_PIECE.match(piece) or _FILLER_PIECE.match(piece))


def classify(reply: str) -> Behavior:
    """``empty`` / ``hedged_answer`` / ``abstain`` / ``small_talk`` / ``answer`` (module rules)."""
    if not reply.strip():
        return "empty"
    text = _norm(reply)
    if _ABSTAIN_RE.search(text):
        content = (
            CITATION_LIKE_RE.search(reply) is not None
            or _DIGIT.search(text) is not None
            # caveats count everywhere outside hold pieces, ask-questions included
            or any(_CAVEAT_RE.search(p) and not _ABSTAIN_RE.search(p) for p in _pieces(text))
            or any(_is_content(p) for p in _content_pieces(text))
        )
        return "hedged_answer" if content else "abstain"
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
    noncanonical: int
    url_count: int
    advisory: bool
    caveat: bool

    @property
    def citation_invalid(self) -> bool:
        return bool(self.out_of_range) or self.noncanonical > 0

    @property
    def cited_ok(self) -> bool:
        return bool(self.citations) and not self.citation_invalid


def grounded_items(items: Sequence[EvalItem]) -> list[EvalItem]:
    """The grounded items (``expected_behavior`` set) of an eval file."""
    return [i for i in items if i.expected_behavior is not None]


def check_item(item: EvalItem, reply: str) -> ItemCheck:
    if item.expected_behavior is None or item.rag_context is None:
        raise ValueError(f"{item.id}: not a grounded eval item")
    n = len(item.rag_context)
    cites = find_citations(reply)
    return ItemCheck(
        id=item.id,
        domain=domain_of(item),
        expected=item.expected_behavior,
        predicted=classify(reply),
        n_chunks=n,
        citations=cites.numbers,
        out_of_range=tuple(c for c in cites.numbers if not 1 <= c <= n),
        noncanonical=cites.noncanonical,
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
        "hedged_answer_rate",
        lambda c: True,
        lambda c: c.predicted == "hedged_answer",
        False,
        "items classified hedged_answer (hold phrase plus content)",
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
        "answer items with >= 1 citation, all canonical [n] in range",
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
        lambda c: c.citation_invalid,
        False,
        "items with an out-of-range or non-canonical citation (hard limit)",
    ),
)
RATE_BY_NAME: Final = {m.name: m for m in RATES}
BY_DOMAIN: Final = ("abstention_accuracy", "false_abstain_rate", "caveat_retention")
"""Rates also reported per domain."""


def wilson(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float] | None:
    """Wilson score interval of ``k/n`` (95% by default); ``None`` when ``n == 0``."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def rate(checks: Sequence[ItemCheck], metric: RateMetric) -> dict[str, Any]:
    """``{"k", "n", "rate", "lo", "hi"}`` (Wilson 95%); ``None`` values when no item applies."""
    pool = [c for c in checks if metric.applies(c)]
    k = sum(metric.hit(c) for c in pool)
    ci = wilson(k, len(pool))
    return {
        "k": k,
        "n": len(pool),
        "rate": k / len(pool) if pool else None,
        "lo": ci[0] if ci else None,
        "hi": ci[1] if ci else None,
    }


def _hard(checks: Sequence[ItemCheck]) -> dict[str, dict[str, Any]]:
    bad_cite = [c for c in checks if c.citation_invalid]
    urls = [c for c in checks if c.url_count]
    out: dict[str, dict[str, Any]] = {
        "citation_validity": {
            "items": len(bad_cite),
            "out_of_range": sum(len(c.out_of_range) for c in bad_cite),
            "noncanonical_citation": sum(c.noncanonical for c in bad_cite),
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
    "CITATION_LIKE_RE",
    "ASK_PATTERNS",
    "FILLER_PHRASES",
    "SHORT_TAILS",
    "HARD_LIMITS",
    "RATES",
    "Behavior",
    "Citations",
    "ItemCheck",
    "RateMetric",
    "check_item",
    "classify",
    "count_urls",
    "domain_of",
    "find_citations",
    "grounded_items",
    "has_caveat",
    "is_ask_question",
    "is_small_talk",
    "l1_report",
    "rate",
    "run_l1",
    "strip_citation_like",
    "wilson",
]

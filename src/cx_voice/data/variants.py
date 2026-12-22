"""Variants stage of the grounded build (G.4, ADR-018): grounded, not_covered, small_talk rows.

Runs after ``label`` (G.3). Input: the MultiDoc2Dial conversations with ``meta.retrieval`` (G.2) and
``meta.grounding_labels`` (G.3), the retrieved chunk store, and the ``filler_source`` (ABCD)
conversations of the plain build after clean / redact / de-macro (/ score): the same in-memory list
the plain format reads, never a second load. Output: rows for ``grounded/sft/{train,test}.jsonl``,
``grounded/opsd/voice.jsonl`` and ``grounded/eval/eval-grounded-vE.jsonl`` plus a manifest.

Targets are real human agent text. Claude only labelled the chunks (G.3); nothing here writes
text. The only edits are the link rules of ADR-018 amendment 5 (G.5,
:mod:`cx_voice.data.link_targets`): a URL that matches a shown chunk becomes ``{{link:n}}``, and a
reply with no link gets one mined closing line when its main supporting chunk is linkable.

Variants (spec 2.2, 2.7; owner rules)
-------------------------------------
``grounded`` (MultiDoc2Dial): a labelled turn with factual claims, ALL of them supported
(``all_claims_supported``) and at least one ``supports`` chunk. Shown: every ``supports`` candidate
plus ``distractors.min..max`` chunks labelled ``irrelevant`` (``partial`` chunks are never shown:
they neither back the reply nor are clearly irrelevant); when the turn has fewer irrelevant chunks
than ``distractors.min``, cross-domain fillers (below) top it up. Order shuffled with a seeded RNG
per row. The target is the real reply. Dropped: a reply with a bracketed number
(:data:`BRACKET_MARKER_RE`, a MultiDoc2Dial span-id artifact: ``bracket_marker``), and a reply with
a URL the link rules cannot place (``url_not_in_context``, ``url_not_supporting``,
``too_many_links``, ``link_malformed``, ``link_line_not_identical``:
:data:`~cx_voice.data.link_targets.DROP_REASONS`). MultiDoc2Dial chunks have no url, so every URL
in a MultiDoc2Dial reply is ``url_not_in_context`` and every kept row links through the closing
line.

``not_covered``, two origins:

- MultiDoc2Dial (at least :data:`NC_MD2D_MIN_SHARE` of the variant): a labelled turn whose real
  reply has factual claims and at least one ``supports`` chunk (the question is answerable from the
  docs). Its ``supports`` AND ``partial`` chunks are removed (``retrieval.removed_ids``) and only
  chunks labelled ``irrelevant`` are kept; with none, cross-domain fillers are used
  (``retrieval.distractor_ids``). The target is a real, generic ABCD hold turn from the same split
  (:func:`is_generic_hold`), picked by a seeded hash of the row id, each text used at most
  :data:`MAX_HOLD_REUSE` times per split. Turns that cannot be grounded rows (unsupported
  claims, no irrelevant chunk, URL, ...) are used first; when they are short of the target,
  grounded-eligible turns are converted (option (a), ADR-018 amendment 2): only turns whose
  not_covered candidate exists (same rules; the real reply is never the target), the fewest
  that meet the target, spread over domains in proportion to grounded supply, seeded.
  A supports id that is in no chunk store bans its article by the id prefix
  (``<doc_id>#...``).
- ABCD-native (the rest): an ABCD conversation at a real generic hold turn after a customer
  question or request (:func:`is_request`), with the chunks the grounded retriever returns for
  the ABCD customer message (government docs for a retail question: irrelevant by construction,
  *assumed*, not labelled). Its ``called_at`` is the retrieve stage's last call time, not the
  wall clock, so a rebuild is byte-identical.

``small_talk`` (both corpora): a customer greeting / thanks / closing answered by an agent
greeting / thanks / closing / "anything else?" (:func:`is_small_talk_pair`); no context.

Cross-domain fillers: chunks retrieved for conversations of the same split in a different
MultiDoc2Dial domain (content of at least :data:`FILLER_MIN_CHARS` characters), picked by a seeded
RNG per row.

Mix and refusal (ADR-018 amendment 1, spec 3.4)
------------------------------------------------
Per split, ``grounded.variants`` are targets relative to grounded (:func:`plan_counts`): every
grounded candidate becomes a row unless converted to not_covered (option (a): grounded is
trimmed only by converted turns, never because small talk is scarce), and each other variant
gets ``min(round(w_v / w_grounded * n_grounded), available)``; the not_covered rows stay at
least :data:`NC_MD2D_MIN_SHARE` MultiDoc2Dial (ABCD fills at most the rest). Surplus
candidates are dropped as
``ratio_trim``; the manifest shows available, target, planned and realised counts and shares
side by side, so a shortfall is visible.

``min_grounded_share`` is measured on supply, after conversion: grounded candidates minus
converted turns (labelled, at least one
``supports`` chunk, all claims supported, passing the target rules) / eligible MultiDoc2Dial
agent turns (spec 3.4: a customer message right before it, the only case that can become a row,
and not small talk), both over the labelled splits among train and test (``--label-splits``; the
default labels train only, so test is not counted until it is labelled). The manifest also holds
the projected share (supply / LABELLED eligible turns: the value a full label run would
measure). A full build below the threshold raises :class:`GroundedShareError` (a
:class:`~cx_voice.data.format.MixError`, exit 1); a pilot build records a warning. Rows of a
conversation stay in its split: train -> SFT train and OPSD prompts, test -> SFT test, eval ->
eval items (``expected_behavior`` answer / abstain / small_talk). Turns of a split that the
label stage did not cover are skipped (``no_label``). A non-pilot build never writes (or
freezes) an empty grounded eval file: it is skipped, warned about and counted.

Small talk may use de-macro-flagged agent turns as targets (ADR-018 amendment 1): greetings and
thanks are real agent text and template-like by nature; :data:`MAX_SMALL_TALK_DUP` caps
identical exchanges. Every other variant still skips macro targets.

Host code: no swift, vllm, trl or anthropic imports.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, cast

from cx_voice.common.config import DataConfig
from cx_voice.common.prompts import neutral_system_sha256
from cx_voice.common.rag_prompt import render_messages, template_info
from cx_voice.common.schemas import (
    URL_RE,
    Conversation,
    EvalItem,
    ExpectedBehavior,
    Message,
    OPSDRow,
    RagChunk,
    RetrievalRecord,
    SFTRow,
    Source,
    Variant,
    jsonl_dict,
)
from cx_voice.data import eval_freeze as fz
from cx_voice.data.format import (
    FrozenEvalError,
    MixError,
    Split,
    _hard_flag_turns,
    _macro_turns,
    _skip_reason,
    history_messages,
    secret_drop_reason,
    split_of,
)
from cx_voice.data.link_mining import RESOURCE as LINK_PHRASES_PATH
from cx_voice.data.link_mining import load_phrases
from cx_voice.data.link_targets import DROP_REASONS, LinkTarget, build_link_target
from cx_voice.data.retrieve import Retriever, build_query, last_customer_message
from cx_voice.train.privileged import build_teacher_prompt

# --- knobs (module constants: GroundedConfig is a contract and has no field for them) ----------

NC_MD2D_MIN_SHARE: Final = 0.7
"""Minimum share of MultiDoc2Dial rows among ``not_covered`` rows (domain-shortcut guard)."""
BRACKET_MARKER_RE: Final = re.compile(r"\[\d+\]", re.ASCII)
"""A bracketed number such as ``[25]``. MultiDoc2Dial replies and sections carry span-id artifacts
of this form (``"... card .s [25] Your new card ..."``). A reply with one is not a grounded target
(``grounded.bracket_marker``): the model must not learn to write citation-like markers (ADR-018
amendment 3: no ``[n]``)."""
MAX_HOLD_REUSE: Final = 10
"""Max uses of one ABCD hold text as a MultiDoc2Dial ``not_covered`` target, per split."""
FILLER_MIN_CHARS: Final = 80
"""Cross-domain filler chunks shorter than this are not used (title-only sections)."""
ANSWER_IN_CONTEXT_MIN = 0.5
"""A turn is not converted when earlier agent turns cover at least this share of the real reply's
content words (the conversation already answered; a hold target would contradict it)."""
_STOP = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "is",
        "are",
        "be",
        "you",
        "your",
        "it",
        "that",
        "this",
        "if",
        "can",
        "with",
        "as",
        "at",
        "by",
        "from",
        "not",
        "will",
        "may",
        "i",
        "we",
        "do",
        "have",
        "has",
    }
)
MAX_TARGET_CHARS: Final = 1000
"""Longer real replies are dropped (``too_long``); MultiDoc2Dial p99 is ~330 characters."""
MAX_DOCS_CHARS: Final = 8000
"""Rows whose rendered documents block is longer are dropped (``too_long``): about 2k tokens."""
MAX_OPSD_CHARS: Final = 12000
"""An OPSD row whose ``teacher_prompt`` plus all other message contents is longer is not
written (``<variant>.opsd_too_long``; its SFT row stays): about 3k tokens at 4 characters per
token, under the OPSD ``max_length`` 4096 (G.6). ms-swift skips over-long SFT rows, but an
over-long OPSD teacher view stops the run (reported by the G.6 review)."""
HOLD_MIN_WORDS: Final = 3
HOLD_MAX_WORDS: Final = 20
HOLD_MAX_CHARS: Final = 160
SMALL_TALK_MAX_WORDS: Final = 20
SMALL_TALK_CUSTOMER_MAX_WORDS: Final = 15
SMALL_TALK_SENTENCE_WORDS: Final = 9
MAX_SMALL_TALK_DUP: Final = 3
"""Identical small-talk exchanges (e.g. MultiDoc2Dial's many "hi" / "hi") kept per split."""
SMALL_TALK_SUPPLY_CAPS: Final = (3, 10, 25)
"""Duplicate caps the manifest reports small-talk supply for (to choose the cap above)."""
MD2D: Final = "multidoc2dial"
ABCD_DOMAIN: Final = "abcd"

GROUNDED_SFT_TRAIN: Final = "grounded/sft/train.jsonl"
GROUNDED_SFT_TEST: Final = "grounded/sft/test.jsonl"
GROUNDED_OPSD_VOICE: Final = "grounded/opsd/voice.jsonl"
GROUNDED_MANIFEST: Final = "grounded/manifest.json"
EXPECTED: Final[dict[str, ExpectedBehavior]] = {
    "grounded": "answer",
    "not_covered": "abstain",
    "small_talk": "small_talk",
}
"""Variant -> eval ``expected_behavior`` (spec 2.4)."""


def grounded_eval_path(eval_version: int) -> str:
    return f"grounded/eval/eval-grounded-v{eval_version}.jsonl"


class GroundedShareError(MixError):
    """Grounded rows are under ``min_grounded_share`` of the eligible turns (a full build refuses).

    A :class:`~cx_voice.data.format.MixError` (a ``ValueError``): ``cxv data build`` exits 1.
    """


# --- text filters ----------------------------------------------------------------------------

_HOLD_RE = re.compile(
    r"\b(one moment|a moment|one sec(ond)?|a sec(ond)?|a minute|hold on|bear with me|"
    r"please wait|wait a|let me (check|look|see|find|research|double check)|"
    r"i('ll| will) (check|look|find out|research|need to (check|look)|have to (check|look))|"
    r"i('m| am) (checking|looking)|checking|looking into|look into|escalat\w*)\b",
    re.IGNORECASE,
)
_RETAIL_RE = re.compile(
    r"\b(acme\w*|order\w*|account\w*|refund\w*|return\w*|exchange\w*|ship\w*|deliver\w*|"
    r"purchas\w*|item\w*|product\w*|price\w*|pricing|promo\w*|code\w*|coupon\w*|discount\w*|"
    r"member\w*|subscri\w*|card\w*|payment\w*|pay|paid|charg\w*|bill\w*|invoice\w*|user ?name|"
    r"e-?mail\w*|password\w*|address\w*|phone\w*|name\w*|id|zip|size\w*|colou?r\w*|brand\w*|"
    r"jeans|shirt\w*|boots?|jacket\w*|cart|website|site|store\w*|shop\w*|warehouse|package\w*|"
    r"inventory|stock|credit|premium|gold|silver|bronze|guest|log ?in|sign ?in|reset|fee\w*|"
    r"verif\w*|valid\w*|identity|purchase|customer service|tracking|label\w*|receipt\w*|"
    r"patronage|gift\w*|sale\w*)\b",
    re.IGNORECASE,
)
_CAPS_OK: Final = frozenset(
    """
    i i'm i'll i've i'd ok okay sure alright all right thank thanks let let's give one just
    please hold absolutely great perfect no yes oh hmm got certainly of course bear wait now
    very well understood gotcha sorry we we'll we're it it's that that's this is am will
    allow good hello hi hey welcome you you're your have a an the my glad happy enjoy take
    care bye goodbye anything else is was can could may would do did how what nice appreciate
    awesome cool nope yep yeah fantastic wonderful excellent and as again while there to for
    in on at be
    """.split()  # noqa: SIM905
)
"""Capitalised words a hold or small-talk turn may contain; any other one (a name) fails."""
_ST_AGENT_LINE = re.compile(
    r"^\W*(hi|hello|hey|good (morning|afternoon|evening|day)|thanks?|thank you|you'?re welcome|"
    r"welcome|no problem|no worries|my pleasure|glad|happy to help|enjoy|take care|bye|"
    r"have an? (great|good|nice|wonderful|lovely|fantastic|excellent|awesome|blessed)|"
    r"goodbye|is there anything|anything else|can i help|how (can|may) i (help|assist)|"
    r"you too|same to you)\b",
    re.IGNORECASE,
)
_ST_CUSTOMER_LINE = re.compile(
    r"^\W*(hi|hello|hey|good (morning|afternoon|evening|day)|thanks?|thank you|thx|ty|"
    r"ok(ay)?|great|perfect|awesome|cool|bye|goodbye|no|nope|that'?s (all|it)|"
    r"that is (all|it)|nothing else|appreciate|have an? (great|good|nice|wonderful)|you too)\b",
    re.IGNORECASE,
)
_DIGIT_RE = re.compile(r"\d|\$")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*")


def _names_ok(text: str) -> bool:
    """No capitalised word outside :data:`_CAPS_OK` (rejects names and brands, incl. surrogates)."""
    return all(w.lower() in _CAPS_OK for w in _WORD_RE.findall(text) if w[0].isupper())


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s*|\n+")
_GREETING_RE = re.compile(r"^\W*(hi|hello|hey|good (morning|afternoon|evening|day))\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def _all_small(text: str, pattern: re.Pattern[str]) -> bool:
    """Every sentence starts with a small-talk phrase and is at most
    :data:`SMALL_TALK_SENTENCE_WORDS` words (so no content rides along)."""
    sents = _sentences(text)
    return bool(sents) and all(
        pattern.match(s) and len(s.split()) <= SMALL_TALK_SENTENCE_WORDS for s in sents
    )


def is_generic_hold(text: str) -> bool:
    """A real, generic hold / check / escalate turn usable after any question.

    Hold phrasing (:data:`_HOLD_RE`); :data:`HOLD_MIN_WORDS`..:data:`HOLD_MAX_WORDS` words and at
    most :data:`HOLD_MAX_CHARS` characters; no question (it would ask for order or account data),
    no digits or prices, no URL (a hold is reused with any chunks, so it can carry no chunk's url),
    no retail / product / account nouns, no names.
    """
    t = text.strip()
    n = len(t.split())
    return (
        bool(_HOLD_RE.search(t))
        and HOLD_MIN_WORDS <= n <= HOLD_MAX_WORDS
        and len(t) <= HOLD_MAX_CHARS
        and "?" not in t
        and not _DIGIT_RE.search(t)
        and not URL_RE.search(t)
        and not _RETAIL_RE.search(t)
        and _names_ok(t)
    )


def is_small_talk_agent(text: str) -> bool:
    """Every sentence is a greeting, thanks, closing or "anything else?"; short; no specifics."""
    return (
        len(text.split()) <= SMALL_TALK_MAX_WORDS
        and _all_small(text, _ST_AGENT_LINE)
        and not _DIGIT_RE.search(text)
        and not URL_RE.search(text)
        and not _RETAIL_RE.search(text)
        and _names_ok(text)
    )


def is_small_talk_customer(text: str) -> bool:
    """Every sentence is a greeting, thanks, "ok" or a closing; short; no specifics."""
    return (
        len(text.split()) <= SMALL_TALK_CUSTOMER_MAX_WORDS
        and _all_small(text, _ST_CUSTOMER_LINE)
        and not _DIGIT_RE.search(text)
        and not _RETAIL_RE.search(text)
    )


_QUESTION_START_RE = re.compile(
    r"^\W*(and |but |so |also |ok(ay)?,? |then )?(how|what|when|where|why|who|which|can|could|"
    r"would|will|should|do|does|did|is|are|am|may|tell|explain|show|give|list|describe)\b",
    re.IGNORECASE,
)
_REQUEST_RE = re.compile(
    r"\?|\b(tell me|explain|help me|i need|i want|i'?d like|i would like|i'?m looking|"
    r"looking for|want to know|need to know|wondering|please (tell|explain|let me know)|"
    r"information (about|on|regarding)|more (info|information|details))\b",
    re.IGNORECASE,
)


def is_request(text: str) -> bool:
    """A question or a request (simple heuristic): a ``?``, a request phrase, or a sentence that
    starts with a question word or an imperative. "ok thanks" and "Yes, unfortunately." are not."""
    return bool(_REQUEST_RE.search(text)) or any(
        _QUESTION_START_RE.match(s) for s in _sentences(text)
    )


def is_small_talk_pair(customer: str | None, agent: str) -> bool:
    """A small-talk exchange: the customer message AND the agent reply are both small talk, and
    an agent greeting answers a customer greeting (not a "that's all")."""
    if customer is None or not is_small_talk_customer(customer) or not is_small_talk_agent(agent):
        return False
    return not _GREETING_RE.match(agent) or bool(_GREETING_RE.match(customer))


# --- helpers -----------------------------------------------------------------------


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 2}


def history_recall(conv: Conversation, i: int, reply: str) -> float:
    """Share of the reply's content words that earlier agent turns already use."""
    ref = _content_words(reply)
    if not ref:
        return 0.0
    hist = _content_words(" ".join(t.text for t in conv.turns[:i] if t.role == "agent"))
    return len(ref & hist) / len(ref)


@lru_cache(maxsize=1)
def default_link_phrases() -> tuple[str, ...]:
    """The curated closing-line templates of ``resources/link_phrases.json`` (rule 3)."""
    return tuple(load_phrases(LINK_PHRASES_PATH))


def link_phrases_sha256(phrases: Sequence[str]) -> str:
    """sha256 of the template list in use: the dataset depends on it, so the manifest records it."""
    return hashlib.sha256("\n".join(phrases).encode("utf-8")).hexdigest()


def _h(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def _rng(seed: int, *parts: object) -> random.Random:
    return random.Random(_h(seed, *parts))


def _domain(conv: Conversation) -> str:
    if conv.source != MD2D:
        return ABCD_DOMAIN
    return str((conv.meta or {}).get("domain") or conv.intent or "unknown")


def _prompt(conv: Conversation, i: int) -> list[Message] | None:
    """Student-view history before agent turn ``i``, ending on the customer message (or None)."""
    msgs = history_messages(conv.turns[:i])
    return msgs if msgs and msgs[-1].role == "user" else None


def _docs_chars(chunks: Sequence[RagChunk]) -> int:
    return sum(len(c.title) + len(c.content) + 8 for c in chunks)


# --- candidates ------------------------------------------------------------------------------


@dataclass
class Candidate:
    """A turn that can become a row; ``target``, ``chunks``, ``record`` are final once selected."""

    variant: Variant
    origin: str
    """``md2d`` or ``abcd``: where the conversation comes from."""
    split: Split
    domain: str
    row_id: str
    source: Source
    license: str
    prompt: list[Message]
    target: str | None
    chunks: list[RagChunk] = field(default_factory=list)
    record: RetrievalRecord | None = None
    supports: list[int] = field(default_factory=list)
    """1-based positions of the supports chunks in ``chunks`` (grounded rows)."""
    labels: list[str] = field(default_factory=list)
    """G.3 label of each shown chunk, in ``chunks`` order (grounded rows)."""
    filler: bool = False
    """Cross-domain fillers were used."""
    gold_injected: bool = False
    """A supports chunk is a gold section the retriever did not return."""
    grounded_eligible: bool = False
    """A MultiDoc2Dial not_covered candidate that could also be a grounded row."""
    hold_id: str | None = None
    """``<abcd conversation id>#<turn>`` of the hold target (MultiDoc2Dial not_covered)."""
    macro: bool = False
    """The target is a de-macro-flagged agent turn (allowed for small talk only)."""
    converted: bool = False
    """A grounded-eligible turn converted to not_covered (option (a))."""
    answer_in_context: bool = False
    """Earlier agent turns already cover the real reply (never converted)."""
    conv: Conversation | None = None
    turn: int = -1
    link: LinkTarget | None = None
    """How the grounded target was built from the real reply (link rules, G.5)."""

    def key(self, seed: int) -> int:
        return _h(seed, "pick", self.variant, self.row_id)


@dataclass
class VariantReport:
    """Counts of the variants stage (manifest ``grounded`` section and the pilot report)."""

    rows: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, variant)`` -> rows."""
    domain_variant: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    """``(split, domain, variant)`` -> rows (domain: an MD2D domain or ``abcd``)."""
    origin_variant: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    """``(split, origin, variant)`` -> rows."""
    pools: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, pool)`` -> candidates before the mix."""
    drops: Counter[str] = field(default_factory=Counter)
    """``<variant or stage>.<reason>`` -> turns."""
    fillers: Counter[str] = field(default_factory=Counter)
    """Rows (all splits) that used cross-domain fillers, by variant."""
    gold_injected: int = 0
    chunk_counts: Counter[tuple[str, int]] = field(default_factory=Counter)
    """``(variant, len(rag_context))`` -> rows."""
    hold_use: Counter[str] = field(default_factory=Counter)
    """Hold text -> MultiDoc2Dial not_covered rows using it (all splits)."""
    hold_pool: Counter[str] = field(default_factory=Counter)
    """Split -> distinct generic hold texts available."""
    hold_sources: dict[str, str] = field(default_factory=dict)
    secret_ask_kept: Counter[str] = field(default_factory=Counter)
    """``eval.<origin>.<reason>`` -> frozen eval items that would be secret-ask drops in train
    or test (kept: the eval split is frozen; task 1.6b)."""
    eligible: Counter[str] = field(default_factory=Counter)
    """Split -> eligible MultiDoc2Dial agent turns (a customer message right before; not small
    talk)."""
    labelled_eligible: Counter[str] = field(default_factory=Counter)
    """Split -> eligible turns with a G.3 label."""
    available: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, variant)`` -> candidates the mix can use (small talk after the duplicate cap;
    not_covered without the grounded-eligible twins)."""
    targets: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, variant)`` -> ``round(w_v / w_grounded * n_grounded)``."""
    planned: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, variant)`` -> rows the mix selected (before hold / retrieval / secret-ask
    drops; ``drops["secret_ask.*"]`` counts the last)."""
    chunk_filters: Counter[str] = field(default_factory=Counter)
    """Chunks taken out of a row that is still built (not drops): turns and chunks."""
    small_talk_supply: dict[str, dict[str, int]] = field(default_factory=dict)
    """Split -> ``{"cap<k>", "cap<k>_no_macro", "raw", "raw_no_macro"}`` small-talk candidates."""
    macro_small_talk: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, origin)`` -> small-talk candidates whose target is a de-macro-flagged turn."""
    converted: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, domain)`` -> grounded-eligible turns converted to not_covered (option (a))."""
    converted_rows: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, domain)`` -> converted turns written as not_covered rows."""
    convertible: Counter[str] = field(default_factory=Counter)
    """Split -> grounded-eligible turns with a not_covered twin (could be converted)."""
    grounded_supply_before: int = 0
    """Grounded candidates before conversion (the share uses the supply after it)."""
    answer_in_context: Counter[str] = field(default_factory=Counter)
    """Split -> convertible turns left out of conversion: earlier agent turns already cover the
    real reply (:data:`ANSWER_IN_CONTEXT_MIN` of its content words)."""
    converted_filler_rows: int = 0
    """Converted rows (all splits) whose shown chunks are cross-domain fillers only."""
    label_splits: list[str] = field(default_factory=lambda: ["train"])
    share_splits: list[str] = field(default_factory=lambda: ["train"])
    """Splits counted in ``min_grounded_share`` (the labelled ones among train and test)."""
    grounded_rows: int = 0
    grounded_supply: int = 0
    eligible_turns: int = 0
    labelled_eligible_turns: int = 0
    share: float = 0.0
    """``grounded_supply / eligible_turns`` over :attr:`share_splits` (the gated value)."""
    projected_share: float | None = None
    """``grounded_supply / labelled_eligible_turns``: the share a full label run would measure."""
    min_share: float = 0.0
    share_ok: bool = True
    skipped_files: dict[str, str] = field(default_factory=dict)
    """Grounded files not written, with the reason (an empty eval file in a full build)."""
    doc_overlap: dict[str, Any] = field(default_factory=dict)
    top_k: int = 0
    chunks_with_numbers: int = 0
    """Shown chunks whose content holds a :data:`BRACKET_MARKER_RE` artifact (prompt noise)."""
    chunks_shown: int = 0
    """Chunks shown, summed over written rows (a chunk shown in two rows counts twice)."""
    chunks_with_url: int = 0
    """Of :attr:`chunks_shown`, those with a ``url`` (rendered for a ``{{link:n}}`` at serving)."""
    targets_with_url: Counter[str] = field(default_factory=Counter)
    chunks_by_link_source: Counter[str] = field(default_factory=Counter)
    """Chunks shown by :attr:`~cx_voice.common.schemas.RagChunk.link_source` (``url``,
    ``source_page``, ``none`` = not linkable), ADR-018 amendment 5."""
    supports_shown: Counter[tuple[str, int]] = field(default_factory=Counter)
    """``(split, n)`` -> written grounded rows that show ``n`` supporting chunks."""
    links_mapped: int = 0
    """URLs of real replies turned into ``{{link:n}}`` (rule 1), over written grounded rows."""
    links_mapped_rows: int = 0
    """Written grounded rows with at least one mapped URL."""
    links_appended: Counter[str] = field(default_factory=Counter)
    """Closing-line template -> written grounded rows that got it (rule 3)."""
    links_append_skipped: int = 0
    """Written grounded rows that got no closing line because it would pass ``MAX_TARGET_CHARS``."""
    main_not_linkable: int = 0
    """Written grounded rows whose main supporting chunk is not linkable (nothing appended)."""
    links_by_split: Counter[tuple[str, str]] = field(default_factory=Counter)
    """``(split, "mapped" | "appended" | "none")`` -> written grounded rows."""
    link_phrases_sha256: str = ""
    link_phrases: list[str] = field(default_factory=list)
    """Variant -> written targets that hold a raw URL (0: the contract forbids them)."""

    def as_dict(self) -> dict[str, Any]:
        def nest2(c: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
            out: dict[str, dict[str, int]] = {}
            for (a, b), n in sorted(c.items()):
                out.setdefault(a, {})[b] = n
            return out

        def nest3(c: Counter[tuple[str, str, str]]) -> dict[str, dict[str, dict[str, int]]]:
            out: dict[str, dict[str, dict[str, int]]] = {}
            for (a, b, v), n in sorted(c.items()):
                out.setdefault(a, {}).setdefault(b, {})[v] = n
            return out

        reuse = Counter(self.hold_use.values())
        return {
            "template": template_info(),
            "top_k": self.top_k,
            "constants": {
                "nc_md2d_min_share": NC_MD2D_MIN_SHARE,
                "max_hold_reuse": MAX_HOLD_REUSE,
                "max_small_talk_dup": MAX_SMALL_TALK_DUP,
                "filler_min_chars": FILLER_MIN_CHARS,
                "max_target_chars": MAX_TARGET_CHARS,
                "max_docs_chars": MAX_DOCS_CHARS,
                "max_opsd_chars": MAX_OPSD_CHARS,
            },
            "rows": nest2(self.rows),
            "domain_variant": nest3(self.domain_variant),
            "origin_variant": nest3(self.origin_variant),
            "pools": nest2(self.pools),
            "drops": dict(sorted(self.drops.items())),
            "fillers": dict(sorted(self.fillers.items())),
            "gold_injected": self.gold_injected,
            "chunk_counts": {
                v: {str(k): n for (vv, k), n in sorted(self.chunk_counts.items()) if vv == v}
                for v in sorted({v for v, _ in self.chunk_counts})
            },
            "hold": {
                "pool_by_split": dict(sorted(self.hold_pool.items())),
                "distinct_used": len(self.hold_use),
                "rows": sum(self.hold_use.values()),
                "reuse_histogram": {str(k): n for k, n in sorted(reuse.items())},
                "top": [[t, n] for t, n in self.hold_use.most_common(15)],
            },
            "hold_sources": dict(sorted(self.hold_sources.items())),
            "secret_ask_kept": dict(sorted(self.secret_ask_kept.items())),
            "mix": self.mix(),
            "converted": {
                "planned_by_split_domain": nest2(self.converted),
                "rows_by_split_domain": nest2(self.converted_rows),
                "convertible_by_split": dict(sorted(self.convertible.items())),
                "planned": sum(self.converted.values()),
                "rows": sum(self.converted_rows.values()),
                "answer_in_context_excluded": dict(sorted(self.answer_in_context.items())),
                "filler_only": self.filler_only(),
            },
            "chunk_filters": dict(sorted(self.chunk_filters.items())),
            "small_talk_supply": {
                "chosen_cap": MAX_SMALL_TALK_DUP,
                "by_split": dict(sorted(self.small_talk_supply.items())),
                "macro_candidates": nest2(self.macro_small_talk),
            },
            "grounded_share": {
                "measure": "supply",
                "label_splits": self.label_splits,
                "splits": self.share_splits,
                "grounded_supply": self.grounded_supply,
                "grounded_supply_before_conversion": self.grounded_supply_before,
                "grounded_rows": self.grounded_rows,
                "eligible_turns": self.eligible_turns,
                "eligible_by_split": dict(sorted(self.eligible.items())),
                "labelled_eligible_turns": self.labelled_eligible_turns,
                "labelled_eligible_by_split": dict(sorted(self.labelled_eligible.items())),
                "share": self.share,
                "projected_share": self.projected_share,
                "min_grounded_share": self.min_share,
                "ok": self.share_ok,
            },
            "skipped_files": dict(sorted(self.skipped_files.items())),
            "doc_overlap": self.doc_overlap,
            "chunks_with_bracket_numbers": self.chunks_with_numbers,
            "urls": {
                "chunks_shown": self.chunks_shown,
                "chunks_with_url": self.chunks_with_url,
                "targets_with_url": dict(sorted(self.targets_with_url.items())),
                "chunks_linkable": sum(
                    n for k, n in self.chunks_by_link_source.items() if k != "none"
                ),
                "chunks_not_linkable": self.chunks_by_link_source.get("none", 0),
                "chunks_by_link_source": dict(sorted(self.chunks_by_link_source.items())),
            },
            "links": self.links_dict(),
            "supports_per_grounded_row": {
                split: {
                    str(n): k for (sp, n), k in sorted(self.supports_shown.items()) if sp == split
                }
                for split in sorted({sp for sp, _ in self.supports_shown})
            },
        }

    def links_dict(self) -> dict[str, Any]:
        """Link counts over written grounded rows and eval answer items, the drops by reason, the
        shown chunks by linkability and the phrase list used (ADR-018 amendment 5, rules 1 to 4)."""
        appended = sum(self.links_appended.values())
        return {
            "mapped": self.links_mapped,
            "appended": appended,
            "appended_by_phrase": dict(sorted(self.links_appended.items())),
            "rows_with_mapped_link": self.links_mapped_rows,
            "grounded_rows": sum(n for (_, v), n in self.rows.items() if v == "grounded"),
            "main_not_linkable": self.main_not_linkable,
            "append_skipped_too_long": self.links_append_skipped,
            "chunks_linkable": sum(n for k, n in self.chunks_by_link_source.items() if k != "none"),
            "chunks_not_linkable": self.chunks_by_link_source.get("none", 0),
            "drops": {r: self.drops.get(f"grounded.{r}", 0) for r in DROP_REASONS},
            "by_split": {
                s: {k: n for (sp, k), n in sorted(self.links_by_split.items()) if sp == s}
                for s in sorted({sp for sp, _ in self.links_by_split})
            },
            "phrases_sha256": self.link_phrases_sha256,
            "phrases": list(self.link_phrases),
        }

    def filler_only(self) -> dict[str, Any]:
        """Rows (all splits) whose shown chunks are cross-domain fillers only, converted vs grounded
        (a converted row with more fillers than grounded teaches "no chunk of my domain: hold")."""
        n_conv = sum(self.converted_rows.values())
        n_gr = sum(n for (_, v), n in self.rows.items() if v == "grounded")
        f_gr = self.fillers.get("grounded", 0)
        return {
            "converted_rows": n_conv,
            "converted_filler_rows": self.converted_filler_rows,
            "converted_share": round(self.converted_filler_rows / n_conv, 4) if n_conv else None,
            "grounded_rows": n_gr,
            "grounded_filler_rows": f_gr,
            "grounded_share": round(f_gr / n_gr, 4) if n_gr else None,
        }

    def mix(self) -> dict[str, dict[str, Any]]:
        """Per split: available, target, planned and realised rows and shares, side by side."""
        out: dict[str, dict[str, Any]] = {}
        splits = sorted({s for s, _ in [*self.planned, *self.rows, *self.available]})
        for split in splits:
            planned = {v: self.planned[(split, v)] for v in EXPECTED}
            realised = {v: self.rows[(split, v)] for v in EXPECTED}
            p_total, r_total = sum(planned.values()), sum(realised.values())
            conv = sum(n for (s, _), n in self.converted.items() if s == split)
            out[split] = {
                v: {
                    "available": self.available[(split, v)],
                    "target": self.targets[(split, v)] if v != "grounded" else planned[v],
                    "planned": planned[v],
                    "realised": realised[v],
                    "planned_share": planned[v] / p_total if p_total else None,
                    "realised_share": realised[v] / r_total if r_total else None,
                    "converted": (-conv if v == "grounded" else conv if v == "not_covered" else 0),
                    "shortfall": max(0, self.targets[(split, v)] - planned[v])
                    if v != "grounded"
                    else 0,
                }
                for v in EXPECTED
            }
        return out


@dataclass
class VariantsResult:
    sft_train: list[SFTRow]
    sft_test: list[SFTRow]
    opsd_voice: list[OPSDRow]
    eval_items: list[EvalItem]
    report: VariantReport


# --- MultiDoc2Dial candidates ----------------------------------------------------------------


def _labels(conv: Conversation, i: int) -> dict[str, Any] | None:
    raw = ((conv.meta or {}).get("grounding_labels") or {}).get(str(i))
    return raw if isinstance(raw, dict) else None


def _record(conv: Conversation, i: int) -> RetrievalRecord | None:
    raw = (((conv.meta or {}).get("retrieval") or {}).get(str(i)) or {}).get("record")
    return RetrievalRecord.model_validate(raw) if raw else None


@dataclass
class _Fillers:
    """Cross-domain filler chunks per split: ``(domain, chunk id)`` sorted by id."""

    by_split: dict[str, list[tuple[str, str, str, str]]]
    """Split -> ``(domain, chunk id, doc id, normalised text)``."""

    @classmethod
    def build(cls, convs: Sequence[Conversation], chunks: Mapping[str, RagChunk]) -> _Fillers:
        seen: dict[str, set[tuple[str, str, str, str]]] = {}
        for conv in convs:
            split = str((conv.meta or {}).get("assigned_split") or "")
            for r in ((conv.meta or {}).get("retrieval") or {}).values():
                for cid in r.get("chunk_ids") or []:
                    c = chunks.get(cid)
                    if c is None or len(c.content) < FILLER_MIN_CHARS:
                        continue
                    seen.setdefault(split, set()).add(
                        (c.knowledge_domain or "", cid, _doc_of(c), norm_text(c.content))
                    )
        return cls({s: sorted(v, key=lambda t: t[1]) for s, v in seen.items()})

    def pick(
        self,
        split: str,
        domain: str,
        n: int,
        rng: random.Random,
        avoid: set[str],
        avoid_docs: frozenset[str] | set[str] = frozenset(),
        avoid_texts: frozenset[str] | set[str] = frozenset(),
    ) -> list[str]:
        """``n`` filler ids: none in ``avoid`` / ``avoid_docs``, none with a text of
        ``avoid_texts`` (normalised), and no two with the same text (``dup_text``)."""
        pool = [
            (cid, txt)
            for d, cid, doc, txt in self.by_split.get(split, [])
            if d != domain and cid not in avoid and doc not in avoid_docs and txt not in avoid_texts
        ]
        if n <= 0:
            return []
        m = n * 4
        while True:  # widen the draw until n distinct texts or the pool is exhausted
            out: list[str] = []
            seen: set[str] = set()
            for cid, txt in rng.sample(pool, min(len(pool), m)):
                if txt not in seen:
                    seen.add(txt)
                    out.append(cid)
                    if len(out) == n:
                        return out
            if m >= len(pool):
                return out
            m *= 4


def norm_text(text: str) -> str:
    """Chunk text key for ``dup_text``: casefolded, whitespace collapsed."""
    return " ".join(text.casefold().split())


_LABEL_STRENGTH: Final = {"supports": 0, "partial": 1, "irrelevant": 2}


def dedup_labels(
    labels: Mapping[str, Any],
    chunks: Mapping[str, RagChunk],
    record: RetrievalRecord,
    gold: Iterable[str],
    rep: VariantReport,
) -> dict[str, str]:
    """Chunk id -> label with one id per distinct chunk text (``dup_text``, G.2-fix).

    Row assembly only: the label stage already ran on every candidate, so its prompt and cache
    keys are untouched. Of ids with the same normalised content the kept one is the one labelled
    strongest (``supports`` > ``partial`` > ``irrelevant``), then a gold section, then the
    better retrieval rank; it takes the strongest label of the group (a disagreement is
    counted). Ids without a chunk text are kept as they are. Counts go to ``rep.chunk_filters``
    (``dup_text.chunks`` dropped, ``dup_text.turns``, ``dup_text.label_disagreements``).
    """
    ranks = {cid: n for n, cid in enumerate(record.retrieved_ids or [])}
    gold_ids = set(gold)
    groups: dict[str, list[str]] = {}
    out: dict[str, str] = {}
    for cid, lab in labels["chunks"].items():
        c = chunks.get(cid)
        if c is None:
            out[cid] = str(lab)
        else:
            groups.setdefault(norm_text(c.content), []).append(cid)
    dropped = 0
    for ids in groups.values():
        labs = {cid: str(labels["chunks"][cid]) for cid in ids}

        def order(cid: str, labs: dict[str, str] = labs) -> tuple[int, int, int, str]:
            return (
                _LABEL_STRENGTH.get(labs[cid], 3),
                0 if cid in gold_ids else 1,
                ranks.get(cid, len(ranks)),
                cid,
            )

        keep = min(ids, key=order)
        out[keep] = labs[keep]
        if len(ids) > 1:
            dropped += len(ids) - 1
            rep.chunk_filters["dup_text.chunks"] += len(ids) - 1
            if len(set(labs.values())) > 1:
                strongest = min(labs.values(), key=lambda x: _LABEL_STRENGTH.get(x, 3))
                out[keep] = strongest
                rep.chunk_filters["dup_text.label_disagreements"] += 1
    if dropped:
        rep.chunk_filters["dup_text.turns"] += 1
    return {cid: out[cid] for cid in labels["chunks"] if cid in out}  # label-stage order


def _md2d_candidates(
    conv: Conversation,
    cfg: DataConfig,
    chunks: Mapping[str, RagChunk],
    fillers: _Fillers,
    rep: VariantReport,
    sent: set[tuple[str, int]] | None,
    phrases: Sequence[str] | None = None,
) -> list[Candidate]:
    assert cfg.grounded is not None
    phrases = phrases if phrases is not None else default_link_phrases()
    seed = cfg.split.seed
    dmin, dmax = cfg.grounded.distractors.min, cfg.grounded.distractors.max
    meta = conv.meta or {}
    split = cast(Split, meta.get("assigned_split") or split_of(conv, cfg.split))
    domain = _domain(conv)
    out: list[Candidate] = []
    for i, turn in enumerate(conv.turns):
        if turn.role != "agent":
            continue
        customer = last_customer_message(conv, i)
        if customer is None:
            continue
        reply = turn.text.strip()
        row_id = f"{conv.conversation_id}#{i}"
        prompt = _prompt(conv, i)
        small = prompt is not None and is_small_talk_pair(prompt[-1].content, reply)
        if prompt is None:  # another agent turn comes right before: never a row
            rep.drops["md2d.history_not_user"] += 1
            continue
        if not small:
            rep.eligible[split] += 1
        if small:
            if not reply:
                continue
            out.append(_cand("small_talk", conv, i, split, prompt, reply))
            continue
        labels = _labels(conv, i)
        if labels is None:
            failed = sent is not None and (conv.conversation_id, i) in sent
            rep.drops["md2d.label_failed" if failed else "md2d.no_label"] += 1
            continue
        rep.labelled_eligible[split] += 1
        record = _record(conv, i)
        if record is None:
            rep.drops["md2d.no_retrieval"] += 1
            continue
        raw: dict[str, list[str]] = {"supports": [], "partial": [], "irrelevant": []}
        for cid, lab in labels["chunks"].items():
            raw.setdefault(str(lab), []).append(cid)
        kept = dedup_labels(labels, chunks, record, _gold_ids(conv, i), rep)
        by_label: dict[str, list[str]] = {"supports": [], "partial": [], "irrelevant": []}
        for cid, lab in kept.items():
            by_label.setdefault(lab, []).append(cid)
        retrieved = set(record.retrieved_ids or [])
        has_claims = bool(labels.get("has_factual_claims"))
        supports = by_label["supports"]
        # --- not_covered candidate (built even when the turn is grounded-eligible) ---
        nc: Candidate | None = None
        if has_claims and supports and not is_request(prompt[-1].content):
            rep.drops["not_covered.nc_not_a_request"] += 1
        elif has_claims and supports:
            rng = _rng(seed, "not_covered", row_id)
            # an abstain row never shows a doc that could answer: no chunk of a gold article or
            # of an article that holds a supports / partial chunk (labels are about the reply)
            hidden = [*raw["supports"], *raw["partial"]]  # incl. same-text copies
            banned = _gold_docs(conv, i, chunks) | {
                _doc_of(chunks[c]) if c in chunks else c.split("#", 1)[0] for c in hidden
            }
            known = [c for c in by_label["irrelevant"] if c in chunks]
            keep = [cid for cid in known if _doc_of(chunks[cid]) not in banned]
            if len(keep) < len(known):  # the row is still built: not a drop
                rep.chunk_filters["not_covered.irrelevant_same_doc.turns"] += 1
                removed_n = len(known) - len(keep)
                rep.chunk_filters["not_covered.irrelevant_same_doc.chunks"] += removed_n
            n_show = rng.randint(dmin, dmax) + 1
            filler = False
            if not keep:
                keep = fillers.pick(
                    split, domain, n_show, rng, set(hidden), banned, _texts(chunks, hidden)
                )
                filler = True
            else:
                keep = keep[:n_show]
            shown = [chunks[c] for c in keep]
            rng.shuffle(shown)
            if not shown:
                rep.drops["not_covered.no_irrelevant"] += 1
            elif _docs_chars(shown) > MAX_DOCS_CHARS:
                rep.drops["not_covered.too_long"] += 1
            else:
                added = [c.id for c in shown if c.id not in retrieved]
                rec = record.model_copy(
                    update={
                        "removed_ids": hidden,
                        "distractor_ids": added or None,
                    }
                )
                nc = _cand("not_covered", conv, i, split, prompt, None)
                nc.chunks, nc.record, nc.filler = shown, rec, filler
                nc.answer_in_context = history_recall(conv, i, reply) >= ANSWER_IN_CONTEXT_MIN
        elif not has_claims:
            rep.drops["not_covered.no_factual_claims"] += 1
        else:
            rep.drops["not_covered.no_supports"] += 1
        # --- grounded candidate ---
        reason = _grounded_reason(reply, labels, supports)
        g: Candidate | None = None
        if reason is None:
            rng = _rng(seed, "grounded", row_id)
            want = rng.randint(dmin, dmax)
            irr = [c for c in by_label["irrelevant"] if c in chunks][:want]
            filler = False
            if len(irr) < dmin:
                avoid = set(raw["supports"]) | set(raw["partial"]) | set(irr)
                shown_ids = [*supports, *irr]
                irr += fillers.pick(
                    split,
                    domain,
                    dmin - len(irr),
                    rng,
                    avoid,
                    frozenset(),
                    _texts(chunks, [*shown_ids, *raw["partial"]]),
                )
                filler = True
            sup = [chunks[c] for c in supports if c in chunks]
            if len(sup) < len(supports):  # a backing chunk the model would not see
                reason = "supports_missing"
            elif len(irr) < dmin:
                reason = "no_irrelevant"
            else:
                shown = [*sup, *(chunks[c] for c in irr)]
                rng.shuffle(shown)
                sup_ids = set(supports)
                rec = record.model_copy(
                    update={"distractor_ids": [c.id for c in shown if c.id not in sup_ids]}
                )
                lt = build_link_target(
                    reply, shown, rec, phrases, seed=seed, row_id=row_id, max_chars=MAX_TARGET_CHARS
                )
                if lt.drop is not None:
                    reason = lt.drop
                elif _docs_chars(shown) > MAX_DOCS_CHARS or len(lt.target or "") > MAX_TARGET_CHARS:
                    reason = "too_long"
                else:
                    g = _cand("grounded", conv, i, split, prompt, lt.target)
                    g.link = lt
                    g.chunks, g.record, g.filler = shown, rec, filler
                    g.supports = [n for n, c in enumerate(shown, 1) if c.id in sup_ids]
                    # fillers are unlabelled: irrelevant by construction (another domain)
                    g.labels = [kept.get(c.id, "irrelevant") for c in shown]
                    g.gold_injected = any(c not in retrieved for c in supports)
        if g is not None:
            out.append(g)
            if nc is not None:
                nc.grounded_eligible = True
        else:
            rep.drops[f"grounded.{reason}"] += 1
        if nc is not None:
            out.append(nc)
    return out


def _cand(
    variant: Variant,
    conv: Conversation,
    i: int,
    split: Split,
    prompt: list[Message],
    target: str | None,
) -> Candidate:
    return Candidate(
        variant=variant,
        origin="md2d" if conv.source == MD2D else "abcd",
        split=split,
        domain=_domain(conv),
        row_id=f"{conv.conversation_id}#{i}",
        source=conv.source,
        license=conv.license,
        prompt=prompt,
        target=target,
        conv=conv,
        turn=i,
    )


def _doc_of(c: RagChunk) -> str:
    """The article of a chunk (``doc_id``; MultiDoc2Dial ids are ``<doc_id>#<section>``)."""
    return c.doc_id or c.id.split("#", 1)[0]


def _texts(chunks: Mapping[str, RagChunk], ids: Iterable[str]) -> set[str]:
    return {norm_text(chunks[c].content) for c in ids if c in chunks}


def _gold_ids(conv: Conversation, i: int) -> set[str]:
    """Section ids the dataset marks as gold for the turn."""
    meta = conv.meta or {}
    g = (meta.get("grounding") or {}).get(str(i)) or {}
    r = (meta.get("retrieval") or {}).get(str(i)) or {}
    return {str(c) for c in [*(g.get("gold_sections") or []), *(r.get("gold_sections") or [])]}


def _gold_docs(conv: Conversation, i: int, chunks: Mapping[str, RagChunk]) -> set[str]:
    """Articles of the turn's gold sections and referenced spans."""
    meta = conv.meta or {}
    g = (meta.get("grounding") or {}).get(str(i)) or {}
    r = (meta.get("retrieval") or {}).get(str(i)) or {}
    out = {str(ref["doc_id"]) for ref in g.get("refs") or [] if ref.get("doc_id")}
    for cid in [*(g.get("gold_sections") or []), *(r.get("gold_sections") or [])]:
        out.add(_doc_of(chunks[cid]) if cid in chunks else str(cid).split("#", 1)[0])
    return out


def _grounded_reason(reply: str, labels: Mapping[str, Any], supports: Sequence[str]) -> str | None:
    """Why a labelled turn cannot be a grounded row (``None``: it can, docs permitting)."""
    if not reply:
        return "empty_target"
    if BRACKET_MARKER_RE.search(reply):
        return "bracket_marker"
    if len(reply) > MAX_TARGET_CHARS:
        return "too_long"
    if not labels.get("has_factual_claims"):
        return "no_factual_claims"
    if not supports:
        return "no_supports"
    if not labels.get("all_claims_supported"):
        return "unsupported_claims"
    return None


# --- ABCD candidates -------------------------------------------------------------------------


def _abcd_candidates(
    conv: Conversation, cfg: DataConfig, rep: VariantReport
) -> tuple[list[Candidate], list[tuple[str, str]]]:
    """Small-talk and hold candidates of one ABCD conversation, and its hold texts (with ids).

    A de-macro-flagged turn may be a small-talk target (only empty or hard-flagged ones are
    skipped; the scorer never scores macro turns, so no score gate applies); it is never a hold.
    """
    split = split_of(conv, cfg.split)
    macros = _macro_turns(conv)
    out: list[Candidate] = []
    holds: list[tuple[str, str]] = []
    for i, turn in enumerate(conv.turns):
        if turn.role != "agent":
            continue
        text = turn.text.strip()
        prompt = _prompt(conv, i)
        shown = prompt[-1].content if prompt else None  # the user message the row shows
        small = is_small_talk_pair(shown, text)
        hold = is_generic_hold(text)
        if not (small or hold):
            continue
        macro = small and i in macros
        if macro:
            hold = False  # a macro is never a hold target
            reason = (
                "empty_target"
                if not text
                else "hard_flag_target"
                if i in _hard_flag_turns(conv)
                else None
            )
        else:
            reason = _skip_reason(conv, i, cfg.score.min_score, allow_short=small)
        if reason is not None:
            rep.drops[f"abcd.{reason}"] += 1
            continue
        if hold:
            holds.append((text, f"{conv.conversation_id}#{i}"))
        variant: Variant = "small_talk" if small else "not_covered"
        if prompt is None or shown is None:
            # mostly a reply to an action result, which is not a reply to a customer message
            rep.drops[f"{variant}.abcd_prompt_not_on_customer"] += 1
            continue
        if variant == "not_covered" and is_small_talk_customer(shown):
            continue  # a hold after "thanks" is not an answer to an uncovered question
        if variant == "not_covered" and not is_request(shown):
            rep.drops["not_covered.abcd_not_a_request"] += 1
            continue
        c = _cand(variant, conv, i, split, prompt, text)
        c.macro = macro
        if macro:
            rep.macro_small_talk[(split, "abcd")] += 1
        out.append(c)
    return out, holds


# --- mix -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    grounded: int
    """Grounded rows: the grounded candidates minus :attr:`converted`."""
    nc_md2d: int
    """MultiDoc2Dial not_covered rows from turns that are not grounded-eligible."""
    nc_abcd: int
    small_talk: int
    target_not_covered: int
    target_small_talk: int
    converted: int = 0
    """Grounded-eligible MultiDoc2Dial turns converted to not_covered (option (a))."""


def _round_half_up(x: float) -> int:
    return math.floor(x + 0.5 + 1e-9)


def plan_counts(
    *,
    grounded: int,
    nc_md2d: int,
    nc_abcd: int,
    small_talk: int,
    weights: Mapping[str, float],
    md2d_share: float = NC_MD2D_MIN_SHARE,
    movable: int = 0,
) -> Plan:
    """Rows per variant: weights are targets relative to grounded (ADR-018 amendments 1, 2).

    ``target(v) = round(w_v / w_grounded * grounded rows)``; small talk gets
    ``min(target, available)``. not_covered is at least ``md2d_share`` MultiDoc2Dial: ABCD rows
    fill at most the rest. When the MultiDoc2Dial not_covered turns (``nc_md2d``) are short of
    that, up to ``movable`` grounded-eligible turns are converted (option (a), owner decision
    2026-12-10): the smallest number ``k`` that meets the target, with the targets recomputed
    on ``grounded - k`` rows. Grounded is trimmed only by converted turns.
    """
    wg = float(weights.get("grounded", 0.0))
    if wg <= 0:
        raise ValueError("grounded.variants.grounded must be > 0")
    wn, ws = (float(weights.get(v, 0.0)) for v in ("not_covered", "small_talk"))
    movable = max(0, min(movable, grounded))
    k = 0
    for k in range(movable + 1):
        t_nc = _round_half_up(wn / wg * (grounded - k))
        ab_room = t_nc - math.ceil(md2d_share * t_nc - 1e-9)
        md_need = t_nc - min(nc_abcd, ab_room)
        if nc_md2d + k >= md_need:
            break
    g = grounded - k
    t_nc, t_st = _round_half_up(wn / wg * g), _round_half_up(ws / wg * g)
    free = min(nc_md2d, t_nc)
    md = free + k
    ab = min(nc_abcd, max(0, t_nc - md))
    while ab > 0 and md < math.ceil(md2d_share * (md + ab) - 1e-9):
        ab -= 1
    return Plan(g, free, ab, min(t_st, small_talk), t_nc, t_st, k)


def allocate_by_domain(
    total: int, weights: Mapping[str, int], caps: Mapping[str, int]
) -> dict[str, int]:
    """``total`` split over domains in proportion to ``weights`` (largest remainder, ties by
    name), each at most ``caps[d]``; what a capped domain cannot take goes to the others."""
    out = {d: 0 for d in weights}
    left = min(total, sum(caps.get(d, 0) for d in weights))
    while left > 0:
        open_ = [d for d in sorted(weights) if out[d] < caps.get(d, 0)]
        wsum = sum(max(0, weights[d]) for d in open_)
        w = {d: (max(0, weights[d]) if wsum else 1) for d in open_}
        quota = {d: left * w[d] / (wsum or len(open_)) for d in open_}
        base = {d: math.floor(quota[d] + 1e-9) for d in open_}
        order = sorted(open_, key=lambda d: (-(quota[d] - base[d]), d))
        for d in order[: left - sum(base.values())]:
            base[d] += 1
        for d in open_:
            n = min(base[d], caps[d] - out[d])
            out[d] += n
            left -= n
    return out


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _cap_duplicates(
    st: Sequence[Candidate], seed: int, cap: int = MAX_SMALL_TALK_DUP
) -> list[Candidate]:
    """At most ``cap`` small-talk rows per identical exchange (per split), in seeded order."""
    seen: Counter[tuple[str, str]] = Counter()
    out: list[Candidate] = []
    for c in sorted(st, key=lambda c: c.key(seed)):
        k = (_norm(c.prompt[-1].content), _norm(c.target or ""))
        seen[k] += 1
        if seen[k] <= cap:
            out.append(c)
    return out


def small_talk_supply(st: Sequence[Candidate], seed: int) -> dict[str, int]:
    """Small-talk candidates of one split at each cap of :data:`SMALL_TALK_SUPPLY_CAPS`, with
    and without the de-macro-flagged targets (``raw``: no cap)."""
    plain = [c for c in st if not c.macro]
    out = {"raw": len(st), "raw_no_macro": len(plain)}
    for cap in SMALL_TALK_SUPPLY_CAPS:
        out[f"cap{cap}"] = len(_cap_duplicates(st, seed, cap))
        out[f"cap{cap}_no_macro"] = len(_cap_duplicates(plain, seed, cap))
    return out


def _top(cands: Iterable[Candidate], n: int, seed: int) -> list[Candidate]:
    return sorted(cands, key=lambda c: c.key(seed))[:n]


def _select(
    split: str,
    cands: Sequence[Candidate],
    weights: Mapping[str, float],
    seed: int,
    rep: VariantReport,
) -> list[Candidate]:
    """One split: apply :func:`plan_counts`; every turn ends up in at most one variant."""
    g_all = [c for c in cands if c.variant == "grounded"]
    # a grounded-eligible turn stays grounded unless converted (its not_covered twin: the same
    # question with supports and partial chunks removed and an ABCD hold target)
    all_twins = [
        c
        for c in cands
        if c.variant == "not_covered" and c.origin == "md2d" and c.grounded_eligible
    ]
    twins = {c.row_id: c for c in all_twins if not c.answer_in_context}
    if len(twins) < len(all_twins):
        rep.answer_in_context[split] += len(all_twins) - len(twins)
    nc_md = [
        c
        for c in cands
        if c.variant == "not_covered" and c.origin == "md2d" and not c.grounded_eligible
    ]
    nc_ab = [c for c in cands if c.variant == "not_covered" and c.origin == "abcd"]
    st_raw = [c for c in cands if c.variant == "small_talk"]
    rep.small_talk_supply[split] = small_talk_supply(st_raw, seed)
    st = _cap_duplicates(st_raw, seed)
    if len(st) < len(st_raw):
        rep.drops["small_talk.duplicate"] += len(st_raw) - len(st)
    plan = plan_counts(
        grounded=len(g_all),
        nc_md2d=len(nc_md),
        nc_abcd=len(nc_ab),
        small_talk=len(st),
        weights=weights,
        movable=len(twins),
    )
    rep.convertible[split] = len(twins)
    converted = _convert(split, g_all, twins, plan.converted, seed, rep)
    conv_ids = {c.row_id for c in converted}
    rep.available.update(
        {
            (split, "grounded"): len(g_all),
            (split, "not_covered"): len(nc_md) + len(nc_ab),
            (split, "small_talk"): len(st),
        }
    )
    rep.targets.update(
        {
            (split, "grounded"): plan.grounded,
            (split, "not_covered"): plan.target_not_covered,
            (split, "small_talk"): plan.target_small_talk,
        }
    )
    # small talk: the scarce MultiDoc2Dial turns first (domain mix), then ABCD
    st_md = sorted((c for c in st if c.origin == "md2d"), key=lambda c: c.key(seed))
    st_ab = sorted((c for c in st if c.origin == "abcd"), key=lambda c: c.key(seed))
    picked = [
        *_top((c for c in g_all if c.row_id not in conv_ids), plan.grounded, seed),
        *_top(nc_md, plan.nc_md2d, seed),
        *converted,
        *_top(nc_ab, plan.nc_abcd, seed),
        *(st_md + st_ab)[: plan.small_talk],
    ]
    rep.planned.update(Counter((split, c.variant) for c in picked))
    picked_ids = {c.row_id for c in picked}
    st_kept = {c.row_id for c in st}
    primary: dict[str, str] = {}
    for c in cands:  # a turn with a grounded and a not_covered candidate counts as grounded
        if c.variant == "small_talk" and c.row_id not in st_kept:
            continue  # counted as small_talk.duplicate
        if c.variant == "grounded" or c.row_id not in primary:
            primary[c.row_id] = c.variant
    for rid, v in primary.items():
        if rid not in picked_ids:
            rep.drops[f"{v}.ratio_trim"] += 1
    return picked


def _convert(
    split: str,
    g_all: Sequence[Candidate],
    twins: Mapping[str, Candidate],
    n: int,
    seed: int,
    rep: VariantReport,
) -> list[Candidate]:
    """``n`` grounded-eligible turns to convert to not_covered (option (a)), spread over the
    domains in proportion to their grounded supply; seeded order within a domain. Only turns
    with a not_covered twin qualify (a request; supports and partial chunks removed; shown
    chunks found; the target is an ABCD hold text, never the real reply). Within a domain, turns
    that still show a same-domain irrelevant chunk come before filler-only ones (production never
    shows only chunks from another domain), then the seeded order."""
    if n <= 0:
        return []
    supply = Counter(c.domain for c in g_all)
    by_domain: dict[str, list[Candidate]] = {}
    for c in twins.values():
        by_domain.setdefault(c.domain, []).append(c)
    share = allocate_by_domain(n, supply, {d: len(v) for d, v in by_domain.items()})
    out: list[Candidate] = []
    for d in sorted(share):
        ranked = sorted(by_domain.get(d, []), key=lambda c: (c.filler, c.key(seed)))
        picks = ranked[: share[d]]
        for c in picks:
            c.converted = True
        rep.converted[(split, d)] += len(picks)
        out += picks
    return out


# --- holds and retrieval for the selected rows -------------------------------------------


@dataclass
class _HoldPool:
    texts: list[tuple[str, str]]
    """``(text, abcd row id)``, distinct texts, sorted."""
    used: Counter[str] = field(default_factory=Counter)

    def assign(self, seed: int, row_id: str) -> tuple[str, str] | None:
        if not self.texts:
            return None
        start = _h(seed, "hold", row_id) % len(self.texts)
        for k in range(len(self.texts)):
            text, src = self.texts[(start + k) % len(self.texts)]
            if self.used[text] < MAX_HOLD_REUSE:
                self.used[text] += 1
                return text, src
        return None


def _hold_pools(holds: Mapping[str, list[tuple[str, str]]]) -> dict[str, _HoldPool]:
    out: dict[str, _HoldPool] = {}
    for split, items in holds.items():
        first: dict[str, str] = {}
        for text, src in sorted(items, key=lambda t: (t[0], t[1])):
            first.setdefault(text, src)
        out[split] = _HoldPool(sorted(first.items()))
    return out


def _retrieve_abcd(
    c: Candidate,
    retriever: Retriever,
    top_k: int,
    called_at: str | None,
    filters: Counter[str] | None = None,
) -> bool:
    """Chunks of the grounded retriever for an ABCD customer message (assumed irrelevant).

    ``called_at`` is the retrieve stage's last call time (:func:`retrieved_at`), not the wall
    clock: the same index and query give the same chunks, so a rebuild is byte-identical.
    """
    assert c.conv is not None
    if called_at is None:
        return False
    query = build_query(c.conv, c.turn)
    if query is None:
        return False
    before = Counter(retriever.drops)
    found = retriever.search(query, top_k=top_k)
    dropped = dict(Counter(retriever.drops) - before)
    shown: list[RagChunk] = []
    dups = 0
    for x in found:
        if any(x.id == y.id for y in shown):
            continue
        if any(norm_text(x.content) == norm_text(y.content) for y in shown):
            dups += 1
            continue
        shown.append(x)
    if dups and filters is not None:
        filters["dup_text.chunks"] += dups
        filters["dup_text.turns"] += 1
    if not shown or _docs_chars(shown) > MAX_DOCS_CHARS:
        return False
    c.chunks = shown
    c.record = RetrievalRecord(
        backend=retriever.backend,
        index_name=retriever.index_name,
        index_version=retriever.index_version,
        query=query,
        top_k=top_k,
        called_at=called_at,
        access_mode=retriever.access_mode,
        filled_fields=list(retriever.filled_fields),
        retrieved_ids=[x.id for x in found],
        dropped=dropped or None,
    )
    return True


# --- rows ------------------------------------------------------------------------------------


def _sft(c: Candidate, target: str) -> SFTRow:
    msgs = render_messages(c.prompt, c.chunks)
    return SFTRow(
        id=c.row_id,
        source=c.source,
        license=c.license,
        messages=[*msgs, Message(role="assistant", content=target)],
        rag_context=c.chunks,
        variant=c.variant,
        retrieval=c.record,
    )


def _opsd(c: Candidate, persona: str) -> OPSDRow:
    msgs = render_messages(c.prompt, c.chunks)
    return OPSDRow(
        id=c.row_id,
        source=c.source,
        license=c.license,
        messages=msgs,
        teacher_prompt=build_teacher_prompt([m.model_dump() for m in msgs], persona),
        teacher_id="voice",
        rag_context=c.chunks,
        variant=c.variant,
        retrieval=c.record,
    )


def opsd_chars(row: OPSDRow) -> int:
    """``len(teacher_prompt)`` plus the length of every message content (the guard's measure)."""
    return len(row.teacher_prompt or "") + sum(len(m.content) for m in row.messages)


def _eval(c: Candidate, target: str) -> EvalItem:
    return EvalItem(
        id=c.row_id,
        source=c.source,
        license=c.license,
        context=render_messages(c.prompt, c.chunks),
        reference=target,
        kind="voice",
        rag_context=c.chunks,
        retrieval=c.record,
        expected_behavior=EXPECTED[c.variant],
    )


def _doc_overlap(convs: Sequence[Conversation]) -> dict[str, Any]:
    """Articles (doc_id) of the gold sections per split, and their overlap with train."""
    docs: dict[str, set[str]] = {}
    for conv in convs:
        split = str((conv.meta or {}).get("assigned_split") or "")
        for g in ((conv.meta or {}).get("grounding") or {}).values():
            for ref in g.get("refs") or []:
                docs.setdefault(split, set()).add(str(ref["doc_id"]))
    train = docs.get("train", set())
    out: dict[str, Any] = {"docs_by_split": {s: len(v) for s, v in sorted(docs.items())}}
    for s in ("test", "eval"):
        v = docs.get(s, set())
        out[f"{s}_docs_also_in_train"] = len(v & train)
        out[f"{s}_docs_share_in_train"] = (len(v & train) / len(v)) if v else None
    return out


def retrieved_at(convs: Sequence[Conversation]) -> str | None:
    """The retrieve stage's timestamp: the latest ``called_at`` of its records (``None``: none)."""
    stamps = [
        str(r["record"]["called_at"])
        for conv in convs
        for r in ((conv.meta or {}).get("retrieval") or {}).values()
        if (r.get("record") or {}).get("called_at")
    ]
    return max(stamps) if stamps else None


def build_variants(
    md2d_convs: Sequence[Conversation],
    filler_convs: Sequence[Conversation],
    chunks: Mapping[str, RagChunk],
    cfg: DataConfig,
    *,
    persona: str,
    retriever: Retriever,
    sent: set[tuple[str, int]] | None = None,
    label_splits: Sequence[str] = ("train",),
    link_phrases: Sequence[str] | None = None,
) -> VariantsResult:
    """Build every grounded row (module docstring). ``sent``: turns the label stage sent to the
    judge, so a missing label is ``label_failed`` rather than ``no_label``. ``label_splits``:
    the splits the label stage covered (``min_grounded_share`` counts those among train, test).

    ``chunks`` must hold every candidate id (retrieved and gold); see
    :func:`cx_voice.data.label.with_gold_chunks`.
    """
    g = cfg.grounded
    if g is None:
        raise ValueError("build_variants needs data.grounded")
    seed = cfg.split.seed
    rep = VariantReport(top_k=g.retriever.top_k, min_share=g.min_grounded_share)
    rep.label_splits = [s for s in ("train", "test", "eval") if s in label_splits]
    rep.share_splits = [s for s in ("train", "test") if s in label_splits]
    phrases = tuple(link_phrases) if link_phrases is not None else default_link_phrases()
    rep.link_phrases, rep.link_phrases_sha256 = list(phrases), link_phrases_sha256(phrases)
    md2d = sorted(md2d_convs, key=lambda c: c.conversation_id)
    stamp = retrieved_at(md2d)
    fillers = _Fillers.build(md2d, chunks)
    cands: list[Candidate] = []
    for conv in md2d:
        cands += _md2d_candidates(conv, cfg, chunks, fillers, rep, sent, phrases)
    holds: dict[str, list[tuple[str, str]]] = {}
    licenses = {c.conversation_id: c.license for c in filler_convs}
    for conv in sorted(filler_convs, key=lambda c: c.conversation_id):
        if conv.source != g.filler_source:
            continue
        found, hs = _abcd_candidates(conv, cfg, rep)
        cands += found
        holds.setdefault(split_of(conv, cfg.split), []).extend(hs)
    pools = _hold_pools(holds)
    rep.hold_pool = Counter({s: len(p.texts) for s, p in pools.items()})
    weights: dict[str, float] = {str(k): float(v) for k, v in g.variants.items()}

    out = VariantsResult([], [], [], [], rep)
    for split in ("train", "test", "eval"):
        split_cands = [c for c in cands if c.split == split]
        for c in split_cands:
            pool = "grounded_eligible_nc" if c.grounded_eligible else f"{c.origin}.{c.variant}"
            rep.pools[(split, pool)] += 1
        for c in _select(split, split_cands, weights, seed, rep):
            target = _finalise(
                c, pools.get(split), seed, retriever, g.retriever.top_k, stamp, rep, licenses
            )
            if target is None:
                continue
            reason, opsd_reason = _secret_reason(c, target, split)
            if reason is not None and split == "eval":
                rep.secret_ask_kept[f"eval.{c.origin}.{reason}"] += 1  # frozen: counted only
            elif reason is not None:
                rep.drops[f"secret_ask.{split}.{c.origin}.{reason}"] += 1
                _unuse_hold(c, target, rep)
                continue
            if opsd_reason is not None:
                rep.drops[f"secret_ask.opsd.{c.origin}.{opsd_reason}"] += 1
            _emit(c, target, split, persona, out, rep, opsd=opsd_reason is None)
    _share(rep, g.min_grounded_share)
    rep.doc_overlap = _doc_overlap(md2d)
    return out


def _secret_reason(c: Candidate, target: str, split: str) -> tuple[str | None, str | None]:
    """``(row reason, OPSD-only reason)`` for a selected row (spec 2.6, task 1.6b; the voice rule
    of :func:`cx_voice.data.format.secret_drop_reason`). The row reason: the prompt or the final
    target shows an agent asking for a secret, or (ABCD) naming or accepting one; the row (and
    its OPSD prompt) leaves the data, never rewritten or replaced. The OPSD-only reason (train):
    the prompt ends on a volunteered secret the on-policy reply could accept; as in the voice
    build only the OPSD row goes and the SFT row, whose target declines it, stays. The frozen
    ``eval`` split is never dropped: its reason is only counted.

    The OPSD-only reason does not occur today: ``offered`` is ABCD-only
    (``format.OFFERED_SECRET_SOURCES``) and needs a target that declines the secret, which hold
    and small-talk selection never picks, so such rows drop whole as
    ``secret_ask.train.abcd.offered``. It mirrors the voice rule for when selection can."""
    msgs = [*c.prompt, Message(role="assistant", content=target)]
    reason = secret_drop_reason(msgs, c.source, open_end=False)
    if reason is not None or split != "train":
        return reason, None
    return None, secret_drop_reason(c.prompt, c.source, open_end=True)


def _unuse_hold(c: Candidate, target: str, rep: VariantReport) -> None:
    """Take a secret-dropped row out of the hold report (the pool keeps its draw, so the other
    rows' holds do not move)."""
    if rep.hold_sources.pop(c.row_id, None) is None:
        return
    rep.hold_use[target] -= 1
    if rep.hold_use[target] <= 0:
        del rep.hold_use[target]


def _share(rep: VariantReport, min_share: float) -> None:
    """``min_grounded_share`` on supply over :attr:`VariantReport.share_splits` (spec 3.4)."""
    sp = rep.share_splits
    rep.grounded_rows = sum(rep.rows[(s, "grounded")] for s in sp)
    rep.grounded_supply_before = sum(rep.available[(s, "grounded")] for s in sp)
    # re-checked after option (a): converted turns are no longer grounded supply
    rep.grounded_supply = rep.grounded_supply_before - sum(
        n for (s, _), n in rep.converted.items() if s in sp
    )
    rep.eligible_turns = sum(rep.eligible[s] for s in sp)
    rep.labelled_eligible_turns = sum(rep.labelled_eligible[s] for s in sp)
    rep.share = rep.grounded_supply / rep.eligible_turns if rep.eligible_turns else 0.0
    rep.projected_share = (
        rep.grounded_supply / rep.labelled_eligible_turns if rep.labelled_eligible_turns else None
    )
    rep.share_ok = rep.share >= min_share


def _finalise(
    c: Candidate,
    pool: _HoldPool | None,
    seed: int,
    retriever: Retriever,
    top_k: int,
    called_at: str | None,
    rep: VariantReport,
    hold_licenses: Mapping[str, str],
) -> str | None:
    """The target of a selected candidate (hold text / ABCD retrieval resolved), or None.

    A MultiDoc2Dial not_covered row whose target is ABCD text gets the SPDX expression of both
    licences (``Apache-2.0 AND MIT``); ``source`` stays the conversation's (lineage of the prompt).
    """
    if c.variant == "not_covered" and c.origin == "md2d":
        got = pool.assign(seed, c.row_id) if pool else None
        if got is None:
            rep.drops["not_covered.no_hold_text"] += 1
            return None
        c.target, c.hold_id = got
        rep.hold_use[got[0]] += 1
        rep.hold_sources[c.row_id] = got[1]
        hold_license = hold_licenses.get(got[1].rsplit("#", 1)[0], "unknown")
        if hold_license != c.license:
            c.license = f"{c.license} AND {hold_license}"
    elif c.variant == "not_covered" and not _retrieve_abcd(
        c, retriever, top_k, called_at, rep.chunk_filters
    ):
        rep.drops["not_covered.abcd_no_retrieval"] += 1
        return None
    return c.target


def _count_links(lt: LinkTarget | None, split: str, rep: VariantReport) -> None:
    """Link counts of one written grounded row (rules 1 and 3)."""
    if lt is None:
        return
    rep.links_mapped += lt.mapped
    rep.links_mapped_rows += lt.mapped > 0
    if lt.appended is not None:
        rep.links_appended[lt.appended] += 1
    rep.main_not_linkable += lt.main_linkable is False
    rep.links_append_skipped += lt.append_skipped
    kind = "appended" if lt.appended else "mapped" if lt.mapped else "none"
    rep.links_by_split[(split, kind)] += 1


def _emit(
    c: Candidate,
    target: str,
    split: str,
    persona: str,
    out: VariantsResult,
    rep: VariantReport,
    *,
    opsd: bool = True,
) -> SFTRow | EvalItem:
    row: SFTRow | EvalItem
    if split == "train":
        row = _sft(c, target)
        out.sft_train.append(row)
        prompt_row = _opsd(c, persona)  # the prompt only: no target
        if not opsd:
            pass  # an OPSD-only secret-ask drop (counted by the caller)
        elif opsd_chars(prompt_row) > MAX_OPSD_CHARS:
            rep.drops[f"{c.variant}.opsd_too_long"] += 1
        else:
            out.opsd_voice.append(prompt_row)
    elif split == "test":
        row = _sft(c, target)
        out.sft_test.append(row)
    else:
        row = _eval(c, target)
        out.eval_items.append(row)
    rep.rows[(split, c.variant)] += 1
    if c.converted:
        rep.converted_rows[(split, c.domain)] += 1
        rep.converted_filler_rows += c.filler
    rep.domain_variant[(split, c.domain, c.variant)] += 1
    rep.origin_variant[(split, c.origin, c.variant)] += 1
    rep.chunk_counts[(c.variant, len(c.chunks))] += 1
    rep.fillers[c.variant] += c.filler
    rep.gold_injected += c.gold_injected
    if c.variant == "grounded":
        rep.supports_shown[(split, len(c.supports))] += 1
        _count_links(c.link, split, rep)
    rep.chunks_with_numbers += sum(bool(BRACKET_MARKER_RE.search(x.content)) for x in c.chunks)
    rep.chunks_shown += len(c.chunks)
    rep.chunks_with_url += sum(bool(x.url) for x in c.chunks)
    rep.chunks_by_link_source.update(x.link_source or "none" for x in c.chunks)
    rep.targets_with_url[c.variant] += bool(URL_RE.search(target))
    return row


def manifest_metrics(m: Mapping[str, Any]) -> dict[str, float]:
    """Flat ``variants.*`` MLflow metrics from a grounded manifest."""
    gs = m["grounded_share"]
    out = {
        "variants.grounded_share": float(gs["share"]),
        "variants.grounded_supply": float(gs["grounded_supply"]),
        "variants.skipped_files": float(len(m.get("skipped_files") or {})),
    }
    if gs.get("projected_share") is not None:
        out["variants.grounded_share_projected"] = float(gs["projected_share"])
    for split, per in (m.get("mix") or {}).items():
        for v, row in per.items():
            for k in ("target", "planned", "shortfall", "converted"):
                out[f"variants.mix.{split}.{v}.{k}"] = float(row[k])
    for split, per in m["rows"].items():
        out.update({f"variants.rows.{split}.{v}": float(n) for v, n in per.items()})
    out.update({f"variants.drop.{k}": float(n) for k, n in m["drops"].items()})
    urls = m.get("urls") or {}
    for k in ("chunks_shown", "chunks_with_url", "chunks_linkable", "chunks_not_linkable"):
        if isinstance(urls.get(k), int):
            out[f"variants.urls.{k}"] = float(urls[k])
    links = m.get("links") or {}
    for k in (
        "mapped",
        "appended",
        "main_not_linkable",
        "append_skipped_too_long",
        "rows_with_mapped_link",
    ):
        if isinstance(links.get(k), int):
            out[f"variants.links.{k}"] = float(links[k])
    out.update(
        {f"variants.links.drop.{r}": float(n) for r, n in (links.get("drops") or {}).items()}
    )
    out.update(
        {
            f"variants.urls.targets.{v}": float(n)
            for v, n in (urls.get("targets_with_url") or {}).items()
        }
    )
    return out


# --- writer ----------------------------------------------------------------------------------


def _jsonl(rows: Sequence[SFTRow | OPSDRow | EvalItem]) -> bytes:
    lines = (json.dumps(jsonl_dict(r), ensure_ascii=False) for r in rows)
    return "".join(f"{ln}\n" for ln in lines).encode("utf-8")


SKIP_EMPTY_EVAL: Final = "empty_eval_full_build"
SKIP_UNSCORED_EVAL: Final = "unscored_not_frozen"
SKIP_PARTIAL_EVAL: Final = "partial_not_frozen"


def freeze_digest(blob: bytes) -> str:
    """SHA-256 of an eval file's content with every ``retrieval.called_at`` left out.

    The freeze check compares this, not the raw bytes: a re-run of the retrieve stage changes
    the call time of every record but not what the eval item says (G.9 review).
    """
    h = hashlib.sha256()
    for line in blob.splitlines():
        row = json.loads(line)
        ret = row.get("retrieval")
        rec = json.loads(ret) if isinstance(ret, str) else ret
        if isinstance(rec, dict):
            rec.pop("called_at", None)
            row["retrieval"] = rec
        h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n")
    return h.hexdigest()


def _check_build_dir(frozen: Path, data: bytes) -> bytes:
    """Same-directory check: an existing frozen file keeps its bytes when the content is equal."""
    kept = frozen.read_bytes()
    try:
        same = freeze_digest(kept) == freeze_digest(data)
    except (ValueError, AttributeError):  # not JSON lines: a damaged frozen file
        raise FrozenEvalError(f"{frozen} exists but cannot be read as an eval file") from None
    if not same:
        raise FrozenEvalError(f"{frozen} exists with different content; bump the eval version")
    return kept  # same content: keep the frozen bytes (and their sha256)


def _freeze_eval(
    res: VariantsResult,
    out_dir: Path,
    eval_name: str,
    data: bytes,
    *,
    scored: bool,
    check_frozen: bool,
    ctx: fz.FreezeContext,
    eval_version: int,
) -> tuple[bytes, dict[str, Any]]:
    """Take the freeze decision under the index lock (spec 2.4): blob, index entry, then the
    build-directory file. Returns the bytes of the file and its ``eval_freeze`` record."""
    info = template_info()
    prov = ctx.provenance
    if not prov.mlflow_run_id:  # an entry without a run would break the lineage the index is for
        raise fz.FreezeRefused("a build that freezes the grounded eval needs an MLflow run")
    frozen = out_dir / eval_name
    try:
        with ctx.index.transaction() as tx:
            plan = tx.decide(
                template_id=str(info["id"]),
                template_sha256=str(info["sha256"]),
                eval_version=eval_version,
                data=data,
                content_digest=freeze_digest(data),
                rows=len(res.eval_items),
                scored=scored,
                freeze_unscored_eval=ctx.freeze_unscored_eval,
                replace_provisional_eval=ctx.replace_provisional_eval,
                provenance=fz.Provenance(
                    str(out_dir.resolve()), prov.config_hash, prov.mlflow_run_id, prov.git_sha,
                    prov.git_dirty,
                ),
            )  # fmt: skip
            out = plan.data  # the index decides the bytes (entry, blob, file and manifest agree)
            if plan.state != "replaced" and check_frozen and frozen.exists():
                _check_build_dir(frozen, plan.data)  # refuses different content, before any write
            path = tx.commit(plan)
            frozen.parent.mkdir(parents=True, exist_ok=True)
            frozen.write_bytes(out)
    except fz.FreezeConflict as exc:
        raise FrozenEvalError(str(exc)) from None
    ctx.warnings.extend(plan.warnings)
    if path is not None:
        _log_key(ctx, plan.key)
    record = fz.freeze_record(
        ctx.index, plan.key, plan.current, plan.state, tag=plan.key.tag,
        template_id=plan.key.template_id, eval_version=eval_version, scored=scored,
    )  # fmt: skip
    return out, record


def _log_key(ctx: fz.FreezeContext, key: fz.FreezeKeyFile) -> None:
    """MLflow copy of a key-file write; a failure warns (the local file is the truth)."""
    if ctx.log_artifact is None:
        return
    try:
        ctx.log_artifact(f"{fz.ARTIFACT_DIR}/{key.tag}.json", key.text())
    except Exception as exc:
        ctx.warnings.append(
            f"eval_freeze artifact not logged ({type(exc).__name__}): log {key.tag}.json again "
            f"on run {ctx.provenance.mlflow_run_id} (docs/runbooks/grounded-training.md, "
            "Freeze index recovery)"
        )


def _skipped_record(
    eval_version: int, scored: bool | None, state: fz.FreezeState
) -> dict[str, Any]:
    info = template_info()
    return {
        "index": None, "tag": fz.grounded_tag(eval_version), "template_id": info["id"],
        "eval_version": eval_version, "sha256": None, "content_digest": None, "scored": scored,
        "provisional": True if state == "pilot" else None, "state": state, "frozen_at": None,
        "mlflow_run_id": None, "supersedes": None,
    }  # fmt: skip


def write_variants(
    res: VariantsResult,
    out_dir: Path,
    eval_version: int,
    *,
    pilot: bool,
    note: Callable[[str], None] | None = None,
    scored: bool | None = None,
    check_frozen: bool = True,
    freeze: fz.FreezeContext | None = None,
    partial: bool = False,
    persona: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write the grounded files and ``grounded/manifest.json``; returns the manifest.

    ``persona``: version and sha256 of the teacher persona in the grounded ``teacher_prompt``
    rows (task 3.6), recorded as ``persona`` when given.

    ``scored``: whether the ABCD filler conversations went through v1 scoring (``min_score``);
    recorded as ``scored`` in the manifest (``None``: not known). An unscored build's ABCD
    ``small_talk`` / ``not_covered`` rows and eval items are not filtered by ``min_score``.
    ``partial``: a PARTIAL build (stored-only, turns unscored): unscored, never freezes.

    The grounded eval file is frozen like the plain one: an existing file of this version with
    different content raises :class:`~cx_voice.data.format.FrozenEvalError`; content is compared
    with :func:`freeze_digest` (``retrieval.called_at`` ignored), and when it is equal the
    existing file is kept byte for byte, so a rebuild never changes the frozen sha256. A full
    (non-pilot) build never writes or freezes an EMPTY eval file (eval turns not labelled): it is
    skipped, warned about and counted (``skipped_files``, metric ``variants.skipped_files``).

    With ``freeze`` (G.11, spec 2.4 Grounded eval freeze) a full build also takes its decision
    from the freeze index (build x index table): an unscored build without
    ``freeze_unscored_eval`` and a PARTIAL build write no eval file; a pilot never reads or writes
    the index. Without ``freeze`` only the build-directory check above applies.
    """
    eval_name = grounded_eval_path(eval_version)
    say = note or (lambda _m: None)
    files: dict[str, Sequence[SFTRow | OPSDRow | EvalItem]] = {
        GROUNDED_SFT_TRAIN: res.sft_train,
        GROUNDED_SFT_TEST: res.sft_test,
        GROUNDED_OPSD_VOICE: res.opsd_voice,
        eval_name: res.eval_items,
    }
    record: dict[str, Any] | None = None
    if not pilot and not res.eval_items:
        del files[eval_name]
        res.report.skipped_files[eval_name] = SKIP_EMPTY_EVAL
        say(
            f"WARNING: {eval_name} would be empty (eval turns are not labelled: "
            "--label-splits); not written or frozen"
        )
        record = _skipped_record(eval_version, scored, "skipped")
    elif freeze is not None and not pilot and partial:
        del files[eval_name]
        res.report.skipped_files[eval_name] = SKIP_PARTIAL_EVAL
        say(f"WARNING: PARTIAL build: {eval_name} is not written or frozen")
        record = _skipped_record(eval_version, False, "skipped")
    elif freeze is not None and not pilot and not scored and not freeze.freeze_unscored_eval:
        del files[eval_name]
        res.report.skipped_files[eval_name] = SKIP_UNSCORED_EVAL
        say(
            f"WARNING: unscored build: {eval_name} is not written or frozen "
            "(--freeze-unscored-eval makes a provisional freeze)"
        )
        record = _skipped_record(eval_version, False, "skipped")
    elif freeze is not None and pilot:
        record = _skipped_record(eval_version, bool(scored), "pilot")
    blobs = {name: _jsonl(rows) for name, rows in files.items()}
    frozen = out_dir / eval_name
    written: set[str] = set()
    if freeze is not None and eval_name in blobs and not pilot and record is None:
        blobs[eval_name], record = _freeze_eval(
            res, out_dir, eval_name, blobs[eval_name], scored=bool(scored),
            check_frozen=check_frozen, ctx=freeze, eval_version=eval_version,
        )  # fmt: skip
        written.add(eval_name)
        for warning in freeze.warnings:
            say(f"WARNING: {warning}")
    elif check_frozen and eval_name in blobs and frozen.exists():
        blobs[eval_name] = _check_build_dir(frozen, blobs[eval_name])
    entries: dict[str, Any] = {}
    for name, rows in files.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name not in written:
            path.write_bytes(blobs[name])
        by_variant = Counter(
            (r.expected_behavior if isinstance(r, EvalItem) else r.variant) or "" for r in rows
        )
        entries[name] = {
            "rows": len(rows),
            "by_variant": dict(sorted(by_variant.items())),
            "by_source": dict(sorted(Counter(r.source for r in rows).items())),
            "sha256": hashlib.sha256(blobs[name]).hexdigest(),
        }
    wrote_eval = eval_name in files
    manifest = {
        "eval_version": eval_version,
        "student_system_sha256": neutral_system_sha256(),  # grounded rows stay neutral (spec 2.6)
        "scored": scored,
        "provisional": (record["provisional"] if record else None) if wrote_eval else None,
        "eval_freeze": record,
        "files": entries,
        **({"persona": dict(persona)} if persona is not None else {}),
        **res.report.as_dict(),
    }
    (out_dir / GROUNDED_MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "EXPECTED",
    "GROUNDED_MANIFEST",
    "GROUNDED_OPSD_VOICE",
    "GROUNDED_SFT_TEST",
    "GROUNDED_SFT_TRAIN",
    "MAX_HOLD_REUSE",
    "NC_MD2D_MIN_SHARE",
    "MAX_DOCS_CHARS",
    "MAX_OPSD_CHARS",
    "opsd_chars",
    "Candidate",
    "GroundedShareError",
    "Plan",
    "VariantReport",
    "VariantsResult",
    "build_variants",
    "retrieved_at",
    "small_talk_supply",
    "manifest_metrics",
    "write_variants",
    "freeze_digest",
    "grounded_eval_path",
    "BRACKET_MARKER_RE",
    "is_generic_hold",
    "is_request",
    "is_small_talk_pair",
    "plan_counts",
]

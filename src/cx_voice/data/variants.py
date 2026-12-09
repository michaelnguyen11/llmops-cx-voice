"""Variants stage of the grounded build (G.4, ADR-018): grounded, not_covered, small_talk rows.

Runs after ``label`` (G.3). Input: the MultiDoc2Dial conversations with ``meta.retrieval`` (G.2) and
``meta.grounding_labels`` (G.3), the retrieved chunk store, and the ``filler_source`` (ABCD)
conversations of the plain build after clean / redact / de-macro (/ score): the same in-memory list
the plain format reads, never a second load. Output: rows for ``grounded/sft/{train,dev}.jsonl``,
``grounded/opsd/voice.jsonl`` and ``grounded/eval/eval-grounded-vE.jsonl`` plus a manifest.

Targets are always real human agent text. Claude only labelled the chunks (G.3); nothing here
writes text. Citation markers come from G.5 through :class:`CiteHook` (train/dev grounded targets).

Variants (spec 2.2, 2.7; owner rules)
-------------------------------------
``grounded`` (MultiDoc2Dial): a labelled turn with factual claims, ALL of them supported
(``all_claims_supported``) and at least one ``supports`` chunk. Shown: every ``supports`` candidate
plus ``distractors.min..max`` chunks labelled ``irrelevant`` (``partial`` chunks are never shown:
they neither back the reply nor are clearly irrelevant); when the turn has fewer irrelevant chunks
than ``distractors.min``, cross-domain fillers (below) top it up. Order shuffled with a seeded RNG
per row. The target is the real reply; a reply with a URL or a literal ``[n]`` is dropped.

``not_covered``, two origins:

- MultiDoc2Dial (at least :data:`NC_MD2D_MIN_SHARE` of the variant): a labelled turn whose real
  reply has factual claims and at least one ``supports`` chunk (the question is answerable from the
  docs). Its ``supports`` AND ``partial`` chunks are removed (``retrieval.removed_ids``) and only
  chunks labelled ``irrelevant`` are kept; with none, cross-domain fillers are used
  (``retrieval.distractor_ids``). The target is a real, generic ABCD hold turn from the same split
  (:func:`is_generic_hold`), picked by a seeded hash of the row id, each text used at most
  :data:`MAX_HOLD_REUSE` times per split. Turns that cannot be grounded rows (unsupported claims,
  no irrelevant chunk, URL, ...) are used first; grounded-eligible turns are moved over only as
  needed to reach the ratio.
- ABCD-native (the rest): an ABCD conversation at a real generic hold turn, with the chunks the
  grounded retriever returns for the ABCD customer message (government docs for a retail
  question: irrelevant by construction, *assumed*, not labelled).

``small_talk`` (both corpora): a customer greeting / thanks / closing answered by an agent
greeting / thanks / closing / "anything else?" (:func:`is_small_talk_pair`); no context.

Cross-domain fillers: chunks retrieved for conversations of the same split in a different
MultiDoc2Dial domain (content of at least :data:`FILLER_MIN_CHARS` characters), picked by a seeded
RNG per row.

Mix and refusal
---------------
Per split, the counts follow ``grounded.variants``: the largest total N such that
``round(w * N)`` fits each variant's pool, with the not_covered MultiDoc2Dial share at least
:data:`NC_MD2D_MIN_SHARE` (see :func:`plan_counts`); the rest is dropped as ``ratio_trim``.
``min_grounded_share`` = grounded SFT rows (train + dev) / eligible MultiDoc2Dial agent turns of
train + dev (spec 3.4: a customer message precedes it, read as the message right before it, the
only case that can become a row; and it is not small talk). A full build below the threshold
raises :class:`GroundedShareError` (a :class:`~cx_voice.data.format.MixError`, exit 1); a pilot
build records a warning. Rows of a conversation stay in its split: train -> SFT train and
OPSD prompts, dev -> SFT dev, eval -> eval items (``expected_behavior`` answer / abstain /
small_talk). Turns of a split that the label stage did not cover are skipped (``no_label``; G.3
labels train turns only, so dev and eval need the owner-approved full run).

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
from pathlib import Path
from typing import Any, Final, Protocol, cast

from cx_voice.common.config import DataConfig
from cx_voice.common.prompts import student_system_sha256
from cx_voice.common.rag_prompt import render_messages, template_info
from cx_voice.common.schemas import (
    CITATION_RE,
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
from cx_voice.data.format import (
    FrozenEvalError,
    MixError,
    Split,
    _skip_reason,
    history_messages,
    split_of,
)
from cx_voice.data.retrieve import Retriever, build_query, last_customer_message
from cx_voice.train.privileged import build_teacher_prompt

# --- knobs (module constants: GroundedConfig is a contract and has no field for them) ----------

NC_MD2D_MIN_SHARE: Final = 0.7
"""Minimum share of MultiDoc2Dial rows among ``not_covered`` rows (domain-shortcut guard)."""
MAX_HOLD_REUSE: Final = 10
"""Max uses of one ABCD hold text as a MultiDoc2Dial ``not_covered`` target, per split."""
FILLER_MIN_CHARS: Final = 80
"""Cross-domain filler chunks shorter than this are not used (title-only sections)."""
MAX_TARGET_CHARS: Final = 1000
"""Longer real replies are dropped (``too_long``); MultiDoc2Dial p99 is ~330 characters."""
MAX_DOCS_CHARS: Final = 12000
"""Rows whose rendered documents block is longer are dropped (``too_long``)."""
HOLD_MIN_WORDS: Final = 3
HOLD_MAX_WORDS: Final = 20
HOLD_MAX_CHARS: Final = 160
SMALL_TALK_MAX_WORDS: Final = 20
SMALL_TALK_CUSTOMER_MAX_WORDS: Final = 15
SMALL_TALK_SENTENCE_WORDS: Final = 9
MAX_SMALL_TALK_DUP: Final = 3
"""Identical small-talk exchanges (e.g. MultiDoc2Dial's many "hi" / "hi") kept per split."""
MD2D: Final = "multidoc2dial"
ABCD_DOMAIN: Final = "abcd"

GROUNDED_SFT_TRAIN: Final = "grounded/sft/train.jsonl"
GROUNDED_SFT_DEV: Final = "grounded/sft/dev.jsonl"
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
    no digits or prices, no URL, no ``[n]``, no retail / product / account nouns, no names.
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
        and not CITATION_RE.search(t)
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
        and not CITATION_RE.search(text)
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


# --- hooks and helpers -----------------------------------------------------------------------


@dataclass(frozen=True)
class CiteRequest:
    """One selected grounded train/dev row for the G.5 citation stage (``cite.CiteItem``).

    ``chunks`` is the row's FINAL ``rag_context`` (after the seeded shuffle), so a ``[n]`` the
    citation stage assigns is the n-th chunk the model is shown; ``labels`` maps each chunk id to
    its G.3 label (cross-domain fillers: ``irrelevant``); ``context`` is the customer message.
    """

    key: str
    reply: str
    chunks: Sequence[RagChunk]
    labels: Mapping[str, str]
    context: str


class CiteHook(Protocol):
    """G.5 hook (:class:`cx_voice.data.grounded.CiteStage` wires ``cite.run_cite_stage``).

    ``__call__`` runs once for all selected grounded train/dev rows: ``key -> cited target``
    (only ``[n]`` markers inserted) or ``None`` to drop the row (counted
    ``grounded.cite_dropped``; the stage keeps the reason). ``verify`` is called with each written
    row's ``rag_context`` and raises unless it is the order the markers were assigned for
    (``cite.assert_matches``). Eval references and OPSD prompts are never cited. Targets with a
    URL or a literal ``[n]`` never reach it (dropped as ``has_url`` / ``preexisting_bracket``).
    """

    def __call__(self, items: Sequence[CiteRequest]) -> Mapping[str, str | None]: ...

    def verify(self, key: str, rag_context: Sequence[RagChunk]) -> None: ...

    def summary(self) -> dict[str, Any] | None: ...


class NoCitations:
    """Default hook: grounded targets stay the plain real reply (``--no-cite``, unit tests)."""

    def __call__(self, items: Sequence[CiteRequest]) -> dict[str, str | None]:
        return {it.key: it.reply for it in items}

    def verify(self, key: str, rag_context: Sequence[RagChunk]) -> None:
        return None

    def summary(self) -> dict[str, Any] | None:
        return None


no_citations: Final = NoCitations()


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
    labels: list[str] = field(default_factory=list)
    """G.3 label of each shown chunk, in ``chunks`` order (grounded rows; for G.5)."""
    """1-based positions of the supports chunks in ``chunks`` (grounded rows; for G.5)."""
    filler: bool = False
    """Cross-domain fillers were used."""
    gold_injected: bool = False
    """A supports chunk is a gold section the retriever did not return."""
    grounded_eligible: bool = False
    """A MultiDoc2Dial not_covered candidate that could also be a grounded row."""
    hold_id: str | None = None
    """``<abcd conversation id>#<turn>`` of the hold target (MultiDoc2Dial not_covered)."""
    conv: Conversation | None = None
    turn: int = -1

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
    eligible_turns: int = 0
    labelled_eligible_turns: int = 0
    grounded_rows: int = 0
    share: float = 0.0
    min_share: float = 0.0
    share_ok: bool = True
    doc_overlap: dict[str, Any] = field(default_factory=dict)
    top_k: int = 0
    chunks_with_numbers: int = 0
    cite: dict[str, Any] | None = None
    """The citation stage summary (``None``: targets not cited)."""
    """Shown chunks whose content holds a literal ``[n]`` (clash with citation numbering)."""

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
            "grounded_share": {
                "grounded_rows": self.grounded_rows,
                "eligible_turns": self.eligible_turns,
                "labelled_eligible_turns": self.labelled_eligible_turns,
                "share": self.share,
                "min_grounded_share": self.min_share,
                "ok": self.share_ok,
            },
            "doc_overlap": self.doc_overlap,
            "chunks_with_bracket_numbers": self.chunks_with_numbers,
            "cite": self.cite,
        }


@dataclass
class VariantsResult:
    sft_train: list[SFTRow]
    sft_dev: list[SFTRow]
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

    by_split: dict[str, list[tuple[str, str, str]]]
    """Split -> ``(domain, chunk id, doc id)``."""

    @classmethod
    def build(cls, convs: Sequence[Conversation], chunks: Mapping[str, RagChunk]) -> _Fillers:
        seen: dict[str, set[tuple[str, str, str]]] = {}
        for conv in convs:
            split = str((conv.meta or {}).get("assigned_split") or "")
            for r in ((conv.meta or {}).get("retrieval") or {}).values():
                for cid in r.get("chunk_ids") or []:
                    c = chunks.get(cid)
                    if c is None or len(c.content) < FILLER_MIN_CHARS:
                        continue
                    seen.setdefault(split, set()).add((c.knowledge_domain or "", cid, _doc_of(c)))
        return cls({s: sorted(v, key=lambda t: t[1]) for s, v in seen.items()})

    def pick(
        self,
        split: str,
        domain: str,
        n: int,
        rng: random.Random,
        avoid: set[str],
        avoid_docs: frozenset[str] | set[str] = frozenset(),
    ) -> list[str]:
        pool = [
            cid
            for d, cid, doc in self.by_split.get(split, [])
            if d != domain and cid not in avoid and doc not in avoid_docs
        ]
        return rng.sample(pool, min(n, len(pool)))


def _md2d_candidates(
    conv: Conversation,
    cfg: DataConfig,
    chunks: Mapping[str, RagChunk],
    fillers: _Fillers,
    rep: VariantReport,
    sent: set[tuple[str, int]] | None,
) -> list[Candidate]:
    assert cfg.grounded is not None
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
        if not small and split != "eval":
            rep.eligible_turns += 1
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
        if split != "eval":
            rep.labelled_eligible_turns += 1
        by_label: dict[str, list[str]] = {"supports": [], "partial": [], "irrelevant": []}
        for cid, lab in labels["chunks"].items():
            by_label.setdefault(str(lab), []).append(cid)
        record = _record(conv, i)
        if record is None:
            rep.drops["md2d.no_retrieval"] += 1
            continue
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
            banned = _gold_docs(conv, i, chunks) | {
                _doc_of(chunks[c]) for c in [*supports, *by_label["partial"]] if c in chunks
            }
            keep = [
                cid
                for cid in by_label["irrelevant"]
                if cid in chunks and _doc_of(chunks[cid]) not in banned
            ]
            if len(keep) < len([c for c in by_label["irrelevant"] if c in chunks]):
                rep.drops["not_covered.irrelevant_same_doc_removed"] += 1
            n_show = rng.randint(dmin, dmax) + 1
            filler = False
            if not keep:
                removed = set(supports) | set(by_label["partial"])
                keep = fillers.pick(split, domain, n_show, rng, removed, banned)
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
                        "removed_ids": [*supports, *by_label["partial"]],
                        "distractor_ids": added or None,
                    }
                )
                nc = _cand("not_covered", conv, i, split, prompt, None)
                nc.chunks, nc.record, nc.filler = shown, rec, filler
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
                avoid = set(supports) | set(by_label["partial"]) | set(irr)
                irr += fillers.pick(split, domain, dmin - len(irr), rng, avoid)
                filler = True
            sup = [chunks[c] for c in supports if c in chunks]
            if len(irr) < dmin or not sup:
                reason = "no_irrelevant" if sup else "no_supports"
            else:
                shown = [*sup, *(chunks[c] for c in irr)]
                rng.shuffle(shown)
                if _docs_chars(shown) > MAX_DOCS_CHARS:
                    reason = "too_long"
                else:
                    sup_ids = set(supports)
                    rec = record.model_copy(
                        update={"distractor_ids": [c.id for c in shown if c.id not in sup_ids]}
                    )
                    g = _cand("grounded", conv, i, split, prompt, reply)
                    g.chunks, g.record, g.filler = shown, rec, filler
                    g.supports = [n for n, c in enumerate(shown, 1) if c.id in sup_ids]
                    # fillers are unlabelled: irrelevant by construction (another domain)
                    g.labels = [str(labels["chunks"].get(c.id, "irrelevant")) for c in shown]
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
    if URL_RE.search(reply):
        return "has_url"
    if CITATION_RE.search(reply):
        return "preexisting_bracket"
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
    """Small-talk and hold candidates of one ABCD conversation, and its hold texts (with ids)."""
    split = split_of(conv, cfg.split)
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
        reason = _skip_reason(conv, i, cfg.score.min_score, allow_short=small)
        if reason is not None:
            rep.drops[f"abcd.{reason}"] += 1
            continue
        if hold:
            holds.append((text, f"{conv.conversation_id}#{i}"))
        if prompt is None or shown is None:
            continue
        variant: Variant = "small_talk" if small else "not_covered"
        if variant == "not_covered" and is_small_talk_customer(shown):
            continue  # a hold after "thanks" is not an answer to an uncovered question
        out.append(_cand(variant, conv, i, split, prompt, text))
    return out, holds


# --- mix -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    grounded: int
    nc_md2d_free: int
    """MultiDoc2Dial not_covered rows from turns that are not grounded-eligible."""
    nc_md2d_moved: int
    """MultiDoc2Dial not_covered rows taken from grounded-eligible turns."""
    nc_abcd: int
    small_talk: int


def plan_counts(
    *,
    grounded: int,
    nc_free: int,
    nc_abcd: int,
    small_talk: int,
    weights: Mapping[str, float],
    md2d_share: float = NC_MD2D_MIN_SHARE,
    movable: int | None = None,
) -> Plan:
    """Largest total N with ``round(w_v * N)`` rows per variant that the pools can fill.

    ``grounded`` turns can also be MultiDoc2Dial not_covered rows (moved), ``nc_free`` only the
    latter. not_covered rows are at least ``md2d_share`` MultiDoc2Dial (more when ABCD runs out).
    ``movable`` (default all of ``grounded``) is how many grounded turns also have a not_covered
    candidate (a customer turn that is no request has none).
    """
    movable = grounded if movable is None else min(movable, grounded)
    wg, wn, ws = (float(weights.get(v, 0.0)) for v in ("grounded", "not_covered", "small_talk"))
    for n in range(grounded + nc_free + nc_abcd + small_talk, 0, -1):
        g, nc, st = round(wg * n), round(wn * n), round(ws * n)
        if g > grounded or st > small_talk:
            continue
        md = max(math.ceil(md2d_share * nc - 1e-9), nc - nc_abcd)
        if md > nc_free + min(movable, grounded - g):
            continue
        free = min(nc_free, md)
        return Plan(g, free, md - free, nc - md, st)
    return Plan(0, 0, 0, 0, 0)


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _cap_duplicates(st: Sequence[Candidate], seed: int, rep: VariantReport) -> list[Candidate]:
    """At most :data:`MAX_SMALL_TALK_DUP` small-talk rows per identical exchange (per split)."""
    seen: Counter[tuple[str, str]] = Counter()
    out: list[Candidate] = []
    for c in sorted(st, key=lambda c: c.key(seed)):
        k = (_norm(c.prompt[-1].content), _norm(c.target or ""))
        seen[k] += 1
        if seen[k] > MAX_SMALL_TALK_DUP:
            rep.drops["small_talk.duplicate"] += 1
        else:
            out.append(c)
    return out


def _top(cands: Iterable[Candidate], n: int, seed: int) -> list[Candidate]:
    return sorted(cands, key=lambda c: c.key(seed))[:n]


def _select(
    cands: Sequence[Candidate], weights: Mapping[str, float], seed: int, rep: VariantReport
) -> list[Candidate]:
    """One split: apply :func:`plan_counts`; every turn ends up in at most one variant."""
    g_all = [c for c in cands if c.variant == "grounded"]
    nc_md = [c for c in cands if c.variant == "not_covered" and c.origin == "md2d"]
    nc_free = [c for c in nc_md if not c.grounded_eligible]
    nc_shared = {c.row_id: c for c in nc_md if c.grounded_eligible}
    nc_ab = [c for c in cands if c.variant == "not_covered" and c.origin == "abcd"]
    st = _cap_duplicates([c for c in cands if c.variant == "small_talk"], seed, rep)
    plan = plan_counts(
        grounded=len(g_all),
        nc_free=len(nc_free),
        nc_abcd=len(nc_ab),
        small_talk=len(st),
        weights=weights,
        movable=len(nc_shared),
    )
    moved = _top(nc_shared.values(), plan.nc_md2d_moved, seed)
    moved_ids = {c.row_id for c in moved}
    g_keep = _top((c for c in g_all if c.row_id not in moved_ids), plan.grounded, seed)
    # small talk: the scarce MultiDoc2Dial turns first (domain mix), then ABCD
    st_md = sorted((c for c in st if c.origin == "md2d"), key=lambda c: c.key(seed))
    st_ab = sorted((c for c in st if c.origin == "abcd"), key=lambda c: c.key(seed))
    picked = [
        *g_keep,
        *_top(nc_free, plan.nc_md2d_free, seed),
        *moved,
        *_top(nc_ab, plan.nc_abcd, seed),
        *(st_md + st_ab)[: plan.small_talk],
    ]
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
    c: Candidate, retriever: Retriever, top_k: int, clock: Callable[[], str]
) -> bool:
    """Chunks of the grounded retriever for an ABCD customer message (assumed irrelevant)."""
    assert c.conv is not None
    query = build_query(c.conv, c.turn)
    if query is None:
        return False
    before = Counter(retriever.drops)
    found = retriever.search(query, top_k=top_k)
    dropped = dict(Counter(retriever.drops) - before)
    shown: list[RagChunk] = []
    for x in found:
        if all(x.id != y.id for y in shown):
            shown.append(x)
    if not shown or _docs_chars(shown) > MAX_DOCS_CHARS:
        return False
    c.chunks = shown
    c.record = RetrievalRecord(
        backend=retriever.backend,
        index_name=retriever.index_name,
        index_version=retriever.index_version,
        query=query,
        top_k=top_k,
        called_at=clock(),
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
    for s in ("dev", "eval"):
        v = docs.get(s, set())
        out[f"{s}_docs_also_in_train"] = len(v & train)
        out[f"{s}_docs_share_in_train"] = (len(v & train) / len(v)) if v else None
    return out


def build_variants(
    md2d_convs: Sequence[Conversation],
    filler_convs: Sequence[Conversation],
    chunks: Mapping[str, RagChunk],
    cfg: DataConfig,
    *,
    persona: str,
    retriever: Retriever,
    clock: Callable[[], str],
    sent: set[tuple[str, int]] | None = None,
    cite: CiteHook = no_citations,
) -> VariantsResult:
    """Build every grounded row (module docstring). ``sent``: turns the label stage sent to the
    judge, so a missing label is ``label_failed`` rather than ``no_label``.

    ``chunks`` must hold every candidate id (retrieved and gold); see
    :func:`cx_voice.data.label.with_gold_chunks`.
    """
    g = cfg.grounded
    if g is None:
        raise ValueError("build_variants needs data.grounded")
    seed = cfg.split.seed
    rep = VariantReport(top_k=g.retriever.top_k, min_share=g.min_grounded_share)
    md2d = sorted(md2d_convs, key=lambda c: c.conversation_id)
    fillers = _Fillers.build(md2d, chunks)
    cands: list[Candidate] = []
    for conv in md2d:
        cands += _md2d_candidates(conv, cfg, chunks, fillers, rep, sent)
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
    ready: list[tuple[Candidate, str]] = []
    for split in ("train", "dev", "eval"):
        split_cands = [c for c in cands if c.split == split]
        for c in split_cands:
            pool = "grounded_eligible_nc" if c.grounded_eligible else f"{c.origin}.{c.variant}"
            rep.pools[(split, pool)] += 1
        for c in _select(split_cands, weights, seed, rep):
            target = _finalise(
                c, pools.get(split), seed, retriever, g.retriever.top_k, clock, rep, licenses
            )
            if target is not None:
                ready.append((c, target))
    requests = [
        CiteRequest(
            c.row_id,
            t,
            c.chunks,
            {ch.id: lab for ch, lab in zip(c.chunks, c.labels, strict=True)},
            last_customer_message(c.conv, c.turn) or "",
        )
        for c, t in ready
        if c.variant == "grounded" and c.split != "eval" and c.conv is not None
    ]
    cited = cite(requests) if requests else {}
    for c, target in ready:
        if c.variant == "grounded" and c.split != "eval":  # eval references stay plain
            got = cited.get(c.row_id)
            if got is None:
                rep.drops["grounded.cite_dropped"] += 1
                continue
            target = got
        row = _emit(c, target, c.split, persona, out, rep)
        if isinstance(row, SFTRow) and row.variant == "grounded":
            cite.verify(row.id, row.rag_context or [])
    rep.cite = cite.summary()
    rep.grounded_rows = rep.rows[("train", "grounded")] + rep.rows[("dev", "grounded")]
    rep.share = rep.grounded_rows / rep.eligible_turns if rep.eligible_turns else 0.0
    rep.share_ok = rep.share >= g.min_grounded_share
    rep.doc_overlap = _doc_overlap(md2d)
    return out


def _finalise(
    c: Candidate,
    pool: _HoldPool | None,
    seed: int,
    retriever: Retriever,
    top_k: int,
    clock: Callable[[], str],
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
    elif c.variant == "not_covered" and not _retrieve_abcd(c, retriever, top_k, clock):
        rep.drops["not_covered.abcd_no_retrieval"] += 1
        return None
    return c.target


def _emit(
    c: Candidate, target: str, split: str, persona: str, out: VariantsResult, rep: VariantReport
) -> SFTRow | EvalItem:
    row: SFTRow | EvalItem
    if split == "train":
        row = _sft(c, target)
        out.sft_train.append(row)
        out.opsd_voice.append(_opsd(c, persona))  # the prompt only: no target, no markers
    elif split == "dev":
        row = _sft(c, target)
        out.sft_dev.append(row)
    else:
        row = _eval(c, target)
        out.eval_items.append(row)
    rep.rows[(split, c.variant)] += 1
    rep.domain_variant[(split, c.domain, c.variant)] += 1
    rep.origin_variant[(split, c.origin, c.variant)] += 1
    rep.chunk_counts[(c.variant, len(c.chunks))] += 1
    rep.fillers[c.variant] += c.filler
    rep.gold_injected += c.gold_injected
    rep.chunks_with_numbers += sum(bool(CITATION_RE.search(x.content)) for x in c.chunks)
    return row


def manifest_metrics(m: Mapping[str, Any]) -> dict[str, float]:
    """Flat ``variants.*`` MLflow metrics from a grounded manifest."""
    out = {"variants.grounded_share": float(m["grounded_share"]["share"])}
    for split, per in m["rows"].items():
        out.update({f"variants.rows.{split}.{v}": float(n) for v, n in per.items()})
    out.update({f"variants.drop.{k}": float(n) for k, n in m["drops"].items()})
    cite = m.get("cite") or {}
    for k in ("items", "sent", "cited", "not_sent", "sentences_cited_share", "wall_seconds"):
        if isinstance(cite.get(k), int | float):
            out[f"cite.{k}"] = float(cite[k])
    out.update({f"cite.drop.{k}": float(n) for k, n in (cite.get("dropped") or {}).items()})
    return out


# --- writer ----------------------------------------------------------------------------------


def _jsonl(rows: Sequence[SFTRow | OPSDRow | EvalItem]) -> bytes:
    lines = (json.dumps(jsonl_dict(r), ensure_ascii=False) for r in rows)
    return "".join(f"{ln}\n" for ln in lines).encode("utf-8")


def write_variants(res: VariantsResult, out_dir: Path, eval_version: int) -> dict[str, Any]:
    """Write the grounded files and ``grounded/manifest.json``; returns the manifest.

    The grounded eval file is frozen like the plain one: an existing file of this version with
    different bytes raises :class:`~cx_voice.data.format.FrozenEvalError`.
    """
    eval_name = grounded_eval_path(eval_version)
    files: dict[str, Sequence[SFTRow | OPSDRow | EvalItem]] = {
        GROUNDED_SFT_TRAIN: res.sft_train,
        GROUNDED_SFT_DEV: res.sft_dev,
        GROUNDED_OPSD_VOICE: res.opsd_voice,
        eval_name: res.eval_items,
    }
    blobs = {name: _jsonl(rows) for name, rows in files.items()}
    frozen = out_dir / eval_name
    if frozen.exists() and frozen.read_bytes() != blobs[eval_name]:
        raise FrozenEvalError(f"{frozen} exists with different content; bump the eval version")
    entries: dict[str, Any] = {}
    for name, rows in files.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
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
    manifest = {
        "eval_version": eval_version,
        "student_system_sha256": student_system_sha256(),
        "files": entries,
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
    "GROUNDED_SFT_DEV",
    "GROUNDED_SFT_TRAIN",
    "MAX_HOLD_REUSE",
    "NC_MD2D_MIN_SHARE",
    "Candidate",
    "CiteHook",
    "GroundedShareError",
    "Plan",
    "VariantReport",
    "VariantsResult",
    "build_variants",
    "manifest_metrics",
    "write_variants",
    "grounded_eval_path",
    "is_generic_hold",
    "is_request",
    "is_small_talk_pair",
    "NoCitations",
    "no_citations",
    "plan_counts",
]

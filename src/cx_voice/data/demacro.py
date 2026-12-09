"""De-macro and near-duplicate removal over ``Conversation`` rows (task 1.4, FR-D4).

Pipeline position: load -> clean (1.2) -> redact (1.3) -> **demacro** -> score. Redaction runs
first, so the normalised macro templates in :class:`DemacroReport` hold surrogates, not PII.

Rules per source role (spec 3.4, ``SourceRole``)
------------------------------------------------
``voice`` (ABCD, Twitter, Ubuntu, CX): every rule below.
    1. Template macros: an agent turn (without an ``action``) whose normalised text occurs more
       than ``macro_min_count`` (K, default 20) times across all voice conversations is a macro.
       Normalisation: lower case, URLs and @handles removed, names after greetings and
       "my name is" / "this is" dropped (no general proper-noun rule, so "restart Chrome" and
       "restart Firefox" stay distinct), digit runs to ``0``, punctuation and
       whitespace collapsed. Short genuine replies ("Sure, done!") survive until they pass K.
    2. Seed phrases: an agent turn containing a known slop phrase (:data:`SEED_PHRASES`).
    3. Handling: a macro turn is **marked, not removed**. Its index goes into
       ``meta["macro_turns"]`` (sorted ints), because removing it would break the dialogue
       context and 1.6 builds SFT rows from agent turns. 1.6 must not use a marked turn as a
       training target (it may stay as context). A conversation whose agent turns are *all*
       macros has no training value and is dropped.
    4. ``meta.dialogue_key`` groups (overlapping windows of one dialogue): keep the longest.
    5. Near-duplicates: MinHash + LSH over the normalised agent+customer text at Jaccard
       ``demacro.minhash_threshold``; one representative per cluster (longest, ties by id).
``base`` (xLAM): exact-duplicate removal only (identical turns, actions, ``meta.tools`` and
``meta.answers``); never MinHash: tool rows share boilerplate queries and must not collapse.
``negative`` (Bitext): untouched. These rows ARE the slop examples used in eval.

Method notes: the MinHash is one-permutation hashing (128 bins, rotation densification, 16 bands
of 8 rows), pure Python, seeded, so no dependency is needed and runs are bit-for-bit repeatable.
The signature only finds candidates (and prefilters at threshold minus 0.15, which is generous
for a std of 0.03 at 128 bins, more for short texts); every candidate pair is then verified with
the exact Jaccard of the shingle sets, so a drop always has true J >= threshold. Recall for short
texts (tens of words) is lower, never precision. Clustering is
greedy against representatives, processed longest first, so there is no chaining. Conversations
with fewer than :data:`MIN_SHINGLES` shingles are compared by exact normalised text only.

Known false positives: a short, polite, very common reply repeated more than K times; seed
phrases inside a longer, otherwise specific reply; a long dialogue that is the prefix of a
longer one (collapsed on purpose).

Memory: conversations are held in a list; signatures are compact ``array('Q')`` (1 KiB each).
"""

from __future__ import annotations

import re
import zlib
from array import array
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from cx_voice.common.config import DemacroConfig, SourceRole
from cx_voice.common.schemas import Conversation
from cx_voice.data.clean import DEDUPE_KEY, base_dedupe_key

DEFAULT_MACRO_MIN_COUNT = 20
"""K: a normalised agent reply seen more than this many times is a macro (not in the config)."""
DEFAULT_TOP_N = 20
LONG_REPLY_WORDS = 40
SEED = 0x5EED
MIN_SHINGLES = 8
SHINGLE_WORDS = 3
BINS = 128
ROWS = 8
BANDS = BINS // ROWS
PREFILTER_MARGIN = 0.15
"""Signature estimate must reach threshold minus this before the exact Jaccard check."""
_M64 = (1 << 64) - 1

SEED_PHRASES: tuple[str, ...] = (
    "rest assured, i am here to guide you",
    "rest assured that",
    "i understand your frustration",
    "we apologize for any inconvenience",
    "we apologise for any inconvenience",
    "thank you for your patience and understanding",
    "i sincerely apologize for any inconvenience",
    "i completely understand your concern",
    "your satisfaction is our top priority",
    "we value your feedback",
    "please do not hesitate to reach out",
)
"""Known slop/macro phrases, matched on normalised text (voice sources only)."""

DROP_ALL_MACRO = "all_agent_turns_macro"
DROP_DIALOGUE = "dialogue_key_window"
DROP_NEAR_DUP = "near_duplicate"
DROP_EXACT_DUP = "exact_duplicate"
KIND_TEMPLATE = "template"
KIND_SEED = "seed_phrase"

# --- normalisation ---------------------------------------------------------------------------

_URL = re.compile(r"(?:https?://|\bwww\.)\S+", re.IGNORECASE)
_HANDLE = re.compile(r"(?<![\w+\-])@\w+")
_GREET_NAME = re.compile(r"\b((?i:hi|hello|hey|dear|thanks|thank you))[,]?\s+[A-Z][a-z]+")
_INTRO_NAME = re.compile(r"\b((?i:my name is|this is))\s+[A-Z][a-z]+")
_DIGITS = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s]|_")


def normalise_template(text: str) -> str:
    """Canonical form of an agent reply for template matching (see module docstring)."""
    t = _HANDLE.sub(" ", _URL.sub(" ", text))
    t = _GREET_NAME.sub(r"\1", t)
    t = _INTRO_NAME.sub(r"\1", t)
    t = _DIGITS.sub("0", t.lower())
    return " ".join(_PUNCT.sub(" ", t).split())


def _plain(text: str) -> str:
    """Looser normal form for whole-conversation similarity: lower case, digits, no punctuation."""
    return " ".join(_PUNCT.sub(" ", _DIGITS.sub("0", text.lower())).split())


def _is_seed(text: str, seeds: Sequence[str]) -> bool:
    low = " ".join(text.lower().split())
    plain = " ".join(_PUNCT.sub(" ", low).split())
    return any(s in low or " ".join(_PUNCT.sub(" ", s).split()) in plain for s in seeds)


# --- report ----------------------------------------------------------------------------------


@dataclass
class DemacroReport:
    """Counters for one de-macro run, logged to MLflow by the dataset build (1.7)."""

    seen: int = 0
    kept: int = 0
    macro_turns: Counter[str] = field(default_factory=Counter)
    """Per source."""
    macro_turns_by_kind: Counter[str] = field(default_factory=Counter)
    dropped: Counter[str] = field(default_factory=Counter)
    dup_clusters: int = 0
    """Clusters (near-dup, dialogue_key or exact) that lost at least one member."""
    seed_hits_long: int = 0
    """Seed-phrase marks on replies over :data:`LONG_REPLY_WORDS` words (false-positive risk)."""
    macro_min_count: int = DEFAULT_MACRO_MIN_COUNT
    minhash_threshold: float = 0.0
    top_templates: list[tuple[str, int]] = field(default_factory=list)
    """Most frequent macro templates, normalised text and count."""

    def as_metrics(self) -> dict[str, float]:
        """Flat ``demacro.*`` metrics for MLflow (templates go to an artifact, not metrics)."""
        out: dict[str, float] = {
            "demacro.seen": self.seen,
            "demacro.kept": self.kept,
            "demacro.dropped": sum(self.dropped.values()),
            "demacro.dup_clusters": self.dup_clusters,
            "demacro.seed_hits_long": self.seed_hits_long,
            "demacro.macro_min_count": self.macro_min_count,
            "demacro.minhash_threshold": self.minhash_threshold,
        }
        out.update({f"demacro.macro_turns.{k}": v for k, v in sorted(self.macro_turns.items())})
        kinds = self.macro_turns_by_kind.items()
        out.update({f"demacro.macro_turns_kind.{k}": v for k, v in sorted(kinds)})
        out.update({f"demacro.dropped.{k}": v for k, v in sorted(self.dropped.items())})
        return out


# --- macros ----------------------------------------------------------------------------------


def _agent_idx(conv: Conversation) -> list[int]:
    return [i for i, t in enumerate(conv.turns) if t.role == "agent" and t.action is None]


def count_templates(convs: Iterable[Conversation]) -> Counter[str]:
    """Count normalised agent replies over the given (voice) conversations."""
    counts: Counter[str] = Counter()
    for c in convs:
        for i in _agent_idx(c):
            key = normalise_template(c.turns[i].text)
            if key:
                counts[key] += 1
    return counts


def _mark_macros(
    conv: Conversation,
    counts: Mapping[str, int],
    k: int,
    seeds: Sequence[str],
    report: DemacroReport,
) -> Conversation | None:
    """Return the conversation with ``meta.macro_turns`` set (or ``None`` if all-macro)."""
    marked: list[int] = []
    for i in _agent_idx(conv):
        text = conv.turns[i].text
        key = normalise_template(text)
        if key and counts.get(key, 0) > k:
            marked.append(i)
            report.macro_turns_by_kind[KIND_TEMPLATE] += 1
        elif _is_seed(text, seeds):
            marked.append(i)
            report.macro_turns_by_kind[KIND_SEED] += 1
            if len(text.split()) > LONG_REPLY_WORDS:
                report.seed_hits_long += 1
    if not marked:
        return conv
    report.macro_turns[conv.source] += len(marked)
    agents = [i for i, t in enumerate(conv.turns) if t.role == "agent"]
    if len(marked) == len(agents):
        return None
    meta: dict[str, Any] = dict(conv.meta or {})
    meta["macro_turns"] = sorted(marked)
    return conv.model_copy(update={"meta": meta})


# --- MinHash ---------------------------------------------------------------------------------


def _mix(x: int) -> int:
    """splitmix64 finaliser."""
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & _M64
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & _M64
    return x ^ (x >> 31)


def _text_of(conv: Conversation) -> str:
    return " ".join(_plain(t.text) for t in conv.turns if t.role != "tool")


def _shingles(words: list[str]) -> set[int]:
    crc = [zlib.crc32(w.encode()) for w in words]
    out: set[int] = set()
    for i in range(len(crc) - SHINGLE_WORDS + 1):
        h = SEED
        for j in range(SHINGLE_WORDS):
            h = (h * 0x9E3779B97F4A7C15 + crc[i + j] + 1) & _M64
        out.add(_mix(h))
    return out


def minhash_signature(words: list[str]) -> array[int] | None:
    """One-permutation MinHash over word shingles; ``None`` if the text is too short."""
    sh = _shingles(words)
    if len(sh) < MIN_SHINGLES:
        return None
    sig = [_M64] * BINS
    for h in sh:
        b = h % BINS
        if h < sig[b]:
            sig[b] = h
    for i in range(BINS):  # densify empty bins from the next filled bin (circular)
        if sig[i] == _M64:
            for d in range(1, BINS):
                v = sig[(i + d) % BINS]
                if v != _M64:
                    sig[i] = _mix(v + d)
                    break
    return array("Q", sig)


def _similarity(a: array[int], b: array[int]) -> float:
    return sum(1 for x, y in zip(a, b, strict=True) if x == y) / BINS


def _bands(sig: array[int]) -> list[tuple[int, bytes]]:
    return [(i, sig[i * ROWS : (i + 1) * ROWS].tobytes()) for i in range(BANDS)]


@dataclass
class _Item:
    index: int
    conv: Conversation
    size: int
    sig: array[int] | None
    exact: str


def _rank(it: _Item) -> tuple[int, str]:
    return (-it.size, it.conv.conversation_id)


def _jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _near_dups(items: list[_Item], threshold: float, report: DemacroReport) -> set[int]:
    """Indices of items dropped as duplicates of a longer (or earlier-id) representative.

    Identical normalised text counts as ``exact_duplicate``; LSH candidates that pass an exact
    Jaccard check on their shingle sets count as ``near_duplicate``.
    """
    dropped: set[int] = set()
    exact: dict[str, int] = {}
    buckets: dict[tuple[int, bytes], list[int]] = {}
    by_index: dict[int, _Item] = {}
    clusters: set[int] = set()
    for it in sorted(items, key=_rank):
        rep = exact.get(it.exact)
        reason = DROP_EXACT_DUP
        if rep is None and it.sig is not None:
            rep = _lsh_match(it, buckets, by_index, threshold)
            reason = DROP_NEAR_DUP
        if rep is not None:
            dropped.add(it.index)
            clusters.add(rep)
            report.dropped[reason] += 1
            continue
        exact[it.exact] = it.index
        if it.sig is not None:
            by_index[it.index] = it
            for key in _bands(it.sig):
                buckets.setdefault(key, []).append(it.index)
    report.dup_clusters += len(clusters)
    return dropped


def _lsh_match(
    it: _Item,
    buckets: Mapping[tuple[int, bytes], list[int]],
    reps: Mapping[int, _Item],
    threshold: float,
) -> int | None:
    """Best representative with exact shingle Jaccard >= threshold among LSH candidates."""
    assert it.sig is not None
    mine: set[int] | None = None
    seen: set[int] = set()
    best: tuple[float, int] | None = None
    for key in _bands(it.sig):
        for cand in buckets.get(key, ()):
            if cand in seen:
                continue
            seen.add(cand)
            rep = reps[cand]
            assert rep.sig is not None
            if _similarity(it.sig, rep.sig) < threshold - PREFILTER_MARGIN:
                continue
            mine = _shingles(it.exact.split()) if mine is None else mine
            j = _jaccard(mine, _shingles(rep.exact.split()))
            if j >= threshold and (best is None or (j, -cand) > (best[0], -best[1])):
                best = (j, cand)
    return None if best is None else best[1]


def _dialogue_drops(items: list[_Item], report: DemacroReport) -> set[int]:
    groups: dict[tuple[str, str], list[_Item]] = {}
    for it in items:
        key = (it.conv.meta or {}).get("dialogue_key")
        if key is not None:
            groups.setdefault((it.conv.source, str(key)), []).append(it)
    dropped: set[int] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        report.dup_clusters += 1
        for it in sorted(members, key=_rank)[1:]:
            dropped.add(it.index)
            report.dropped[DROP_DIALOGUE] += 1
    return dropped


def _without_key(c: Conversation) -> Conversation:
    if not c.meta or DEDUPE_KEY not in c.meta:
        return c
    return c.model_copy(update={"meta": {k: v for k, v in c.meta.items() if k != DEDUPE_KEY}})


def _item(index: int, conv: Conversation) -> _Item:
    words = _text_of(conv).split()
    return _Item(index, conv, len(words), minhash_signature(words), " ".join(words))


# --- base: exact duplicates ------------------------------------------------------------------


def _turns_key(c: Conversation) -> str:
    """Identity of a base row: the key clean computed before redaction (surrogates differ per
    conversation id, so a key from redacted text would miss duplicates that contain PII), or the
    same hash of the current content when clean did not run."""
    key = (c.meta or {}).get(DEDUPE_KEY)
    return key if isinstance(key, str) else base_dedupe_key(c.turns, c.meta)


def _exact_drops(items: list[tuple[int, Conversation]], report: DemacroReport) -> set[int]:
    first: dict[str, tuple[str, int]] = {}
    dropped: set[int] = set()
    dup_keys: set[str] = set()
    for idx, c in sorted(items, key=lambda p: p[1].conversation_id):
        key = _turns_key(c)
        if key in first:
            dropped.add(idx)
            dup_keys.add(key)
            report.dropped[DROP_EXACT_DUP] += 1
        else:
            first[key] = (c.conversation_id, idx)
    report.dup_clusters += len(dup_keys)
    return dropped


# --- entry point -----------------------------------------------------------------------------


def demacro_all(
    convs: Iterable[Conversation],
    cfg: DemacroConfig,
    *,
    roles: Mapping[str, SourceRole],
    report: DemacroReport | None = None,
    macro_min_count: int = DEFAULT_MACRO_MIN_COUNT,
    seed_phrases: Sequence[str] = SEED_PHRASES,
    top_n: int = DEFAULT_TOP_N,
) -> list[Conversation]:
    """De-macro and de-duplicate; ``roles`` maps source name to role. Input order is kept.

    Deterministic: same input gives the same output and report.
    """
    rep = report if report is not None else DemacroReport()
    all_convs = list(convs)
    rep.seen += len(all_convs)
    rep.macro_min_count = macro_min_count
    rep.minhash_threshold = cfg.minhash_threshold
    voice = [c for c in all_convs if roles[c.source] == "voice"]
    counts = count_templates(voice)
    rep.top_templates = [(t, n) for t, n in counts.most_common() if n > macro_min_count][:top_n]
    out: dict[int, Conversation] = {}
    voice_items: list[_Item] = []
    base: list[tuple[int, Conversation]] = []
    for i, c in enumerate(all_convs):
        role = roles[c.source]
        if role in ("negative", "grounded"):  # grounded: never reaches here via build (ADR-018)
            out[i] = c
        elif role == "base":
            base.append((i, c))
            out[i] = _without_key(c)
        else:
            marked = _mark_macros(c, counts, macro_min_count, seed_phrases, rep)
            if marked is None:
                rep.dropped[DROP_ALL_MACRO] += 1
            else:
                voice_items.append(_item(i, marked))
    drop = _dialogue_drops(voice_items, rep)
    rest = [it for it in voice_items if it.index not in drop]
    drop |= _near_dups(rest, cfg.minhash_threshold, rep)
    drop |= _exact_drops(base, rep)
    for it in voice_items:
        if it.index not in drop:
            out[it.index] = it.conv
    result = [out[i] for i in sorted(out) if i not in drop]
    rep.kept += len(result)
    return result

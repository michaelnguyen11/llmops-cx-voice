"""Cleaning rules over :class:`~cx_voice.common.schemas.Conversation` rows (task 1.2, FR-D2).

Pure and deterministic: no I/O, no randomness. :func:`clean_conversation` returns the cleaned
conversation or ``None`` (dropped). A :class:`CleanReport` passed in by the caller counts what
happened, so the dataset build (1.7) can log it to MLflow.

Rules, in order (each strip rule is switched by ``clean.strip``, promo by ``clean.drop_promo``):

1. Per customer/agent turn: drop promo broadcast turns (agent only), strip URLs, @handles and
   trailing agent sign-offs, normalise whitespace.
2. Drop turns left empty (an agent turn that carries an ``action`` is kept).
3. Merge consecutive same-role customer/agent turns (agent turns with an ``action`` stay apart).
4. Drop the conversation if it has no customer turn or too few agent turns.
5. Voice only: drop it if no agent turn is long enough to be a target (``no_usable_agent_turn``;
   an agent turn of fewer than :data:`MIN_AGENT_WORDS` words, or one with an ``action``, is not).
6. Voice only: drop it if its text is not English (``non_english``).

Short agent turns: an agent turn of fewer than :data:`MIN_AGENT_WORDS` words (a word is a
whitespace-separated token with a letter or digit; so "ok", "Thanks!" and "yes." count as one)
stays in the conversation as context but is never a training target. :func:`is_short_target` is
the single predicate; ``score.eligible_turns`` and the format stage (SFT, OPSD voice prompts, eval
items) import it, so they agree. A conversation where every agent turn is short is dropped
(``no_usable_agent_turn``). A turn that is empty after stripping (a bare URL, handle or sign-off,
or a promo broadcast) has no content and is still removed, with its neighbours merged (rules 2 and
3). Turns with an ``action`` are exempt.

Language: the cleaned customer and agent text (head and tail, :data:`LANG_MAX_CHARS`) is scored
by lingua restricted to :data:`LANG_CANDIDATES`; the conversation is kept when the English
confidence is at least :data:`MIN_ENGLISH_CONFIDENCE`. Under :data:`MIN_LANG_WORDS` words the
detector is unreliable, so the conversation is kept (``changed.lang_unclassified``). Text with
many English function words skips the detector (``changed.lang_fast_path``).

Tool turns are never rewritten (their text is tool output: URLs and ids there are data).

Source roles (spec 3.4, ``SourceRole``): ``voice`` sources get every rule. ``base`` (xLAM) and
``negative`` (Bitext) rows are not human agent voice, so they skip the voice-only rules (promo,
sign-offs, ``min_agent_turns``); handles/URLs are kept for ``base`` and for any conversation with
an action turn (they must match the tool-call arguments). ``negative`` text still loses them.

``negative`` rows keep a customer turn and an agent turn as the minimum. ``base`` rows are a
single customer query plus ``meta.tools`` and ``meta.answers`` (the xLAM loader emits no agent
turn: the gold calls live in ``meta``), so they need a customer turn, a non-empty ``tools`` list
and a non-empty ``answers`` list of ``{name, ...}`` calls instead of an agent turn. The drop
counters are also kept per role (``CleanReport.by_role``). Reason names: this stage checks the
shape only (``no_tools``, ``no_expected_tool_call``); format re-checks with ``bad_tools`` and
``bad_answers``, which are stricter (a call to a tool that is not offered, non-object arguments).

Base rows also get ``meta._dedupe_key`` (:data:`DEDUPE_KEY`): sha256 of the cleaned turns, tools
and answers, computed here, before redaction, because surrogates depend on the conversation id
and would hide duplicates that contain PII. Demacro uses it for the exact-duplicate drop and
removes it from its output.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from cx_voice.common.config import CleanConfig, SourceConfig, SourceRole
from cx_voice.common.schemas import Conversation, Turn

DROP_NO_CUSTOMER = "no_customer_turn"
DROP_TOO_FEW_AGENT = "too_few_agent_turns"
DROP_NO_AGENT = "no_agent_turn"
DEDUPE_KEY = "_dedupe_key"
DROP_NO_USABLE_AGENT = "no_usable_agent_turn"
DROP_NON_ENGLISH = "non_english"
DROP_NO_TOOLS = "no_tools"
DROP_NO_EXPECTED_CALL = "no_expected_tool_call"
CHANGE_PROMO = "promo_turn_dropped"
CHANGE_EMPTY = "empty_turn_dropped"
CHANGE_MERGED = "turns_merged"
CHANGE_HANDLES = "handles_stripped"
CHANGE_URLS = "urls_stripped"
CHANGE_SIGNOFFS = "signoffs_stripped"
CHANGE_WHITESPACE = "whitespace_normalised"
CHANGE_LANG_UNCLASSIFIED = "lang_unclassified"
CHANGE_LANG_FAST = "lang_fast_path"

MIN_AGENT_WORDS = 2
"""An agent turn with fewer words than this is never a training target (voice sources)."""
MIN_ENGLISH_CONFIDENCE = 0.5
"""Minimum lingua English confidence (among :data:`LANG_CANDIDATES`) to keep a conversation."""
MIN_LANG_WORDS = 6
"""Fewer words than this are not classified; the conversation is kept."""
LANG_MAX_CHARS = 600
"""Text longer than this is cut to its first and last half before classification (speed)."""
LANG_ID_VERSION = "lingua-language-detector==2.2.0"
"""Pinned here so that bumping the library changes this module, hence the stage-cache key."""
LANG_CANDIDATES = (
    "ENGLISH", "SPANISH", "FRENCH", "GERMAN", "PORTUGUESE", "ITALIAN", "DUTCH", "TURKISH",
    "RUSSIAN", "ARABIC", "JAPANESE", "INDONESIAN", "POLISH", "CHINESE", "KOREAN", "SWEDISH",
)  # fmt: skip
_EN_FUNCTION_WORDS = frozenset(
    (  # noqa: SIM905
        "the a an is are was be to of and in it you i my me that this for on with not have do can "
        "what how please your we our will would could just so if but or at as there they"
    ).split()
)
_FAST_MIN_HITS = 4
_FAST_MIN_RATIO = 0.3


@dataclass
class CleanReport:
    """Counters for one cleaning run. ``dropped`` is per conversation, ``changed`` per turn."""

    seen: int = 0
    kept: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    changed: Counter[str] = field(default_factory=Counter)
    # per source role: "<role>.seen", "<role>.kept", "<role>.dropped.<reason>"
    by_role: Counter[str] = field(default_factory=Counter)
    # per source: "<source>.seen", "<source>.kept", "<source>.dropped.<reason>"
    by_source: Counter[str] = field(default_factory=Counter)

    def as_metrics(self) -> dict[str, float]:
        """Flat ``clean.*`` metrics for MLflow."""
        out: dict[str, float] = {"clean.seen": self.seen, "clean.kept": self.kept}
        out.update({f"clean.dropped.{k}": v for k, v in sorted(self.dropped.items())})
        out.update({f"clean.changed.{k}": v for k, v in sorted(self.changed.items())})
        out.update({f"clean.role.{k}": v for k, v in sorted(self.by_role.items())})
        out.update({f"clean.source.{k}": v for k, v in sorted(self.by_source.items())})
        return out


# --- patterns --------------------------------------------------------------------------------

# http(s)/www links, then well-known shorteners without a scheme. Trailing punctuation is kept.
_END = r"[^\s<>\"'.,;:!?)\]]"
_URL = re.compile(
    rf"(?:https?://|\bwww\.)[^\s<>\"']*{_END}"
    rf"|\b(?:t\.co|bit\.ly|goo\.gl|ow\.ly)/[^\s<>\"']*{_END}",
    re.IGNORECASE,
)
# An @ not glued to a preceding word char (so a@b.com is untouched) and followed by a letter or
# underscore (so "@5pm" is not a handle).
_HANDLE = re.compile(r"(?<![\w+\-])@[A-Za-z_]\w{0,49}")

# Trailing sign-offs, agent turns only; matched at the very end of the text.
_SIGNOFF_CARET = re.compile(r"\s*\^\s*[A-Za-z]{1,4}\s*$")  # "^JD"
# "-Ana", "~Ana", "-JD", "*TW", "/CK": a marker after whitespace, then a name or 2-3 initials.
_SIGNOFF_DASH = re.compile(r"(?:^|(?<=\s))[-–—~*/]\s?(?:[A-Z][a-z]{1,11}|[A-Z]{2,3})\.?\s*$")
_SIGNOFF_WORD = re.compile(
    r"(?:^|(?<=[\s.!?]))(?i:best regards|kind regards|warm regards|regards|best wishes|"
    r"thanks|thank you|cheers|sincerely|cordially)\s*,?\s+([A-Z][a-z]{1,11})\.?\s*$",
)
# Words that follow "Thanks" but are not a name ("Thank you Sir").
_NOT_A_NAME = frozenset({"again", "everyone", "sir", "madam", "team", "much", "all", "you"})

# Promo / marketing broadcasts (agent turns). Matched on the original text, case-insensitive.
_PROMO = re.compile(
    r"\bgive-?aways?\b|\bsweepstakes\b|\benter (?:to|for a chance to) win\b"
    r"|\bpromo(?:tion(?:al)?)? code\b|\buse code\b|\bcoupon code\b"
    r"|\blimited[- ]time (?:offer|deal)\b|\bsale ends\b"
    r"|\bshop now\b|\bnew arrivals?\b|\bsubscribe to our newsletter\b"
    r"|\bsign up for our newsletter\b|\bfollow us\b.*\b(?:win|giveaway)\b"
    r"|\bretweet to win\b|\bcheck out our (?:new|latest)\b|\bdon'?t miss (?:out|our)\b",
    re.IGNORECASE,
)

_SPACE_BEFORE_PUNCT = re.compile(r"[^\S\n]+(?=[,.;:!?](?:\s|$))")
_HSPACE = re.compile(r"[^\S\n]+")
_CODE_BLOCK = re.compile(r"(^[^\S\n]*```.*?^[^\S\n]*```[^\S\n]*$)", re.S | re.M)
_BLANKS = re.compile(r"\n{3,}")


# --- turn-level rules ------------------------------------------------------------------------


def is_promo(text: str) -> bool:
    """True for marketing broadcast text.

    False positives: a real agent quoting a promo code to a customer who asked for it ("use code
    X at checkout") is dropped; accepted, such turns are rare and low value as voice targets.
    """
    return _PROMO.search(text) is not None


def strip_signoff(text: str) -> str:
    """Remove trailing sign-offs ("^JD", "-Ana", "Thanks, Mike"); "Thanks!" stays.

    False positives: "Thank you Chase" (a bank name) loses its last word, and any trailing
    " -Word" is read as a signature.
    """
    prev = None
    while prev != text:  # repeat so that stacked sign-offs go in one call (idempotence)
        prev = text
        text = _strip_one_signoff(text)
    return text


def _strip_one_signoff(text: str) -> str:
    for rx in (_SIGNOFF_CARET, _SIGNOFF_DASH):
        new = rx.sub("", text)
        if new != text:
            return new.rstrip()
    m = _SIGNOFF_WORD.search(text)
    if m and m.group(1).lower() not in _NOT_A_NAME:
        return text[: m.start()].rstrip()
    return text


def normalise_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs, trim each line, cap blank lines at one, trim the text.

    Fenced code blocks keep their whitespace: indentation has meaning there.
    """
    pieces = _CODE_BLOCK.split(text.replace("\r\n", "\n"))
    for i in range(0, len(pieces), 2):  # outside code blocks only
        lines = (_HSPACE.sub(" ", ln).strip() for ln in pieces[i].split("\n"))
        pieces[i] = _BLANKS.sub("\n\n", "\n".join(lines))
    return "".join(pieces).strip()


def _strip(text: str, rx: re.Pattern[str], key: str, report: CleanReport) -> str:
    new = rx.sub("", text)
    if new == text:
        return text
    report.changed[key] += 1
    return _SPACE_BEFORE_PUNCT.sub("", new)  # "weather @x?" -> "weather?"


def _clean_text(
    turn: Turn, cfg: CleanConfig, voice: bool, keep_refs: bool, report: CleanReport
) -> str:
    text = turn.text
    if "urls" in cfg.strip and not keep_refs:
        text = _strip(text, _URL, CHANGE_URLS, report)
    if "handles" in cfg.strip and not keep_refs:
        text = _strip(text, _HANDLE, CHANGE_HANDLES, report)
    text = normalise_whitespace(text)
    if voice and turn.role == "agent" and "signoffs" in cfg.strip:
        new = strip_signoff(text)
        if new != text:
            report.changed[CHANGE_SIGNOFFS] += 1
        text = normalise_whitespace(new)
    if normalise_whitespace(turn.text) != turn.text:
        report.changed[CHANGE_WHITESPACE] += 1
    return text


def _clean_turns(
    turns: list[Turn], cfg: CleanConfig, voice: bool, keep_refs: bool, report: CleanReport
) -> list[Turn]:
    out: list[Turn] = []
    for turn in turns:
        if turn.role == "tool":
            out.append(turn)
            continue
        if voice and turn.role == "agent" and cfg.drop_promo and is_promo(turn.text):
            report.changed[CHANGE_PROMO] += 1
            continue
        text = _clean_text(turn, cfg, voice, keep_refs, report)
        if not text and turn.action is None:
            report.changed[CHANGE_EMPTY] += 1
            continue
        out.append(turn.model_copy(update={"text": text}))
    return out


def _mergeable(a: Turn, b: Turn) -> bool:
    return a.role == b.role and a.role != "tool" and a.action is None and b.action is None


def _merge(turns: list[Turn], report: CleanReport) -> list[Turn]:
    out: list[Turn] = []
    for turn in turns:
        if out and _mergeable(out[-1], turn):
            prev = out[-1]
            out[-1] = prev.model_copy(update={"text": f"{prev.text}\n{turn.text}"})
            report.changed[CHANGE_MERGED] += 1
        else:
            out.append(turn)
    return out


# --- language and short turns ----------------------------------------------------------------


def word_count(text: str) -> int:
    """Whitespace-separated tokens that contain a letter or digit (punctuation alone is no word)."""
    return sum(1 for w in text.split() if any(ch.isalnum() for ch in w))


def is_short_target(turn: Turn) -> bool:
    """True for an agent turn (without an ``action``) of fewer than ``MIN_AGENT_WORDS`` words.

    The one predicate for "never a training target because too short": used by the scorer
    (``score.eligible_turns``) and by the format stage (SFT, OPSD voice, eval).
    """
    return turn.role == "agent" and turn.action is None and word_count(turn.text) < MIN_AGENT_WORDS


def has_usable_agent_turn(turns: Iterable[Turn]) -> bool:
    """True when at least one agent turn could be a target: not short and without an ``action``.

    Agent turns with an ``action`` are never targets (``score.eligible_turns``), so they do not
    count.
    """
    return any(t.role == "agent" and t.action is None and not is_short_target(t) for t in turns)


@lru_cache(maxsize=1)
def _detector() -> Any:
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError as exc:  # pragma: no cover - needs the `data` extra
        raise RuntimeError("language filter needs lingua (uv sync --extra data)") from exc
    langs = [getattr(Language, name) for name in LANG_CANDIDATES]
    return LanguageDetectorBuilder.from_languages(*langs).build()


def _lang_text(turns: Iterable[Turn]) -> str:
    text = "\n".join(t.text for t in turns if t.role in ("customer", "agent"))
    if len(text) <= LANG_MAX_CHARS:
        return text
    half = LANG_MAX_CHARS // 2
    return f"{text[:half]}\n{text[-half:]}"


def _looks_english(text: str) -> bool:
    """Cheap pre-check: a high share of English function words."""
    words = [w.strip(".,;:!?\"'()[]").lower() for w in text.split()]
    hits = sum(1 for w in words if w in _EN_FUNCTION_WORDS)
    return hits >= _FAST_MIN_HITS and hits / max(1, len(words)) >= _FAST_MIN_RATIO


def english_confidence(text: str) -> float:
    """lingua's English confidence among ``LANG_CANDIDATES`` (0..1); deterministic."""
    from lingua import Language

    for cv in _detector().compute_language_confidence_values(text):
        if cv.language == Language.ENGLISH:
            return float(cv.value)
    return 0.0


def is_english(turns: Iterable[Turn], report: CleanReport | None = None) -> bool:
    """Language check for one cleaned voice conversation (see the module docstring)."""
    text = _lang_text(turns)
    if word_count(text) < MIN_LANG_WORDS:
        if report is not None:
            report.changed[CHANGE_LANG_UNCLASSIFIED] += 1
        return True
    if _looks_english(text):
        if report is not None:
            report.changed[CHANGE_LANG_FAST] += 1
        return True
    return english_confidence(text) >= MIN_ENGLISH_CONFIDENCE


# --- conversation level ----------------------------------------------------------------------


def _base_drop_reason(conv: Conversation) -> str | None:
    meta = conv.meta or {}
    tools, answers = meta.get("tools"), meta.get("answers")
    if not isinstance(tools, list) or not tools:
        return DROP_NO_TOOLS
    if not isinstance(answers, list) or not answers:
        return DROP_NO_EXPECTED_CALL
    if not all(isinstance(a, dict) and a.get("name") for a in answers):
        return DROP_NO_EXPECTED_CALL
    return None


def base_dedupe_key(turns: Iterable[Turn], meta: Mapping[str, Any] | None) -> str:
    """sha256 identity of a base row: its turns plus the xLAM ``tools`` and ``answers``."""
    extra = {k: (meta or {}).get(k) for k in ("tools", "answers")}
    blob = json.dumps(
        [[t.model_dump(mode="json") for t in turns], extra], sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _drop_reason(
    conv: Conversation, turns: list[Turn], cfg: CleanConfig, role: SourceRole, rep: CleanReport
) -> str | None:
    voice = role == "voice"
    if not any(t.role == "customer" for t in turns):
        return DROP_NO_CUSTOMER
    if role == "base":  # the gold calls are in meta, not in an agent turn
        return _base_drop_reason(conv)
    agents = sum(1 for t in turns if t.role == "agent")
    if voice and agents < cfg.min_agent_turns:
        return DROP_TOO_FEW_AGENT
    if agents < 1:
        return DROP_NO_AGENT
    if voice and not has_usable_agent_turn(turns):
        return DROP_NO_USABLE_AGENT
    if voice and not is_english(turns, rep):
        return DROP_NON_ENGLISH
    return None


def clean_conversation(
    conv: Conversation,
    cfg: CleanConfig,
    *,
    role: SourceRole = "voice",
    report: CleanReport | None = None,
) -> Conversation | None:
    """Clean one conversation; ``None`` means dropped (reason counted in ``report``).

    ``role`` is the source's role from the data config; only ``voice`` sources get the
    voice-only rules (promo, sign-offs, ``min_agent_turns``).
    """
    rep = report if report is not None else CleanReport()
    rep.seen += 1
    rep.by_role[f"{role}.seen"] += 1
    rep.by_source[f"{conv.source}.seen"] += 1
    voice = role == "voice"
    # Handles and URLs in the request must match the tool-call arguments: keep them for base
    # sources and for any conversation with an action turn.
    keep_refs = role == "base" or any(t.action is not None for t in conv.turns)
    turns = _merge(_clean_turns(conv.turns, cfg, voice, keep_refs, rep), rep)
    reason = _drop_reason(conv, turns, cfg, role, rep)
    if reason is not None:
        rep.dropped[reason] += 1
        rep.by_role[f"{role}.dropped.{reason}"] += 1
        rep.by_source[f"{conv.source}.dropped.{reason}"] += 1
        return None
    rep.kept += 1
    rep.by_role[f"{role}.kept"] += 1
    rep.by_source[f"{conv.source}.kept"] += 1
    update: dict[str, Any] = {"turns": turns}
    if role == "base":
        update["meta"] = {**(conv.meta or {}), DEDUPE_KEY: base_dedupe_key(turns, conv.meta)}
    return conv.model_copy(update=update)


def roles_by_source(sources: Mapping[str, SourceConfig]) -> dict[str, SourceRole]:
    """Source name to role, from ``DataConfig.sources``."""
    return {name: src.role for name, src in sources.items()}


def clean_all(
    convs: Iterable[Conversation],
    cfg: CleanConfig,
    *,
    roles: Mapping[str, SourceRole],
    report: CleanReport | None = None,
) -> list[Conversation]:
    """Clean many conversations; ``roles`` maps source name to role (:func:`roles_by_source`)."""
    rep = report if report is not None else CleanReport()
    kept = (clean_conversation(c, cfg, role=roles[c.source], report=rep) for c in convs)
    return [c for c in kept if c is not None]

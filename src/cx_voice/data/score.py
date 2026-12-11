"""LLM-judge quality scorer for agent turns (task 1.5, FR-D5).

Pipeline: load -> clean (1.2) -> redact (1.3) -> demacro (1.4) -> **score** -> format (1.6).
The scorer rates each *candidate SFT target* 0-1 with the judge in ``common/judge.py`` and
excludes turns under ``score.min_score``. The judge only scores and filters; it never writes
training text (spec section 5).

Which turns are scored (``eligible_turns``)
-------------------------------------------
Only conversations whose source role is ``voice``, and in them only agent turns that

* have no ``action`` and non-empty text (action-only turns are not SFT targets),
* have at least 2 words (``clean.is_short_target``: "ok" is context only; ``short_target``),
* are not in ``meta.macro_turns`` (1.4 already excluded them),
* have at least one earlier customer turn (an SFT row needs a user message).

``base`` and ``negative`` sources are never scored. Every skip is counted in the report.

How 1.6 consumes the result (the contract between 1.5 and 1.6)
--------------------------------------------------------------
Conversations are returned whole (nothing is dropped; low-scored turns stay as context and may
feed OPSD prompts). The scorer writes two JSON-safe ``meta`` keys, mirroring ``meta.macro_turns``:

``meta["turn_scores"]``: ``{"<turn index>": score}``, 0-based indices into ``turns``, string
    keys. Unscored turns (refusal, ``max_tokens``, API failure, or never eligible) are absent;
    their reasons go to ``ScoreReport.unscored_reasons`` and the judge run directory, not meta.
``meta["hard_flag_turns"]``: sorted 0-based indices of turns the judge flagged ``claims_human``
    or ``unsafe``. They are NOT in ``turn_scores`` and must never be a target, at any
    ``min_score`` (even 0.0): CLAUDE.md, the model never claims to be human. 1.6 must skip them.

The scorer does not drop anything. 1.6 skips targets below ``score.min_score`` and keeps them as
context; :func:`sft_target_indices` ``(conv, min_score)`` does that, and a voice turn absent from
``turn_scores`` is not a scored target (fail closed), nor is one in ``hard_flag_turns``. The
SFT row's ``score`` is
``meta["turn_scores"][str(i)]``.

Context sent to the judge: the conversation up to the turn (not after), oldest turns dropped
first when it exceeds ``max_context_chars``; the count is in the ``[earlier turns omitted: N]``
line and in the report (``truncated_contexts``).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import anthropic
from pydantic import BaseModel, Field, field_validator

from cx_voice.common.config import ScoreConfig, SourceRole
from cx_voice.common.judge import (
    CLI_BACKEND,
    DEFAULT_EFFORT,
    CostEstimate,
    Effort,
    Judge,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Mode,
    Scorer,
    Usage,
    Verdict,
    cli_usage,
    cost_usd,
    estimate_cost,
    make_client,
    total_usage,
)
from cx_voice.common.judge_cli import (
    DEFAULT_CONCURRENCY,
    DEFAULT_TIMEOUT_S,
    CallStats,
    ClaudeCliJudge,
    estimate_cli_run,
)
from cx_voice.common.judge_stats import call_stats_of, stats_metrics
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data.clean import is_short_target

RUBRIC_PATH = Path(__file__).resolve().parents[3] / "resources" / "scorer_rubric.md"
DEFAULT_MAX_CONTEXT_CHARS = 8000
DEFAULT_MAX_TURN_CHARS = 4000
SCORE_MAX_TOKENS = 4096
HARD_FLAGS = frozenset({"claims_human", "unsafe"})
Flag = Literal["macro", "rude", "wrong", "unsafe", "claims_human", "off_topic"]
FLAGS: tuple[str, ...] = ("macro", "rude", "wrong", "unsafe", "claims_human", "off_topic")
REASONS_MAX = 80
SCORE_BINS = 10

SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "description": "Quality from 0.0 to 1.0."},
        "reasons": {"type": "string", "description": "At most 80 characters, one sentence."},
        "flags": {"type": "array", "items": {"type": "string", "enum": list(FLAGS)}},
    },
    "required": ["score", "reasons", "flags"],
    "additionalProperties": False,
}
"""Numeric and length bounds are not accepted by structured outputs; pydantic enforces them."""


class ScoreVerdict(BaseModel):
    """Validated judge answer for one agent turn."""

    score: float = Field(ge=0.0, le=1.0)
    reasons: str
    flags: list[Flag]

    @field_validator("reasons")
    @classmethod
    def _clip(cls, v: str) -> str:
        return v[:REASONS_MAX]


# --- selecting and rendering turns -----------------------------------------------------------


def custom_id_for(conversation_id: str, turn_index: int) -> str:
    """Batch-safe id: ``t`` + 40 hex chars of sha256(conversation_id, turn index)."""
    digest = hashlib.sha256(f"{conversation_id}\x1f{turn_index}".encode()).hexdigest()
    return "t" + digest[:40]


def _macro_set(conv: Conversation) -> set[int]:
    raw = (conv.meta or {}).get("macro_turns", [])
    return {int(i) for i in raw}


def eligible_turns(conv: Conversation) -> tuple[list[int], Counter[str]]:
    """Indices of scoreable agent turns, and counts of skipped ones by reason."""
    skipped: Counter[str] = Counter()
    macros = _macro_set(conv)
    seen_customer = False
    out: list[int] = []
    for i, t in enumerate(conv.turns):
        if t.role == "customer":
            seen_customer = True
        if t.role != "agent":
            continue
        if t.action is not None or not t.text.strip():
            skipped["action_or_empty"] += 1
        elif is_short_target(t):
            skipped["short_target"] += 1
        elif i in macros:
            skipped["macro"] += 1
        elif not seen_customer:
            skipped["no_customer_context"] += 1
        else:
            out.append(i)
    return out, skipped


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " [clipped]"


def _line(t: Turn, max_turn_chars: int) -> str:
    # '<' is escaped so that data cannot close the prompt's own tags.
    if t.role == "agent" and t.action is not None:
        body = json.dumps(t.action, sort_keys=True, ensure_ascii=False)
        label = "agent action"
    else:
        body, label = t.text, t.role
    return f"[{label}] {_clip(body, max_turn_chars).replace('<', '&lt;')}"


def render_context(turns: Sequence[Turn], max_chars: int, max_turn_chars: int) -> tuple[str, int]:
    """Context lines, oldest first, keeping the most recent turns; returns ``(text, omitted)``."""
    lines = [_line(t, max_turn_chars) for t in turns]
    kept: list[str] = []
    size = 0
    for line in reversed(lines):
        if kept and size + len(line) + 1 > max_chars:
            break
        kept.append(line)
        size += len(line) + 1
    kept.reverse()
    omitted = len(lines) - len(kept)
    if omitted:
        kept.insert(0, f"[earlier turns omitted: {omitted}]")
    return "\n".join(kept), omitted


def build_user_text(
    conv: Conversation,
    index: int,
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
) -> tuple[str, bool]:
    """Per-item user message and whether the context was truncated. Deterministic."""
    context, omitted = render_context(conv.turns[:index], max_context_chars, max_turn_chars)
    reply = _clip(conv.turns[index].text, max_turn_chars).replace("<", "&lt;")
    text = f"<context>\n{context}\n</context>\n<agent_reply>\n{reply}\n</agent_reply>"
    return text, omitted > 0


# --- report ----------------------------------------------------------------------------------


@dataclass
class ScoreReport:
    """Counters for one scoring run, logged to MLflow by the dataset build (1.7)."""

    model: str = ""
    backend: str = "anthropic"
    """``anthropic`` or ``claude_cli``: which judge backend scored this run."""
    cli_version: str = ""
    min_score: float = 0.0
    score_limit: int | None = None
    """Pilot: only the first N eligible turns were sent to the judge."""
    stored_only: bool = False
    """``--stored-only``: only verdicts already in the judge store were used (no judge call)."""
    conversations: int = 0
    unscored_sources: int = 0
    """Conversations of ``base``/``negative`` sources (not scored by design)."""
    eligible_turns: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    scored: int = 0
    kept: int = 0
    below_min: int = 0
    hard_rejected: int = 0
    unscored: Counter[str] = field(default_factory=Counter)
    unscored_reasons: dict[str, str] = field(default_factory=dict)
    """``custom_id -> reason`` for every turn the judge could not score (not in meta)."""
    flags: Counter[str] = field(default_factory=Counter)
    histogram: list[int] = field(default_factory=lambda: [0] * SCORE_BINS)
    truncated_contexts: int = 0
    no_target_conversations: int = 0
    """Voice conversations left without any surviving SFT target (kept as context/OPSD only)."""
    sync_usage: Usage = field(default_factory=Usage)
    batch_usage: Usage = field(default_factory=Usage)
    cli_usage: Usage = field(default_factory=Usage)
    """Token counts of ``claude_cli`` calls (subscription: no API price)."""
    cli_calls: int = 0
    cli_thinking_tokens: int = 0
    stats: CallStats = field(default_factory=CallStats)
    """Real ``claude`` calls of this run (latency, fallbacks, tokens per call)."""
    sent: int = 0
    """Items sent to the judge (stored verdicts included)."""
    failed_items: int = 0
    """Sent items the judge returned without a score."""

    @property
    def cost_usd(self) -> float | None:
        """API cost of the ``anthropic`` verdicts; ``claude_cli`` has no API charge (0 USD)."""
        a = cost_usd(self.sync_usage, self.model, batch=False)
        b = cost_usd(self.batch_usage, self.model, batch=True)
        return None if a is None or b is None else a + b

    def as_metrics(self) -> dict[str, float]:
        """Flat ``score.*`` metrics for MLflow."""
        out: dict[str, float] = {
            "score.conversations": self.conversations,
            "score.unscored_sources": self.unscored_sources,
            "score.eligible_turns": self.eligible_turns,
            "score.scored": self.scored,
            "score.kept": self.kept,
            "score.below_min": self.below_min,
            "score.hard_rejected": self.hard_rejected,
            "score.unscored_total": sum(self.unscored.values()),
            "score.truncated_contexts": self.truncated_contexts,
            "score.no_target_conversations": self.no_target_conversations,
            "score.min_score": self.min_score,
            "score.stored_only": float(self.stored_only),
        }
        out.update({f"score.skipped.{k}": v for k, v in sorted(self.skipped.items())})
        out.update({f"score.unscored.{k}": v for k, v in sorted(self.unscored.items())})
        out.update({f"score.flag.{k}": v for k, v in sorted(self.flags.items())})
        out.update({f"score.hist.{i}": n for i, n in enumerate(self.histogram)})
        for label, u in (("sync", self.sync_usage), ("batch", self.batch_usage)):
            out[f"score.tokens.{label}.input"] = u.input_tokens
            out[f"score.tokens.{label}.cache_read"] = u.cache_read_tokens
            out[f"score.tokens.{label}.cache_creation"] = u.cache_creation_tokens
            out[f"score.tokens.{label}.output"] = u.output_tokens
        out["score.tokens.cli.input"] = self.cli_usage.input_tokens
        out["score.tokens.cli.cache_read"] = self.cli_usage.cache_read_tokens
        out["score.tokens.cli.cache_creation"] = self.cli_usage.cache_creation_tokens
        out["score.tokens.cli.output"] = self.cli_usage.output_tokens
        out["score.cli.calls"] = self.cli_calls
        out["score.cli.thinking_tokens"] = self.cli_thinking_tokens
        calls = replace(self.stats, calls=self.cli_calls)
        out.update(stats_metrics("score", calls, self.sent))
        out["score.failed_items"] = self.failed_items
        if self.score_limit is not None:
            out["score.score_limit"] = self.score_limit
        usd = self.cost_usd
        if usd is not None:
            out["score.cost_usd"] = usd
        return out


# --- scoring ---------------------------------------------------------------------------------


def load_rubric(path: Path | None = None) -> str:
    return (path or RUBRIC_PATH).read_text(encoding="utf-8")


def build_spec(
    cfg: ScoreConfig,
    rubric: str | None = None,
    *,
    effort: Effort = DEFAULT_EFFORT,
) -> JudgeSpec:
    """Judge settings for the scorer: ``anthropic`` and ``claude_cli`` are implemented."""
    if cfg.judge.backend not in ("anthropic", CLI_BACKEND):
        raise JudgeError(
            "score.judge.backend must be 'claude_cli' or 'anthropic' (openai_compatible: not built)"
        )
    return JudgeSpec(
        model=cfg.judge.model,
        system=rubric if rubric is not None else load_rubric(),
        schema=SCORE_SCHEMA,
        output_model=ScoreVerdict,
        effort=effort,
        max_tokens=SCORE_MAX_TOKENS,
        batch_size=cfg.judge.batch_size if cfg.judge.backend == CLI_BACKEND else 1,
    )


def make_judge(
    cfg: ScoreConfig,
    run_dir: Path,
    *,
    client: anthropic.Anthropic | None = None,
    effort: Effort = DEFAULT_EFFORT,
    rubric: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    claude: str = "claude",
) -> Scorer:
    """Judge for ``cfg.judge.backend`` with a resumable store at ``run_dir``.

    ``run_dir`` is ``$CXV_RUNS_DIR/score/<run>/``. The store does not depend on the backend, so
    a run can continue on the other one. ``client`` is only for ``anthropic``; the ``claude_cli``
    judge needs no key (see ``common/judge_cli.py``).
    """
    spec = build_spec(cfg, rubric, effort=effort)
    store = JudgeStore(run_dir, spec)
    if cfg.judge.backend == CLI_BACKEND:
        return ClaudeCliJudge(
            spec, store=store, concurrency=concurrency, timeout_s=timeout_s, claude=claude
        )
    return Judge(client or make_client(), spec, store=store)


class StoredMiss(JudgeError):
    """:meth:`StoredOnlyJudge.run` got an item with no stored verdict (nothing was sent)."""


class StoredOnlyJudge:
    """Reads verdicts from an existing judge store and can never judge (``--stored-only``).

    The no-call guarantee is structural: this class holds only a read-only
    :class:`~cx_voice.common.judge.JudgeStore`. It has no ``claude`` binary path, no Anthropic
    client, no subprocess and no ``check_ready``, so there is nothing to start. The scorer
    filters its items with :meth:`has` first; :meth:`run` raises :class:`StoredMiss` for an item
    that slipped through instead of returning a partial answer.
    """

    stored_only = True
    backend = "stored_only"

    def __init__(self, store: JudgeStore) -> None:
        if not store.read_only:
            raise ValueError("StoredOnlyJudge needs a read-only JudgeStore")
        self.store = store

    def has(self, item: JudgeItem) -> bool:
        return self.store.get(item) is not None

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for item in items:
            got = self.store.get(item)
            if got is None:
                raise StoredMiss(f"no stored verdict for {item.custom_id}; nothing was sent")
            out[item.custom_id] = got
        return out


def make_stored_only_judge(cfg: ScoreConfig, run_dir: Path) -> StoredOnlyJudge:
    """Store reader for ``run_dir``; fails on a missing or empty store and never creates one."""
    verdicts = run_dir / "verdicts.jsonl"
    if not (verdicts.is_file() and verdicts.stat().st_size > 0):
        raise JudgeError(
            f"--stored-only: the judge store {run_dir} is missing or empty (it is not created); "
            "check CXV_RUNS_DIR and CXV_JUDGE_MODEL, which name the store"
        )
    return StoredOnlyJudge(JudgeStore(run_dir, build_spec(cfg), read_only=True))


@dataclass(frozen=True)
class _Target:
    conv: int
    turn: int
    item: JudgeItem


def _collect_targets(
    convs: Sequence[Conversation],
    roles: Mapping[str, SourceRole],
    rep: ScoreReport,
    *,
    max_context_chars: int,
    max_turn_chars: int,
) -> list[_Target]:
    targets: list[_Target] = []
    for ci, conv in enumerate(convs):
        if roles[conv.source] != "voice":
            rep.unscored_sources += 1
            continue
        idx, skipped = eligible_turns(conv)
        rep.skipped.update(skipped)
        for ti in idx:
            text, cut = build_user_text(
                conv, ti, max_context_chars=max_context_chars, max_turn_chars=max_turn_chars
            )
            rep.truncated_contexts += int(cut)
            item = JudgeItem(custom_id_for(conv.conversation_id, ti), text)
            targets.append(_Target(ci, ti, item))
    rep.eligible_turns += len(targets)
    return targets


def _record(v: Verdict, min_score: float, rep: ScoreReport) -> tuple[float | None, bool]:
    """Update the report; returns ``(score to store or None, hard flagged)``."""
    if v.payload is None:
        reason = v.reason or "unknown"
        rep.unscored[reason.split(":", 1)[0]] += 1
        rep.unscored_reasons[v.custom_id] = reason
        rep.failed_items += 1
        return None, False
    verdict = ScoreVerdict.model_validate(v.payload)
    rep.scored += 1
    rep.flags.update(verdict.flags)
    rep.histogram[min(int(verdict.score * SCORE_BINS), SCORE_BINS - 1)] += 1
    hard = bool(HARD_FLAGS.intersection(verdict.flags))
    if hard:
        rep.hard_rejected += 1
    elif verdict.score < min_score:
        rep.below_min += 1
    else:
        rep.kept += 1
    return (None if hard else verdict.score), hard


def score_conversations(
    convs: Iterable[Conversation],
    cfg: ScoreConfig,
    judge: Scorer,
    *,
    roles: Mapping[str, SourceRole],
    report: ScoreReport | None = None,
    mode: Mode = "batch",
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
    score_limit: int | None = None,
    on_plan: Callable[[str], None] | None = None,
    on_items: Callable[[Sequence[JudgeItem]], None] | None = None,
) -> list[Conversation]:
    """Score eligible agent turns and annotate ``meta`` (see the module docstring).

    Input order is kept and no conversation is dropped. A failing judge call leaves that turn
    unscored (and so excluded); it never raises for a single bad item.

    ``score_limit`` (pilot) sends only the first N eligible turns to the judge; the rest are
    counted as ``unscored.score_limit`` and stay unscored, so a pilot is a sample, never a
    dataset. ``on_plan`` receives the call count and, for ``claude_cli``, the time estimate;
    ``on_items`` the items about to be judged (the build recorder reports progress from them).
    """
    rep = report if report is not None else ScoreReport()
    rep.model, rep.min_score = cfg.judge.model, cfg.min_score
    rep.backend = str(getattr(judge, "backend", "anthropic"))
    rep.score_limit = score_limit
    all_convs = list(convs)
    rep.conversations += len(all_convs)
    targets = _collect_targets(
        all_convs, roles, rep, max_context_chars=max_context_chars, max_turn_chars=max_turn_chars
    )
    sent = targets if score_limit is None else targets[:score_limit]
    if len(sent) < len(targets):
        rep.unscored["score_limit"] += len(targets) - len(sent)
    if isinstance(judge, StoredOnlyJudge):  # drop what the store lacks, before any run call
        rep.stored_only = True
        stored = [t for t in sent if judge.has(t.item)]
        rep.unscored["stored_only"] += len(sent) - len(stored)
        sent = stored
    if on_plan is not None:
        on_plan(_plan_text(rep.backend, len(sent), judge))
    sent_items = [t.item for t in sent]
    rep.sent = len(sent_items)
    if on_items is not None:
        on_items(sent_items)
    verdicts = judge.run(sent_items, mode=mode)
    rep.sync_usage, rep.batch_usage = total_usage(verdicts.values())
    real = call_stats_of(judge)
    if real is not None and real.calls:  # real calls of this run: batch, fallback and retries
        rep.cli_usage, rep.cli_calls = real.usage, real.calls
        rep.cli_thinking_tokens = real.thinking_tokens
        rep.stats = real
    else:  # nothing was called (all stored) or no call counter: from the stored verdicts
        rep.cli_usage, rep.cli_calls, rep.cli_thinking_tokens = cli_usage(verdicts.values())
    rep.cli_version = str(getattr(judge, "cli_version", lambda: "")())
    seen = sorted({v.backend for v in verdicts.values()})
    if seen:  # a resumed run can mix backends: say so
        rep.backend = "+".join(seen)
    scores: dict[int, dict[str, float]] = {}
    hard_turns: dict[int, list[int]] = {}
    for t in sent:
        score, hard = _record(verdicts[t.item.custom_id], cfg.min_score, rep)
        if score is not None:
            scores.setdefault(t.conv, {})[str(t.turn)] = score
        if hard:
            hard_turns.setdefault(t.conv, []).append(t.turn)
    out: list[Conversation] = []
    for ci, conv in enumerate(all_convs):
        if roles[conv.source] != "voice":
            out.append(conv)
            continue
        meta = dict(conv.meta or {})
        meta["turn_scores"] = scores.get(ci, {})
        meta["hard_flag_turns"] = sorted(hard_turns.get(ci, []))
        scored = conv.model_copy(update={"meta": meta})
        if not sft_target_indices(scored, cfg.min_score):
            rep.no_target_conversations += 1
        out.append(scored)
    return out


REVIEW_SAMPLE_SIZE = 50
REVIEW_TEXT_CHARS = 600


def review_sample(
    convs: Sequence[Conversation],
    roles: Mapping[str, SourceRole],
    *,
    seed: int,
    n: int = REVIEW_SAMPLE_SIZE,
) -> dict[str, list[Any]]:
    """``n`` random scored turns as table columns, for the MLflow review table.

    Call it on the output of :func:`score_conversations`, i.e. after redaction: the text is the
    redacted text. Deterministic for a given ``seed``. Empty when nothing was scored.
    """
    picks = [
        (ci, int(ti))
        for ci, c in enumerate(convs)
        if roles[c.source] == "voice"
        for ti in sorted((c.meta or {}).get("turn_scores", {}), key=int)
    ]
    chosen = sorted(random.Random(seed).sample(picks, min(n, len(picks))))
    cols: dict[str, list[Any]] = {
        k: [] for k in ("conversation_id", "source", "turn", "score", "customer_text", "agent_text")
    }
    for ci, ti in chosen:
        conv = convs[ci]
        last_customer = next(
            (t.text for t in reversed(conv.turns[:ti]) if t.role == "customer"), ""
        )
        cols["conversation_id"].append(conv.conversation_id)
        cols["source"].append(conv.source)
        cols["turn"].append(ti)
        cols["score"].append(conv.meta["turn_scores"][str(ti)] if conv.meta else None)
        cols["customer_text"].append(_clip(last_customer, REVIEW_TEXT_CHARS))
        cols["agent_text"].append(_clip(conv.turns[ti].text, REVIEW_TEXT_CHARS))
    return cols


def rubric_sha(rubric: str | None = None) -> str:
    """Short sha256 of the rubric text the judge is given."""
    text = rubric if rubric is not None else load_rubric()
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _plan_text(backend: str, n_calls: int, judge: Scorer) -> str:
    if isinstance(judge, StoredOnlyJudge):
        return f"score: {n_calls} turns read from the judge store only (--stored-only, no calls)"
    if backend == CLI_BACKEND:
        conc = int(getattr(judge, "concurrency", DEFAULT_CONCURRENCY))
        size = int(getattr(getattr(judge, "spec", None), "batch_size", 1))
        return estimate_cli_run(n_calls, conc, batch_size=size).describe()
    return f"{backend}: {n_calls} turns to score (cost lands in score.cost_usd)"


def sft_target_indices(conv: Conversation, min_score: float) -> list[int]:
    """Turn indices usable as SFT targets: scored >= min_score, not a macro or hard-flagged."""
    meta = conv.meta or {}
    macros = _macro_set(conv) | {int(i) for i in meta.get("hard_flag_turns", [])}
    return sorted(
        int(i)
        for i, s in meta.get("turn_scores", {}).items()
        if s >= min_score and int(i) not in macros
    )


# --- dry run ---------------------------------------------------------------------------------


def estimate_scoring_cost(
    convs: Iterable[Conversation],
    cfg: ScoreConfig,
    *,
    roles: Mapping[str, SourceRole],
    rubric: str | None = None,
    batch: bool = True,
    avg_output_tokens: int = 400,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
) -> CostEstimate:
    """Offline estimate for ``cxv data build`` (no API call; tokens ~ characters / 4).

    For exact input tokens of a few samples when live, use ``judge.count_tokens``.
    """
    rep = ScoreReport()
    targets = _collect_targets(
        list(convs), roles, rep, max_context_chars=max_context_chars, max_turn_chars=max_turn_chars
    )
    system = rubric if rubric is not None else load_rubric()
    total_chars = sum(len(t.item.user_text) for t in targets)
    avg_tokens = round(total_chars / 4 / len(targets)) if targets else 0
    return estimate_cost(
        len(targets),
        avg_tokens,
        model=cfg.judge.model,
        system_tokens=round(len(system) / 4),
        avg_output_tokens=avg_output_tokens,
        batch=batch,
    )

"""Label stage of the grounded build (task G.3, ADR-018): does each chunk back the real reply?

Runs after ``retrieve``. For each MultiDoc2Dial agent turn it asks the judge (same backend and
model as ``score.judge``; thinking off) to label every candidate chunk ``supports`` / ``partial`` /
``irrelevant`` against the REAL agent reply, and to say whether all factual claims of the reply
are backed. Claude only labels; it never writes a target (spec 5).

Candidates of a turn: the gold sections first, then the retrieved chunks, deduped, capped at
:data:`MAX_CANDIDATES` (so gold is never cut). The judge sees them in a seeded shuffled order
(``random.Random("<seed>|<conversation_id>|<turn>")``), so position carries no hint of gold or of
retrieval rank; the ``n -> chunk id`` mapping is kept here. Result per turn in ``meta``:

``meta["grounding_labels"]["<turn index>"] = {"chunks": {"<chunk id>": label},
"has_factual_claims", "all_claims_supported", "unsupported_claims"}``

A turn whose verdict is missing, malformed, labels a candidate not exactly once or contradicts
itself is a counted failure and gets no entry (fail closed: not usable). Only turns of the
``--label-splits`` splits are labelled (default ``train``; ``test`` and ``eval`` calls are an owner
decision). The sample (:func:`ordered_pool`) is stratified by split, domain and dialogue act with
``split.seed``; any prefix of it is proportional, so ``--label-limit N`` labels a stratified
sample (train-only order is unchanged by the split stratum). The full run needs
``--label-all`` (owner decision).

The labels live in memory (``GroundedResult.convs``) and in the judge store; nothing is written to
a stage file. G.4 runs in the same build and reads ``meta["grounding_labels"]``. Chunk text can
contain its own ``[1]`` link markers; the rubric tells the judge to ignore them, and G.4 must not
confuse them with the prompt's numbering.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal

import anthropic
from pydantic import BaseModel, ConfigDict, ValidationError

from cx_voice.common.config import ScoreConfig
from cx_voice.common.judge import (
    CLI_BACKEND,
    DEFAULT_EFFORT,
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
from cx_voice.common.schemas import Conversation, RagChunk
from cx_voice.data.format import legacy_split
from cx_voice.data.loaders import multidoc2dial as md2d
from cx_voice.data.score import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_TURN_CHARS,
    custom_id_for,
    render_context,
)

RUBRIC_PATH: Final = Path(__file__).resolve().parents[3] / "resources" / "grounding_rubric.md"
MAX_CANDIDATES: Final = 6
CONTEXT_TURNS: Final = 6
MAX_CHUNK_CHARS: Final = 2000
LABEL_MAX_TOKENS: Final = 1024
MAX_CLAIM_CHARS: Final = 150
"""Also stated in ``resources/grounding_rubric.md`` (a test keeps them equal)."""
TRAIN_SPLIT: Final = "train"
LABEL_SPLITS: Final = ("train", "test", "eval")
"""Values ``--label-splits`` accepts (default: train only)."""
Label = Literal["supports", "partial", "irrelevant"]
LABELS: Final[tuple[str, ...]] = ("supports", "partial", "irrelevant")
ACTS: Final = ("respond_solution", "query_condition", "other")

LABEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "chunks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer", "description": "Chunk number from the prompt."},
                    "label": {"type": "string", "enum": list(LABELS)},
                },
                "required": ["n", "label"],
                "additionalProperties": False,
            },
        },
        "has_factual_claims": {"type": "boolean"},
        "all_claims_supported": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["chunks", "has_factual_claims", "all_claims_supported", "unsupported_claims"],
    "additionalProperties": False,
}


class ChunkLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    n: int
    label: Label


class LabelVerdict(BaseModel):
    """Validated judge answer for one turn (the candidate check needs the turn: see below)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chunks: list[ChunkLabel]
    has_factual_claims: bool
    all_claims_supported: bool
    unsupported_claims: list[str]


class LabelFailure(ValueError):
    """The verdict cannot be used; ``reason`` is the counter key."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def check_verdict(v: LabelVerdict, n_candidates: int) -> dict[int, Label]:
    """``{n: label}`` when every candidate is labelled exactly once and the verdict is coherent."""
    ns = [c.n for c in v.chunks]
    if len(set(ns)) != len(ns):
        raise LabelFailure("duplicate_n")
    if set(ns) != set(range(1, n_candidates + 1)):
        raise LabelFailure("missing_or_unknown_n")
    out = {c.n: c.label for c in v.chunks}
    has_support = "supports" in out.values()
    bad = (
        (v.all_claims_supported and bool(v.unsupported_claims))
        or (not v.all_claims_supported and not v.unsupported_claims)
        or (not v.has_factual_claims and (has_support or bool(v.unsupported_claims)))
        or (v.has_factual_claims and v.all_claims_supported and not has_support)
    )
    if bad:
        raise LabelFailure("inconsistent")
    return out


# --- candidates and prompt -------------------------------------------------------------------


def candidates(conv: Conversation, turn: int) -> list[str]:
    """Members: gold sections first, then retrieved ids; deduped; capped (gold is never cut)."""
    r = ((conv.meta or {}).get("retrieval") or {}).get(str(turn)) or {}
    out: list[str] = []
    for cid in [*(r.get("gold_sections") or []), *(r.get("chunk_ids") or [])]:
        if cid not in out:
            out.append(cid)
    return out[:MAX_CANDIDATES]


def display_order(ids: Sequence[str], seed: int, conversation_id: str, turn: int) -> list[str]:
    """Deterministic shuffle of the members; position ``n`` of the result is chunk number ``n``."""
    out = list(ids)
    random.Random(f"{seed}|{conversation_id}|{turn}").shuffle(out)
    return out


def _esc(text: str, limit: int) -> str:
    clipped = text if len(text) <= limit else text[:limit] + " [clipped]"
    return clipped.replace("<", "&lt;")  # data cannot close the prompt's own tags


def build_user_text(
    conv: Conversation,
    turn: int,
    cands: Sequence[RagChunk],
    *,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
) -> str:
    """Per-turn judge message: the last turns, the real reply, the numbered chunks."""
    window = conv.turns[max(0, turn - CONTEXT_TURNS) : turn]
    context, omitted = render_context(window, max_context_chars, max_turn_chars)
    cut = turn - len(window)  # turns before the window
    if cut:
        body = context.split("\n", 1)[1] if omitted else context
        context = f"[earlier turns omitted: {cut + omitted}]\n{body}"
    reply = _esc(conv.turns[turn].text, max_turn_chars)
    blocks = [
        f"[{n}] {_esc(c.title, 200)}\n{_esc(c.content, MAX_CHUNK_CHARS)}"
        for n, c in enumerate(cands, 1)
    ]
    chunks = "\n\n".join(blocks)
    return (
        f"<context>\n{context}\n</context>\n<agent_reply>\n{reply}\n</agent_reply>\n"
        f"<chunks>\n{chunks}\n</chunks>"
    )


# --- sample ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelTarget:
    conv: int
    turn: int
    domain: str
    act: str
    split: str = TRAIN_SPLIT


def act_group(da: str | None) -> str:
    if da and da.startswith("respond_solution"):
        return "respond_solution"
    return "query_condition" if da == "query_condition" else "other"


def with_gold_chunks(
    chunks: dict[str, RagChunk], convs: Sequence[Conversation]
) -> dict[str, RagChunk]:
    """``chunks`` plus the MultiDoc2Dial sections of gold ids the retrieve store lacks.

    The retrieve stage stores only retrieved chunks; a gold section outside the top-k is read
    from the (cached) MultiDoc2Dial docs. An id found nowhere is an error (never labelled blind).
    """
    need = {c for conv in convs for t in range(len(conv.turns)) for c in candidates(conv, t)}
    missing = need - chunks.keys()
    if not missing:
        return chunks
    # ADR-018: no restricted chunk goes into training data. MultiDoc2Dial is public; OSCAR has no
    # gold sections, so this branch never reads a restricted source.
    docs, _ = md2d.load_docs()
    by_id = {c.id: c for c in docs}
    unknown = missing - by_id.keys()
    if unknown:
        raise JudgeError(
            f"{len(unknown)} candidate chunk ids are in no store, e.g. {sorted(unknown)[0]}"
        )
    return {**chunks, **{i: by_id[i] for i in missing}}


def eligible_targets(
    convs: Sequence[Conversation], splits: Sequence[str] = (TRAIN_SPLIT,)
) -> list[LabelTarget]:
    """Agent turns of ``splits`` that were retrieved for and have at least one candidate."""
    bad = set(splits) - set(LABEL_SPLITS)
    if bad:
        raise ValueError(f"unknown label split(s): {sorted(bad)}")
    out: list[LabelTarget] = []
    for ci, conv in enumerate(convs):
        meta = conv.meta or {}
        split = str(meta.get("assigned_split"))
        if split not in splits:
            continue
        domain = str(meta.get("domain") or conv.intent or "unknown")
        for key in sorted(meta.get("retrieval") or {}, key=int):
            ti = int(key)
            if candidates(conv, ti) and conv.turns[ti].role == "agent":
                da = ((meta.get("grounding") or {}).get(key) or {}).get("da")
                out.append(LabelTarget(ci, ti, domain, act_group(da), split))
    return out


def ordered_pool(targets: Sequence[LabelTarget], seed: int) -> list[LabelTarget]:
    """Seeded order in which every prefix is proportional over (split, domain, act) strata.

    Each stratum is shuffled with the seed; item ``r`` of a stratum of size ``s`` gets the key
    ``(r + 0.5) / s`` and all items are sorted by key (ties by stratum name). The first ``N``
    therefore hold each stratum in proportion to its size, within one item. Train strata keep
    the shuffle seed of the train-only order, so adding test / eval never reorders train turns
    among themselves (their cached verdicts stay valid).

    Deliberate shim (task 1.6): the stratum name, hence the shuffle-seed prefix and the tie-sort
    key, uses the legacy split name (``test`` -> ``dev``), so a ``--label-limit N`` pilot draws
    the same turns in the same order as before the rename.
    """
    strata: dict[tuple[str, str, str], list[LabelTarget]] = {}
    for t in targets:
        strata.setdefault((legacy_split(t.split), t.domain, t.act), []).append(t)
    keyed: list[tuple[float, tuple[str, str, str], int, LabelTarget]] = []
    for name in sorted(strata):
        items = sorted(strata[name], key=lambda t: (t.conv, t.turn))
        split, domain, act = name
        prefix = "" if split == TRAIN_SPLIT else f"{split}|"
        random.Random(f"{seed}|{prefix}{domain}|{act}").shuffle(items)
        keyed.extend(((r + 0.5) / len(items), name, r, t) for r, t in enumerate(items))
    keyed.sort(key=lambda k: k[:3])
    return [k[3] for k in keyed]


# --- report ----------------------------------------------------------------------------------


@dataclass
class LabelReport:
    model: str = ""
    backend: str = ""
    cli_version: str = ""
    judge_digest: str = ""
    label_limit: int | None = None
    splits: list[str] = field(default_factory=lambda: [TRAIN_SPLIT])
    """Splits labelled (``--label-splits``)."""
    pool: int = 0
    """Eligible turns of :attr:`splits` before the limit."""
    sent: int = 0
    labelled: int = 0
    failures: Counter[str] = field(default_factory=Counter)
    chunk_labels: Counter[str] = field(default_factory=Counter)
    gold_labels: Counter[str] = field(default_factory=Counter)
    retrieved_only_labels: Counter[str] = field(default_factory=Counter)
    has_claims: int = 0
    all_supported: int = 0
    usage: Usage = field(default_factory=Usage)
    calls: int = 0
    thinking_tokens: int = 0
    wall_seconds: float = 0.0
    cache_only: bool = False
    """``--label-cache-only``: every verdict came from the store; ``calls``, ``thinking_tokens`` and
    ``usage`` are zero (the stored verdicts' historical cost is not this run's)."""
    store_hits: int = 0
    """Verdicts read from the store (cache-only runs)."""
    stats: CallStats = field(default_factory=CallStats)
    """Real ``claude`` calls of this run (latency, retries, per-call tokens); see ``calls``."""
    pool_by_split: Counter[str] = field(default_factory=Counter)
    sent_by_split: Counter[str] = field(default_factory=Counter)
    labelled_by_split: Counter[str] = field(default_factory=Counter)
    """Per split of :attr:`splits` (names from ``LABEL_SPLITS``): the pool, the turns sent and
    the turns with a valid verdict; ``label.split.<split>.{pool,sent,labelled}`` in MLflow."""

    def as_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "label.pool": self.pool,
            "label.sent": self.sent,
            "label.labelled": self.labelled,
            "label.failed": sum(self.failures.values()),
            "label.has_factual_claims": self.has_claims,
            "label.all_claims_supported": self.all_supported,
            "label.cli.calls": self.calls,
            "label.cli.thinking_tokens": self.thinking_tokens,
            "label.tokens.input": self.usage.input_tokens,
            "label.tokens.cache_read": self.usage.cache_read_tokens,
            "label.tokens.cache_creation": self.usage.cache_creation_tokens,
            "label.tokens.output": self.usage.output_tokens,
            "label.wall_seconds": self.wall_seconds,
            "label.cache_only": float(self.cache_only),
            "label.store_hits": self.store_hits,
        }
        calls = replace(self.stats, calls=self.calls)
        out.update(stats_metrics("label", calls, self.sent))
        out["label.failed_items"] = sum(self.failures.values())
        out["label.skipped"] = 0.0
        for name, counts in (
            ("pool", self.pool_by_split),
            ("sent", self.sent_by_split),
            ("labelled", self.labelled_by_split),
        ):
            out.update({f"label.split.{s}.{name}": float(counts[s]) for s in self.splits})
        out.update({f"label.failure.{k}": v for k, v in sorted(self.failures.items())})
        out.update({f"label.chunk.{k}": v for k, v in sorted(self.chunk_labels.items())})
        out.update({f"label.gold.{k}": v for k, v in sorted(self.gold_labels.items())})
        out.update(
            {f"label.retrieved_only.{k}": v for k, v in sorted(self.retrieved_only_labels.items())}
        )
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "cli_version": self.cli_version,
            "judge_digest": self.judge_digest,
            "label_limit": self.label_limit,
            "label_splits": self.splits,
            "pool": self.pool,
            "sent": self.sent,
            "labelled": self.labelled,
            "by_split": {
                s: {
                    "pool": self.pool_by_split[s],
                    "sent": self.sent_by_split[s],
                    "labelled": self.labelled_by_split[s],
                }
                for s in self.splits
            },
            "failures": dict(sorted(self.failures.items())),
            "chunk_labels": dict(sorted(self.chunk_labels.items())),
            "gold_labels": dict(sorted(self.gold_labels.items())),
            "retrieved_only_labels": dict(sorted(self.retrieved_only_labels.items())),
            "thinking_tokens": self.thinking_tokens,
            "cache_only": self.cache_only,
            "store_hits": self.store_hits,
            "has_factual_claims": self.has_claims,
            "all_claims_supported": self.all_supported,
            "wall_seconds": round(self.wall_seconds, 1),
        }


# --- judge -----------------------------------------------------------------------------------


def load_rubric(path: Path | None = None) -> str:
    return (path or RUBRIC_PATH).read_text(encoding="utf-8")


def build_label_spec(
    cfg: ScoreConfig, rubric: str | None = None, *, effort: Effort = DEFAULT_EFFORT
) -> JudgeSpec:
    """Same backend and model as the scorer; the rubric text is part of the spec digest."""
    if cfg.judge.backend not in ("anthropic", CLI_BACKEND):
        raise JudgeError("score.judge.backend must be 'claude_cli' or 'anthropic'")
    return JudgeSpec(
        model=cfg.judge.model,
        system=rubric if rubric is not None else load_rubric(),
        schema=LABEL_SCHEMA,
        output_model=LabelVerdict,
        effort=effort,
        max_tokens=LABEL_MAX_TOKENS,
    )


def label_run_name(cfg: ScoreConfig) -> str:
    return "judge-" + build_label_spec(cfg).digest()


def make_label_judge(
    cfg: ScoreConfig,
    run_dir: Path,
    *,
    client: anthropic.Anthropic | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    claude: str = "claude",
) -> Scorer:
    """Judge with a resumable store at ``run_dir`` (``$CXV_RUNS_DIR/label/judge-<digest>``)."""
    spec = build_label_spec(cfg)
    store = JudgeStore(run_dir, spec)
    if cfg.judge.backend == CLI_BACKEND:
        return ClaudeCliJudge(
            spec, store=store, concurrency=concurrency, timeout_s=timeout_s, claude=claude
        )
    return Judge(client or make_client(), spec, store=store)


class LabelCacheMiss(JudgeError):
    """``--label-cache-only``: a label is not in the store (nothing was sent to a judge)."""


class CacheOnlyJudge:
    """Reads verdicts from the label store and never calls a judge (``--label-cache-only``).

    Starts no process and makes no request (no ``claude``, not even ``claude auth status``). A
    turn whose verdict is absent, or stored for a different prompt (``content_sha``), is a miss:
    :meth:`run` raises :class:`LabelCacheMiss` with the miss count and the first ``custom_id``,
    before any result is used. Hits are counted in ``hits``.
    """

    cache_only = True

    def __init__(self, cfg: ScoreConfig, run_dir: Path) -> None:
        self.backend = cfg.judge.backend
        self.store = JudgeStore(run_dir, build_label_spec(cfg))
        self.hits = 0
        self.misses = 0

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        missing: list[str] = []
        for item in items:
            got = self.store.get(item)
            if got is None:
                missing.append(item.custom_id)
            else:
                out[item.custom_id] = got
        self.hits, self.misses = len(out), len(missing)
        if missing:
            raise LabelCacheMiss(
                f"--label-cache-only: {len(missing)} of {len(items)} labels are not in the "
                f"label store (first custom_id {missing[0]}); nothing was sent to a judge"
            )
        return out


def make_cache_only_judge(cfg: ScoreConfig, run_dir: Path) -> CacheOnlyJudge:
    """The store reader; fails fast on a missing or empty store, without creating one."""
    verdicts, meta = run_dir / "verdicts.jsonl", run_dir / "meta.json"
    if not (meta.is_file() and verdicts.is_file() and verdicts.stat().st_size > 0):
        raise LabelCacheMiss(
            f"--label-cache-only: the label store {run_dir} is missing or empty (it is not "
            "created); check CXV_RUNS_DIR and CXV_JUDGE_MODEL, which name the store"
        )
    return CacheOnlyJudge(cfg, run_dir)


# --- stage -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Item:
    target: LabelTarget
    cands: list[str]
    item: JudgeItem


def _plan_text(backend: str, n_calls: int, judge: Scorer) -> str:
    if getattr(judge, "cache_only", False):
        return f"label: {n_calls} turns, read from the label store only (--label-cache-only)"
    if backend == CLI_BACKEND:
        conc = int(getattr(judge, "concurrency", DEFAULT_CONCURRENCY))
        return "label: " + estimate_cli_run(n_calls, conc).describe()
    return f"label: {backend}: {n_calls} turns to label"


def _count(
    rep: LabelReport, conv: Conversation, t: LabelTarget, cands: list[str], out: dict[int, Label]
) -> None:
    gold = set(((conv.meta or {}).get("retrieval") or {})[str(t.turn)].get("gold_sections") or [])
    for n, cid in enumerate(cands, 1):
        rep.chunk_labels[out[n]] += 1
        (rep.gold_labels if cid in gold else rep.retrieved_only_labels)[out[n]] += 1


def label_conversations(
    convs: Iterable[Conversation],
    chunks: dict[str, RagChunk],
    cfg: ScoreConfig,
    judge: Scorer,
    *,
    seed: int,
    limit: int | None = None,
    label_all: bool = False,
    splits: Sequence[str] = (TRAIN_SPLIT,),
    report: LabelReport | None = None,
    on_plan: Callable[[str], None] | None = None,
    on_items: Callable[[Sequence[JudgeItem]], None] | None = None,
) -> tuple[list[Conversation], LabelReport]:
    """Label the sampled turns and add ``meta["grounding_labels"]`` (see the module docstring).

    ``limit`` labels the first N turns of the stratified order; without it ``label_all`` must be
    set (the full run is an explicit owner decision). ``splits``: the splits to label (default
    train; test / eval are an owner decision). Conversations are returned whole, in order.
    ``on_items`` receives the items about to be judged (progress for the build recorder).
    """
    if limit is None and not label_all:
        raise JudgeError("the full label run needs label_all=True (--label-all)")
    rep = report if report is not None else LabelReport()
    rep.splits = [s for s in LABEL_SPLITS if s in splits]
    all_convs = list(convs)
    chunks = with_gold_chunks(chunks, all_convs)
    pool = ordered_pool(eligible_targets(all_convs, rep.splits), seed)
    sent = pool if limit is None else pool[:limit]
    rep.model, rep.label_limit, rep.pool, rep.sent = cfg.judge.model, limit, len(pool), len(sent)
    rep.pool_by_split, rep.sent_by_split = (Counter(t.split for t in g) for g in (pool, sent))
    rep.backend = str(getattr(judge, "backend", "anthropic"))
    rep.judge_digest = build_label_spec(cfg).digest()
    items: list[_Item] = []
    for t in sent:
        conv = all_convs[t.conv]
        cands = display_order(candidates(conv, t.turn), seed, conv.conversation_id, t.turn)
        text = build_user_text(conv, t.turn, [chunks[c] for c in cands])
        item = JudgeItem(custom_id_for(conv.conversation_id, t.turn), text)
        items.append(_Item(t, cands, item))
    if on_plan is not None:
        on_plan(_plan_text(rep.backend, len(items), judge))
    if on_items is not None:
        on_items([i.item for i in items])
    started = time.monotonic()
    verdicts = judge.run([i.item for i in items], mode="sync")
    rep.wall_seconds = time.monotonic() - started
    sync, batch = total_usage(verdicts.values())
    cli, rep.calls, rep.thinking_tokens = cli_usage(verdicts.values())
    real = call_stats_of(judge)
    if real is not None and real.calls:  # real calls of this run, retries and failures included
        cli, rep.calls, rep.thinking_tokens, rep.stats = (
            real.usage, real.calls, real.thinking_tokens, real,
        )  # fmt: skip
    rep.usage = sync + batch + cli
    if getattr(judge, "cache_only", False):  # nothing was called: the stored cost is not this run's
        rep.cache_only, rep.store_hits = True, len(verdicts)
        rep.calls, rep.thinking_tokens, rep.usage = 0, 0, Usage()
    rep.cli_version = str(getattr(judge, "cli_version", lambda: "")())
    labels: dict[int, dict[str, Any]] = {}
    for it in items:
        _store(rep, all_convs, it, verdicts[it.item.custom_id], labels)
    out = []
    for ci, conv in enumerate(all_convs):
        if ci not in labels:
            out.append(conv)
            continue
        meta = dict(conv.meta or {})
        meta["grounding_labels"] = labels[ci]
        out.append(conv.model_copy(update={"meta": meta}))
    return out, rep


def _store(
    rep: LabelReport,
    convs: list[Conversation],
    it: _Item,
    v: Verdict,
    labels: dict[int, dict[str, Any]],
) -> None:
    if v.payload is None:
        rep.failures[(v.reason or "no_verdict").split(":", 1)[0]] += 1
        return
    try:
        verdict = LabelVerdict.model_validate(v.payload)
        by_n = check_verdict(verdict, len(it.cands))
    except ValidationError:
        rep.failures["schema_invalid"] += 1
        return
    except LabelFailure as exc:
        rep.failures[exc.reason] += 1
        return
    t = it.target
    _count(rep, convs[t.conv], t, it.cands, by_n)
    rep.labelled += 1
    rep.labelled_by_split[t.split] += 1
    rep.has_claims += verdict.has_factual_claims
    rep.all_supported += verdict.all_claims_supported
    labels.setdefault(t.conv, {})[str(t.turn)] = {
        "chunks": {cid: by_n[n] for n, cid in enumerate(it.cands, 1)},
        "has_factual_claims": verdict.has_factual_claims,
        "all_claims_supported": verdict.all_claims_supported,
        "unsupported_claims": [c[:MAX_CLAIM_CHARS] for c in verdict.unsupported_claims],
    }


__all__ = [
    "LabelReport",
    "LabelVerdict",
    "build_label_spec",
    "candidates",
    "label_conversations",
    "label_run_name",
    "make_label_judge",
    "ordered_pool",
]

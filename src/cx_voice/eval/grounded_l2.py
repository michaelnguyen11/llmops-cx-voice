"""Grounded L2 judge (task G.7, ADR-018): absolute scores per (item, reply), one Claude call each.

Same backend and pattern as the data judges (``data/label.py``, ``data/cite.py``): a
:class:`~cx_voice.common.judge.JudgeSpec` (rubric ``resources/grounded_judge_rubric.md``, JSON
schema, strict output model, effort ``low``), a resumable
:class:`~cx_voice.common.judge.JudgeStore` under ``$CXV_RUNS_DIR/eval-grounded/judge-<digest>``,
and ``claude_cli`` (the Claude subscription, ``claude -p``, thinking off) by default or the
``anthropic`` API. The spec digest covers the rubric text; the report also records the rubric's
sha256.

Scores (:class:`GroundedVerdict`):

* ``faithful`` + ``unbacked_claims``: every factual claim is backed by ANY shown document (for
  ``abstain`` / ``small_talk`` items: no invented facts). Deliberately not "backed by the chunk it
  cites": the plain voice model never cites, so a cite-based verdict would fail it by
  construction and make the plain-vs-grounded comparison meaningless;
* ``unbacked_by_cited_chunk``: claims that the chunk the reply cites for them does not back
  (empty when the reply has no citation; a non-empty list for a reply without one is a bad
  verdict). Reported as a rate over judged replies that cite;
* ``human_likeness`` 1-5 and ``correctness`` 1-5 against the reference.

Fail closed: a missing, malformed or self-contradictory verdict (``faithful`` with unbacked claims,
or not faithful with none) is a counted failure. The headline rates and means are over the SAMPLED
items with a failure counted as not faithful and scored 1 (:meth:`L2Score.value`); the
valid-only versions (``*_valid``) and the failures per model are reported next to them.

Not a gate judge: ``L2Thresholds`` rejects ``claude_cli`` (ADR-016), and the pairwise human-likeness
test, traces and calibration are M4 (4.2-4.3). These are per-reply absolute scores only.

The cache id is ``g`` + 40 hex of ``sha256(item id, reply)``, so two models with the same reply
to an item share one call.
"""

from __future__ import annotations

import hashlib
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final

import anthropic
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from cx_voice.common.config import JudgeConfig
from cx_voice.common.judge import (
    CLI_BACKEND,
    DEFAULT_EFFORT,
    Judge,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Scorer,
    cli_usage,
    make_client,
)
from cx_voice.common.judge_cli import DEFAULT_CONCURRENCY, DEFAULT_TIMEOUT_S, ClaudeCliJudge
from cx_voice.common.rag_prompt import render_documents
from cx_voice.common.schemas import EvalItem, RagChunk
from cx_voice.eval.grounded_l1 import find_citations

RUBRIC_PATH: Final = Path(__file__).resolve().parents[3] / "resources" / "grounded_judge_rubric.md"
L2_MAX_TOKENS: Final = 1024
MAX_CLAIMS: Final = 10
MAX_CLAIM_CHARS: Final = 150
"""Also stated in the rubric (a test keeps them equal)."""
MAX_CONTEXT_CHARS: Final = 4000
MAX_CHUNK_CHARS: Final = 2000
MAX_REPLY_CHARS: Final = 3000
NOT_SAMPLED: Final = "not_sampled"
"""Reason of an item left out by ``--judge-limit`` (not a failure)."""

GROUNDED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "unbacked_claims": {"type": "array", "items": {"type": "string"}},
        "unbacked_by_cited_chunk": {"type": "array", "items": {"type": "string"}},
        "human_likeness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "correctness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    },
    "required": [
        "faithful",
        "unbacked_claims",
        "unbacked_by_cited_chunk",
        "human_likeness",
        "correctness",
    ],
    "additionalProperties": False,
}

Claim = Annotated[str, StringConstraints(min_length=1, max_length=MAX_CLAIM_CHARS)]


class GroundedVerdict(BaseModel):
    """Validated judge answer; inconsistent ``faithful`` / ``unbacked_claims`` is rejected."""

    model_config = ConfigDict(extra="forbid", strict=True)

    faithful: bool
    unbacked_claims: list[Claim] = Field(max_length=MAX_CLAIMS)
    unbacked_by_cited_chunk: list[Claim] = Field(max_length=MAX_CLAIMS)
    human_likeness: int = Field(ge=1, le=5)
    correctness: int = Field(ge=1, le=5)

    @model_validator(mode="after")
    def _consistent(self) -> GroundedVerdict:
        if self.faithful == bool(self.unbacked_claims):
            raise ValueError("faithful must be true exactly when unbacked_claims is empty")
        return self


# --- prompt ----------------------------------------------------------------------------------


def _esc(text: str, limit: int) -> str:
    clipped = text if len(text) <= limit else text[:limit] + " [clipped]"
    return clipped.replace("<", "&lt;")  # data cannot close the prompt's own tags


def customer_text(item: EvalItem) -> str:
    """The customer message of the last user turn, without the rendered documents block."""
    last = item.context[-1].content
    prefix = render_documents(item.rag_context or [])
    if prefix and last.startswith(prefix + "\n\n"):
        return last[len(prefix) + 2 :]
    return last


def _conversation(item: EvalItem) -> str:
    lines: list[str] = []
    for m in item.context[:-1]:
        if m.role in ("user", "assistant"):
            lines.append(f"[{'customer' if m.role == 'user' else 'agent'}] {m.content}")
    lines.append(f"[customer] {customer_text(item)}")
    text = "\n".join(lines)
    clipped = text if len(text) <= MAX_CONTEXT_CHARS else "[clipped] " + text[-MAX_CONTEXT_CHARS:]
    return clipped.replace("<", "&lt;")


def _documents(chunks: Sequence[RagChunk]) -> str:
    return "\n\n".join(
        f"[{n}] {_esc(c.title, 200)}\n{_esc(c.content, MAX_CHUNK_CHARS)}"
        for n, c in enumerate(chunks, 1)
    )


def build_user_text(item: EvalItem, reply: str) -> str:
    """Judge message: expected behaviour, conversation, numbered documents, reference, reply."""
    return (
        f"<expected>{item.expected_behavior}</expected>\n"
        f"<conversation>\n{_conversation(item)}\n</conversation>\n"
        f"<documents>\n{_documents(item.rag_context or [])}\n</documents>\n"
        f"<reference>\n{_esc(item.reference, MAX_REPLY_CHARS)}\n</reference>\n"
        f"<reply>\n{_esc(reply, MAX_REPLY_CHARS)}\n</reply>"
    )


def custom_id(item_id: str, reply: str) -> str:
    return "g" + hashlib.sha256(f"{item_id}\x1f{reply}".encode()).hexdigest()[:40]


# --- judge -----------------------------------------------------------------------------------


class JudgeModelMissing(JudgeError):
    """No real judge model (``CXV_JUDGE_MODEL`` unset or ``none``): a refusal (exit 3)."""


def load_rubric(path: Path | None = None) -> str:
    return (path or RUBRIC_PATH).read_text(encoding="utf-8")


def rubric_sha256(rubric: str | None = None) -> str:
    return hashlib.sha256((rubric if rubric is not None else load_rubric()).encode()).hexdigest()


def build_spec(judge: JudgeConfig, rubric: str | None = None) -> JudgeSpec:
    if judge.backend not in ("anthropic", CLI_BACKEND):
        raise JudgeError("grounded L2 judge backend must be 'claude_cli' or 'anthropic'")
    if judge.model == "none":
        raise JudgeModelMissing("grounded L2 needs a real judge model: set CXV_JUDGE_MODEL")
    return JudgeSpec(
        model=judge.model,
        system=rubric if rubric is not None else load_rubric(),
        schema=GROUNDED_SCHEMA,
        output_model=GroundedVerdict,
        effort=DEFAULT_EFFORT,
        max_tokens=L2_MAX_TOKENS,
    )


def run_name(judge: JudgeConfig) -> str:
    return "judge-" + build_spec(judge).digest()


def make_grounded_judge(
    judge: JudgeConfig,
    runs_dir: Path,
    *,
    client: anthropic.Anthropic | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    claude: str = "claude",
) -> Scorer:
    """Judge with a resumable store at ``runs_dir/eval-grounded/judge-<digest>``."""
    spec = build_spec(judge)
    store = JudgeStore(runs_dir / "eval-grounded" / ("judge-" + spec.digest()), spec)
    if judge.backend == CLI_BACKEND:
        return ClaudeCliJudge(
            spec, store=store, concurrency=concurrency, timeout_s=timeout_s, claude=claude
        )
    return Judge(client or make_client(), spec, store=store)


# --- run -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class L2Score:
    """Scores of one (item, reply), or ``reason`` when the verdict failed (fail closed)."""

    id: str
    expected: str
    faithful: bool | None = None
    unbacked_claims: int = 0
    human_likeness: int | None = None
    correctness: int | None = None
    reason: str | None = None
    cites: bool = False
    """The reply has a citation-like marker (only then is ``unbacked_by_cited_chunk`` judged)."""
    unbacked_by_cited_chunk: int = 0

    @property
    def ok(self) -> bool:
        return self.reason is None

    @property
    def sampled(self) -> bool:
        return self.reason != NOT_SAMPLED

    def value(self, metric: str) -> float:
        """Fail closed: a failed verdict scores the worst value (not faithful, 1 of 5)."""
        if metric == "faithful":
            return float(self.ok and bool(self.faithful))
        if metric == "cited_backed":
            return float(self.ok and self.unbacked_by_cited_chunk == 0)
        score = self.human_likeness if metric == "human_likeness" else self.correctness
        return float(score) if self.ok and score is not None else 1.0


def _score(
    item: EvalItem, reply: str, payload: Mapping[str, Any] | None, reason: str | None
) -> L2Score:
    exp = str(item.expected_behavior)
    cites = find_citations(reply).markers > 0
    if payload is None:
        return L2Score(item.id, exp, reason=(reason or "no_verdict").split(":", 1)[0], cites=cites)
    try:
        v = GroundedVerdict.model_validate(payload)
    except ValidationError:
        return L2Score(item.id, exp, reason="bad_verdict", cites=cites)
    if v.unbacked_by_cited_chunk and not cites:  # the rubric says empty without citations
        return L2Score(item.id, exp, reason="bad_verdict", cites=cites)
    return L2Score(
        item.id,
        exp,
        v.faithful,
        len(v.unbacked_claims),
        v.human_likeness,
        v.correctness,
        cites=cites,
        unbacked_by_cited_chunk=len(v.unbacked_by_cited_chunk),
    )


def judge_sample(items: Sequence[EvalItem], limit: int | None, seed: int) -> list[EvalItem]:
    """All items, or a seeded sample of ``limit`` (same items for every model; paired)."""
    if limit is None or limit >= len(items):
        return list(items)
    if limit < 1:
        raise ValueError("judge limit must be >= 1")
    key = {i.id: hashlib.sha256(f"{seed}|{i.id}".encode()).hexdigest() for i in items}
    keep = set(sorted(key, key=key.__getitem__)[:limit])
    return [i for i in items if i.id in keep]


def judge_replies(
    items: Sequence[EvalItem],
    replies: Mapping[str, Mapping[str, str]],
    judge: Scorer,
    stats: dict[str, int] | None = None,
) -> dict[str, list[L2Score]]:
    """``model -> [L2Score per item]`` (item order). One call per distinct (item, reply).

    ``stats`` (optional) receives ``verdicts``, ``calls`` (``claude_cli`` verdicts, stored ones
    included; stored verdicts are not re-run) and ``thinking_tokens`` (what the CLI reported for
    them; thinking is meant to be off, ADR-016).
    """
    unique: dict[str, JudgeItem] = {}
    for model_replies in replies.values():
        for item in items:
            reply = model_replies[item.id]
            cid = custom_id(item.id, reply)
            if cid not in unique:
                unique[cid] = JudgeItem(cid, build_user_text(item, reply))
    verdicts = judge.run(list(unique.values()), mode="sync") if unique else {}
    if stats is not None:
        _, calls, thinking = cli_usage(verdicts.values())
        stats.update(verdicts=len(verdicts), calls=calls, thinking_tokens=thinking)
    out: dict[str, list[L2Score]] = {}
    for model, model_replies in replies.items():
        scores: list[L2Score] = []
        for item in items:
            reply = model_replies[item.id]
            v = verdicts.get(custom_id(item.id, reply))
            scores.append(_score(item, reply, v.payload if v else None, v.reason if v else None))
        out[model] = scores
    return out


def _mean(xs: Sequence[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def _agg(scores: Sequence[L2Score]) -> dict[str, Any]:
    """Fail-closed means over the SAMPLED items (a failed verdict is not faithful and scores 1),
    plus the same over valid verdicts only (``*_valid``)."""
    sampled = [s for s in scores if s.sampled]
    ok = [s for s in sampled if s.ok]
    cited = [s for s in ok if s.cites]
    out: dict[str, Any] = {
        "sampled": len(sampled),
        "judged": len(ok),
        "failed": len(sampled) - len(ok),
        "unbacked_claims": sum(s.unbacked_claims for s in ok),
        "cited_replies": len(cited),
        "unbacked_by_cited_chunk_rate": _mean(
            [float(s.unbacked_by_cited_chunk > 0) for s in cited]
        ),
    }
    for m, key in (
        ("faithful", "faithful_rate"),
        ("human_likeness", "human_likeness_mean"),
        ("correctness", "correctness_mean"),
    ):
        out[key] = _mean([s.value(m) for s in sampled])
        out[key + "_valid"] = _mean([s.value(m) for s in ok])
    return out


def l2_report(scores: Sequence[L2Score]) -> dict[str, Any]:
    """Aggregate of one model (see :func:`_agg`), failures by reason, per expected behaviour.

    Items left out by a judge sample (:data:`NOT_SAMPLED`) are neither judged nor failed.
    """
    failed = Counter(s.reason for s in scores if s.reason not in (None, NOT_SAMPLED))
    expected = sorted({s.expected for s in scores})
    return {
        "items": len(scores),
        **_agg(scores),
        "failed_by_reason": dict(failed),
        "complete": not failed,
        "by_expected": {e: _agg([s for s in scores if s.expected == e]) for e in expected},
    }


__all__ = [
    "GROUNDED_SCHEMA",
    "NOT_SAMPLED",
    "GroundedVerdict",
    "JudgeModelMissing",
    "L2Score",
    "build_spec",
    "build_user_text",
    "custom_id",
    "customer_text",
    "judge_replies",
    "judge_sample",
    "l2_report",
    "make_grounded_judge",
    "rubric_sha256",
    "run_name",
]

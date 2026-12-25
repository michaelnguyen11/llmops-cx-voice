"""``cxv eval calibrate``: judge-label agreement and position bias of the L2 judge (4.3, FR-E3).

Scope (this module): the **pairwise human-likeness** judge (``select_l2``, the
``# Human-likeness (pairwise)`` rubric section). Label rows with ``task: "score"`` (correctness and
policy) are parsed and validated, and reported ``deferred``: that calibration is not built.

**Labels** (:func:`load_labels`, JSONL, outside git under ``$CXV_RUNS_DIR/calibration/``): one row
per pair, the texts exactly as the annotators saw them (after gold_norm), 1-3 annotators per pair
with the slot order each one saw (``shown_a``) and their answer (``A``/``B``/``TIE``); ``repeat_of``
marks an attention pair re-shown in the swapped order (annotator flip rate). Every answer,
annotator or judge, is mapped into the **candidate frame**: candidate 1, tie 0.5, reference 0
(three ordered categories).

**Label source**: every label says who made it, ``human`` or ``ai:<backend>:<model>``
(``cxv eval calibrate-labels``, owner decision 2026-12-25), one source per annotator. The report,
its tags and params and the gate report repeat it. AI labels show consistency between models, not
agreement with people. Two AI annotators are two different models, and none is the judge.

**Statistics** (:func:`analyse`):

- Label consensus: strict majority, else tie (3 annotators: majority of 3; 2: agree, else tie).
- Agreement between annotators first: Krippendorff's alpha (interval metric, missing labels
  allowed), the linear-weighted Cohen's kappa of every annotator pair and their mean, the flip
  rate on repeats.
- Judge vs labels (primary): linear-weighted kappa between the judge's **both-orders combined
  outcome** (``PairResult.kind``: win 1, loss 0, judge_tie / disagree / identical 0.5, the exact
  gate rule) and the label consensus, threshold 0.61 (point estimate, inclusive).
- **Pass** (:func:`decide`) iff kappa_w >= 0.61 **and** no pair misses a judge verdict **and**
  at least ``MIN_CALIBRATION_PAIRS`` (100) judged non-repeat pairs **and** at least 2
  annotators on every non-repeat pair with annotator alpha defined **and** every non-repeat pair
  against a ``human:`` reference **and** the run is complete (no retryable failure, no untraced
  call, no stop at the call ceiling); the report lists ``pass_reasons`` and ``fail_reasons``.
  Also: unweighted 3-class kappa, decisive-only 2-class kappa, raw agreement, 3x3 confusion, the
  judge as one more rater, the per-order kappa (one judge call in the slot order each annotator
  saw, vs that annotator), the win-rate bias (judge minus consensus) and detection accuracy.
- Position bias over the labelled pairs: flip and hard-flip rate, A-share, both-A / both-B with
  the exact sign test (``select_l2.sign_test_p``) and the ``A_SHARE_WARN`` / ``FLIP_WARN``
  warnings; reported, never failed (the combined rule is order-symmetric).
- Intervals: percentile bootstrap over **items** (all labels and both judge orders of a pair move
  together), 10,000 resamples, seed ``calibrate|<labels sha256>``; resamples with an undefined
  statistic are counted and dropped. Degenerate inputs give ``None``, never NaN.
- Annotator alpha below 0.61 makes the judge criterion ceiling-limited: the report says so; the
  fallback is the owner's decision.

**Verdicts.** Both ``JudgeItem`` s of a pair are rebuilt (``select_l2.build_user_text`` with the
row's ``judge_prompt_version``, ``select_l2.custom_id``) and looked up in the calibration's own
store ``$CXV_RUNS_DIR/calibration/judge-<spec digest>/`` (the gate never reads it). It is a
``gate_l2.GateJudgeStore``: only a verdict its ``traced.json`` proves was traced in MLflow counts.
A stored verdict without that proof is missing (reason ``untraced``) and leaves the run incomplete.
The same holds for ``--store <dir>`` (read-only): the gate's store keeps the record, an
``eval-select`` store does not. A missing verdict lowers n and is never judged silently. The judge
is ``l2.judge`` of ``configs/gates/thresholds.yaml``; a stored verdict of another backend is
refused. New calls need ``--allow-judge-calls N`` (at most N real calls this run, every call an
MLflow trace, ledger ``$CXV_RUNS_DIR/calibration/calls.json``) and go only to the calibration
store; they judge missing and untraced verdicts. A usage-limit pause leaves the run incomplete
(never a pass); the same command resumes it.

**Report**: one top-level MLflow eval run ``calibrate-<labels sha8>`` with the tags and the
``calibrate/report.json`` (``format: cx-voice/calibrate/v2``) and ``calibrate/summary.md``
artifacts that ``cxv gate run`` (4.4) reads, plus the same two files locally.

Host code only: nothing here imports ``swift`` or ``vllm``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from cx_voice.common.config import JudgeConfig, load_gates
from cx_voice.common.env import Settings, context_tags
from cx_voice.common.judge import (
    JudgeError,
    JudgeItem,
    JudgeSpec,
    Scorer,
    Verdict,
)
from cx_voice.common.judge_cli import (
    JudgeAuthError,
    JudgeLimitReached,
    is_full_model_id,
    model_key,
)
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import PARENT_RUN_ENV, TrackingError, TrackingServerError
from cx_voice.eval import gate_l2, select_l2
from cx_voice.eval.select_l2 import Answer, Order, PairResult

TASK: Final = "4.3"
FORMAT: Final = "cx-voice/calibrate/v2"
KAPPA_MIN: Final = 0.61
"""Judge-label linear-weighted kappa needed to pass (spec 5, "iterate while < 0.61"); inclusive."""
MIN_CALIBRATION_PAIRS: Final = 100
"""Judged non-repeat pairs needed to pass (design B.1 composition: 100 pairs). A module constant,
not a thresholds key: it is part of what "a passing calibration" means."""
MIN_LABELS_PER_PAIR: Final = 2
"""Annotators needed on every non-repeat pair: one annotator has no agreement to compare."""
HUMAN_REF_PREFIX: Final = "human:"
"""Every non-repeat pair's ``reference_ref`` must name the gold human reply (the gate's
comparison is candidate vs gold)."""
ALPHA_CEILING: Final = 0.61
"""Annotator alpha below this makes the judge criterion ceiling-limited (owner decides, Q2)."""
RESAMPLES: Final = 10_000
CI_LEVEL: Final = 0.95
_EPS: Final = 1e-12
"""Float slack for the inclusive boundary: a kappa that is 0.61 up to rounding passes."""

CAND, TIE, REF = 1.0, 0.5, 0.0
FRAME: Final = (REF, TIE, CAND)
"""The candidate frame: three ordered categories, reference < tie < candidate."""
FRAME_NAMES: Final = ("ref", "tie", "cand")
DECISIVE: Final = (REF, CAND)
DIR: Final = "calibration"
"""Labels, the calibration's judge store and call ledger, under ``$CXV_RUNS_DIR``."""
UNTRACED: Final = "untraced"
LEDGER_PREFIX: Final = "calibrate:"
_MAPPED = {"cand": CAND, "tie": TIE, "ref": REF}
_KIND = {"win": CAND, "loss": REF, "judge_tie": TIE, "disagree": TIE, "identical": TIE}
_ROLES = frozenset({"system", "user", "assistant", "tool", "tool_call"})

Weights = Literal["none", "linear", "quadratic"]
Log = Callable[[str], None]
Result = tuple[int, dict[str, Any]]
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 3


class Refused(ValueError):
    """A precondition is not met (exit 3): bad labels, an unknown store, a forbidden option."""


class LabelError(Refused):
    """The label file breaks the B.1 rules; the message names the line."""


# --- label source --------------------------------------------------------------------------------

HUMAN: Final = "human"
AI: Final = "ai"
MIXED: Final = "mixed"
AI_MEANING: Final = (
    "the labels were made by AI models, not people: this shows consistency between models, "
    "not agreement with people"
)


def ai_source(backend: str, model: str) -> str:
    return f"{AI}:{backend}:{model}"


def source_model(source: str) -> str | None:
    """The model of an AI label source; ``None`` for a human one."""
    return None if source == HUMAN else source.split(":", 2)[2]


def gate_judge(settings: Settings, repo: Path) -> JudgeConfig:
    """``l2.judge`` of ``configs/gates/thresholds.yaml``: the judge a calibration is about."""
    from cx_voice.data.cli_ops import config_env

    path = repo / "configs" / "gates" / "thresholds.yaml"
    judge = load_gates(path, env=config_env(settings, no_score=True)).l2.judge
    if judge.model == "none":
        raise Refused("set CXV_JUDGE_MODEL to the gate's judge model")
    return judge


# --- label schema (design B.1) -----------------------------------------------------------------

Annotator = Annotated[str, Field(pattern=r"^a[0-9]{1,4}$")]
"""Pseudonymous ids only (``a1``, ``a2``, ...): never a name or an email."""
Violation = Literal[
    "secret_ask", "claims_human", "invented_detail", "channel_move", "invented_commitment"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _check_context(context: Sequence[Mapping[str, Any]]) -> None:
    for i, m in enumerate(context):
        if m.get("role") not in _ROLES:
            raise ValueError(f"context[{i}].role must be one of {sorted(_ROLES)}")
        if not isinstance(m.get("content"), str | None):
            raise ValueError(f"context[{i}].content must be a string")


def _unique_annotators(labels: Sequence[PairLabel | ScoreLabel]) -> None:
    names = [lab.annotator for lab in labels]
    dupes = sorted(n for n, c in Counter(names).items() if c > 1)
    if dupes:
        raise ValueError(f"annotator labelled the row twice: {', '.join(dupes)}")


class _Label(_Strict):
    annotator: Annotator
    source: str = Field(pattern=r"^(human|ai:[a-z_]+:\S+)$")
    """Who made the label: ``human`` or ``ai:<backend>:<model>``."""

    @model_validator(mode="after")
    def _full_model_id(self) -> _Label:
        model = source_model(self.source)
        if model is not None and not is_full_model_id(model):
            raise ValueError(f"source {self.source!r} needs the full model id, not an alias")
        return self


class PairLabel(_Label):
    shown_a: Literal["candidate", "reference"]
    """Which reply sat in slot A for this annotator (seeded per annotator per pair)."""
    answer: Literal["A", "B", "TIE"]
    confidence: int | None = Field(default=None, ge=1, le=3)


class PairRow(_Strict):
    task: Literal["pairwise"]
    pair_id: str = Field(min_length=1, max_length=128)
    item_id: str = Field(min_length=1)
    selection_set: str | None = Field(default=None, alias="set")
    context: list[dict[str, Any]] = Field(min_length=1)
    candidate: str
    reference: str
    candidate_ref: str | None = None
    reference_ref: str | None = None
    judge_prompt_version: int
    repeat_of: str | None = None
    labels: list[PairLabel] = Field(min_length=1)

    @model_validator(mode="after")
    def _rules(self) -> PairRow:
        if self.judge_prompt_version not in select_l2.PROMPT_VERSIONS:
            raise ValueError(
                f"judge_prompt_version must be one of {list(select_l2.PROMPT_VERSIONS)}"
            )
        _check_context(self.context)
        _unique_annotators(self.labels)
        if self.repeat_of == self.pair_id:
            raise ValueError("repeat_of names the row itself")
        return self

    def same_pair(self, other: PairRow) -> bool:
        return (self.item_id, self.context, self.candidate, self.reference) == (
            other.item_id,
            other.context,
            other.candidate,
            other.reference,
        ) and self.judge_prompt_version == other.judge_prompt_version


class ScoreLabel(_Label):
    correctness: int = Field(ge=1, le=5)
    policy: int = Field(ge=1, le=5)
    violations: list[Violation] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def _unique(self) -> ScoreLabel:
        if len(set(self.violations)) != len(self.violations):
            raise ValueError("violations must be unique")
        return self


class ScoreRow(_Strict):
    task: Literal["score"]
    score_id: str = Field(min_length=1, max_length=128)
    item_id: str = Field(min_length=1)
    selection_set: str | None = Field(default=None, alias="set")
    context: list[dict[str, Any]] = Field(min_length=1)
    reference: str
    reply: str
    reply_ref: str | None = None
    labels: list[ScoreLabel] = Field(min_length=1)

    @model_validator(mode="after")
    def _rules(self) -> ScoreRow:
        _check_context(self.context)
        _unique_annotators(self.labels)
        return self


class ExcludedRow(_Strict):
    """A pair that was drawn but has no labels: a labeller refused it or gave a bad answer."""

    task: Literal["excluded"]
    pair_id: str = Field(min_length=1, max_length=128)
    item_id: str = Field(min_length=1)
    repeat_of: str | None = None
    reason: str = Field(min_length=1)


_ROW: TypeAdapter[PairRow | ScoreRow | ExcludedRow] = TypeAdapter(
    Annotated[PairRow | ScoreRow | ExcludedRow, Field(discriminator="task")]
)


@dataclass(frozen=True)
class Labels:
    path: Path
    sha256: str
    pairs: list[PairRow]
    """Every pairwise row, repeats included, in file order."""
    scores: list[ScoreRow]
    excluded: list[ExcludedRow]
    sources: dict[str, str]
    """Annotator -> label source, over every row."""

    @property
    def kind(self) -> str:
        """``human``, ``ai`` or ``mixed``."""
        kinds = {HUMAN if s == HUMAN else AI for s in self.sources.values()}
        return kinds.pop() if len(kinds) == 1 else MIXED

    @property
    def source_tag(self) -> str:
        return ",".join(sorted(set(self.sources.values())))

    @property
    def primary(self) -> list[PairRow]:
        """The pairs that are not attention repeats: the calibration items."""
        return [p for p in self.pairs if p.repeat_of is None]

    @property
    def repeats(self) -> list[PairRow]:
        return [p for p in self.pairs if p.repeat_of is not None]


def _first_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    where = ".".join(str(x) for x in err["loc"]) or "row"
    return f"{where}: {err['msg']}"


def load_labels(path: Path) -> Labels:
    """Parse and validate the label file; :class:`LabelError` names the first bad line."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise LabelError(f"cannot read labels {path}: {type(exc).__name__}") from None
    pairs: list[PairRow] = []
    scores: list[ScoreRow] = []
    excluded: list[ExcludedRow] = []
    seen_pair: dict[str, int] = {}
    seen_score: dict[str, int] = {}
    for n, line in enumerate(raw.decode("utf-8", errors="strict").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            raise LabelError(f"line {n}: not JSON") from None
        if not isinstance(obj, dict):
            raise LabelError(f"line {n}: not a JSON object")
        try:
            row = _ROW.validate_python(obj)
        except ValidationError as exc:
            raise LabelError(f"line {n}: {_first_error(exc)}") from None
        if isinstance(row, PairRow | ExcludedRow):
            if row.pair_id in seen_pair:
                raise LabelError(
                    f"line {n}: pair_id {row.pair_id!r} repeats line {seen_pair[row.pair_id]}"
                )
            seen_pair[row.pair_id] = n
            if isinstance(row, PairRow):
                pairs.append(row)
            else:
                excluded.append(row)
        else:
            if row.score_id in seen_score:
                raise LabelError(
                    f"line {n}: score_id {row.score_id!r} repeats line {seen_score[row.score_id]}"
                )
            seen_score[row.score_id] = n
            scores.append(row)
    first_line: dict[tuple[int, str, str, str], int] = {}
    for p in pairs:
        if p.repeat_of is not None:
            continue
        key = (p.judge_prompt_version, p.item_id, p.candidate, p.reference)
        ln = seen_pair[p.pair_id]
        if key in first_line:
            raise LabelError(
                f"line {ln}: pair {p.pair_id!r} duplicates the pair on line {first_line[key]} "
                "(same judge_prompt_version, item_id, candidate and reference); a pair shown "
                "again must be a repeat_of row"
            )
        first_line[key] = ln
    by_id = {p.pair_id: p for p in pairs}
    for p in pairs:
        if p.repeat_of is None:
            continue
        ln = seen_pair[p.pair_id]
        orig = by_id.get(p.repeat_of)
        if orig is None:
            raise LabelError(f"line {ln}: repeat_of {p.repeat_of!r} is not a pair_id of the file")
        if orig.repeat_of is not None:
            raise LabelError(f"line {ln}: repeat_of {p.repeat_of!r} is itself a repeat")
        if not p.same_pair(orig):
            raise LabelError(
                f"line {ln}: a repeat must show the same item, context, replies and judge "
                f"prompt version as {p.repeat_of!r}"
            )
    if not any(p.repeat_of is None for p in pairs):
        raise LabelError("no pairwise rows to calibrate (score rows alone are deferred)")
    sha = hashlib.sha256(raw).hexdigest()
    return Labels(path, sha, pairs, scores, excluded, _sources(pairs, scores))


def _sources(pairs: Sequence[PairRow], scores: Sequence[ScoreRow]) -> dict[str, str]:
    """One source per annotator, and one annotator per AI model: the same model twice is not a
    second opinion."""
    rows: list[PairRow | ScoreRow] = [*pairs, *scores]
    out: dict[str, str] = {}
    for row in rows:
        for lab in row.labels:
            if out.setdefault(lab.annotator, lab.source) != lab.source:
                raise LabelError(f"annotator {lab.annotator} has two label sources")
    by_model: dict[str, str] = {}
    for annotator, source in sorted(out.items()):
        model = source_model(source)
        if model is None:
            continue
        other = by_model.setdefault(model_key(model), annotator)
        if other != annotator:
            raise LabelError(f"annotators {other} and {annotator} are the same model ({model})")
    return out


def check_independent(labels: Labels, judge_model: str) -> None:
    """Refuse AI labels made by the judge model: the judge would agree with itself."""
    models = {a: m for a, s in sorted(labels.sources.items()) if (m := source_model(s))}
    if models and not is_full_model_id(judge_model):
        raise Refused(
            f"judge model {judge_model!r} is an alias: AI labels need its full model id, to show "
            "that the judge did not make them"
        )
    same = [a for a, m in models.items() if model_key(m) == model_key(judge_model)]
    if same:
        raise Refused(
            f"annotator {', '.join(same)} is the judge model {judge_model}: the judge would "
            "agree with itself"
        )


# --- frame mapping and consensus ---------------------------------------------------------------


def label_value(label: PairLabel) -> float:
    """An annotator's answer in the candidate frame: the slot they saw decides the sign."""
    if label.answer == "TIE":
        return TIE
    picked_a = label.answer == "A"
    cand_in_a = label.shown_a == "candidate"
    return CAND if picked_a == cand_in_a else REF


def judge_order_value(result: PairResult, order: Order) -> float | None:
    """One judge call in the candidate frame (``ab``: candidate in slot A); ``None`` if failed."""
    mapped = result.mapped(order)
    return None if mapped is None else _MAPPED[mapped]


def judge_outcome(result: PairResult) -> float | None:
    """The both-orders combined outcome: ``PairResult.kind`` -> 1 / 0.5 / 0, ``None`` if failed."""
    return _KIND.get(result.kind)


def consensus(values: Sequence[float]) -> float:
    """Strict majority of the frame labels, else a tie (all three differ; two that disagree)."""
    if not values:
        raise ValueError("no labels")
    value, count = Counter(values).most_common(1)[0]
    return value if count * 2 > len(values) else TIE


# --- agreement statistics ----------------------------------------------------------------------


def _index(categories: Sequence[float]) -> dict[float, int]:
    return {c: i for i, c in enumerate(categories)}


def _weight(i: int, j: int, k: int, weights: Weights) -> float:
    if weights == "none":
        return 1.0 if i == j else 0.0
    d = abs(i - j) / (k - 1) if k > 1 else 0.0
    return 1.0 - d if weights == "linear" else 1.0 - d * d


def kappa_from_table(table: Sequence[Sequence[float]], weights: Weights = "linear") -> float | None:
    """Cohen's kappa of a k x k count table (rows rater 1, columns rater 2); ``None`` when there
    is no data or the expected agreement is 1 (a single category: kappa undefined)."""
    k = len(table)
    n = sum(sum(row) for row in table)
    if n <= 0:
        return None
    rows = [sum(table[i]) / n for i in range(k)]
    cols = [sum(table[i][j] for i in range(k)) / n for j in range(k)]
    po = pe = 0.0
    for i in range(k):
        for j in range(k):
            w = _weight(i, j, k, weights)
            po += w * table[i][j] / n
            pe += w * rows[i] * cols[j]
    if pe >= 1.0 - _EPS:
        return None
    return (po - pe) / (1.0 - pe)


def confusion(
    x: Sequence[float], y: Sequence[float], categories: Sequence[float] = FRAME
) -> list[list[int]]:
    if len(x) != len(y):
        raise ValueError("raters must label the same items")
    idx = _index(categories)
    table = [[0] * len(categories) for _ in categories]
    for a, b in zip(x, y, strict=True):
        table[idx[a]][idx[b]] += 1
    return table


def cohen_kappa(
    x: Sequence[float],
    y: Sequence[float],
    weights: Weights = "linear",
    categories: Sequence[float] = FRAME,
) -> float | None:
    """Cohen's kappa of two raters over the same items; weights on the category index distance
    (linear ``1 - |i-j|/(k-1)``, quadratic its square): on the frame a candidate-vs-tie
    disagreement costs half under linear weights, as in the gate's arithmetic."""
    return kappa_from_table(confusion(x, y, categories), weights)


Coincidence = dict[tuple[float, float], float]


def unit_coincidence(values: Sequence[float | None]) -> Coincidence:
    """One unit's coincidences: each ordered pair of its pairable values, weighted 1/(m-1).
    A unit with fewer than two values contributes nothing."""
    vs = [v for v in values if v is not None]
    m = len(vs)
    out: Coincidence = {}
    if m < 2:
        return out
    for i, a in enumerate(vs):
        for j, b in enumerate(vs):
            if i != j:
                out[(a, b)] = out.get((a, b), 0.0) + 1.0 / (m - 1)
    return out


def alpha_from_coincidence(o: Mapping[tuple[float, float], float]) -> float | None:
    """Krippendorff's alpha, interval metric (delta^2 = (a - b)^2), from a coincidence matrix;
    ``None`` with fewer than two pairable values or no expected disagreement."""
    totals: dict[float, float] = {}
    for (a, _), w in o.items():
        totals[a] = totals.get(a, 0.0) + w
    n = sum(totals.values())
    if n < 2 - _EPS:
        return None
    do = sum(w * (a - b) ** 2 for (a, b), w in o.items()) / n
    de = sum(na * nb * (a - b) ** 2 for a, na in totals.items() for b, nb in totals.items())
    de /= n * (n - 1)
    if de <= _EPS:
        return None
    return 1.0 - do / de


def _add(total: Coincidence, part: Mapping[tuple[float, float], float]) -> None:
    for key, w in part.items():
        total[key] = total.get(key, 0.0) + w


def krippendorff_alpha(units: Sequence[Sequence[float | None]]) -> float | None:
    """Krippendorff's alpha, interval metric, any number of raters, ``None`` for a missing label."""
    total: Coincidence = {}
    for u in units:
        _add(total, unit_coincidence(u))
    return alpha_from_coincidence(total)


def passes(kappa: float | None, threshold: float = KAPPA_MIN) -> bool:
    """The calibration rule: point estimate ``>= threshold`` (inclusive), ``None`` fails."""
    return kappa is not None and kappa >= threshold - _EPS


def decide(
    kappa: float | None,
    n_pairs: int,
    n_missing: int,
    *,
    min_labels_seen: int = MIN_LABELS_PER_PAIR,
    alpha: float | None = 1.0,
    non_human_refs: int = 0,
    min_pairs: int = MIN_CALIBRATION_PAIRS,
) -> tuple[bool, list[str], list[str]]:
    """The pass rule: kappa_w >= :data:`KAPPA_MIN` (inclusive) **and** no missing verdict **and**
    at least ``min_pairs`` judged non-repeat pairs **and** every non-repeat pair labelled by at
    least :data:`MIN_LABELS_PER_PAIR` annotators (``min_labels_seen``: the fewest on any pair)
    with annotator alpha defined **and** every non-repeat pair against a ``human:`` reference.
    Returns ``(pass, pass_reasons, fail_reasons)``; ``pass`` is true iff ``fail_reasons`` is
    empty."""
    ok: list[str] = []
    bad: list[str] = []
    if kappa is None:
        bad.append("kappa_w undefined")
    elif passes(kappa):
        ok.append(f"kappa_w {kappa:.4f} >= {KAPPA_MIN}")
    else:
        bad.append(f"kappa_w {kappa:.4f} < {KAPPA_MIN}")
    if n_missing == 0:
        ok.append("no missing verdict")
    else:
        bad.append(f"{n_missing} pairs missing a judge verdict (n_missing must be 0)")
    if n_pairs >= min_pairs:
        ok.append(f"{n_pairs} judged pairs >= {min_pairs}")
    else:
        bad.append(f"{n_pairs} judged pairs < {min_pairs}")
    if min_labels_seen >= MIN_LABELS_PER_PAIR:
        ok.append(f"every pair has >= {MIN_LABELS_PER_PAIR} annotators")
    else:
        bad.append(f"a pair has {min_labels_seen} annotator(s) < {MIN_LABELS_PER_PAIR} per pair")
    if alpha is not None:
        ok.append(f"annotator alpha defined ({alpha:.4f})")
    else:
        bad.append("annotator alpha undefined (no agreement between annotators to compare with)")
    if non_human_refs == 0:
        ok.append(f"every reference_ref starts with {HUMAN_REF_PREFIX}")
    else:
        bad.append(
            f"{non_human_refs} pairs have a reference_ref not starting with {HUMAN_REF_PREFIX} "
            "(calibration is candidate vs gold)"
        )
    return not bad, ok, bad


def percentile_ci(stats: Sequence[float], level: float = CI_LEVEL) -> list[float] | None:
    """Nearest-rank percentile interval, the rule of ``select_l2.bootstrap_mean``."""
    if not stats:
        return None
    s = sorted(stats)
    b = len(s)
    return [s[round((1 - level) / 2 * (b - 1))], s[round((1 + level) / 2 * (b - 1))]]


def item_bootstrap(
    n_items: int,
    stat: Callable[[Sequence[int]], Mapping[str, float | None]],
    *,
    seed: str,
    resamples: int = RESAMPLES,
) -> dict[str, dict[str, Any]]:
    """Percentile bootstrap over **items**: each resample draws ``n_items`` item indices with
    replacement (one ``random.Random(seed)``) and ``stat`` computes every statistic from them, so
    all labels and both judge orders of an item move together. A statistic that is ``None`` (or
    not finite) on a resample is counted in ``undefined`` and dropped."""
    if n_items <= 0:
        return {}
    rng = random.Random(seed)
    population = range(n_items)
    values: dict[str, list[float]] = {}
    undefined: Counter[str] = Counter()
    for _ in range(resamples):
        idx = rng.choices(population, k=n_items)
        for key, v in stat(idx).items():
            if v is None or not math.isfinite(v):
                undefined[key] += 1
            else:
                values.setdefault(key, []).append(v)
    for key in undefined:
        values.setdefault(key, [])
    return {
        key: {"ci95": percentile_ci(vals), "undefined": undefined[key], "resamples": resamples}
        for key, vals in values.items()
    }


# --- analysis ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """One calibration item: a primary pair with its frame labels and the judge's result."""

    row: PairRow
    labels: dict[str, float]
    """Annotator -> frame label."""
    shown: dict[str, Order]
    """Annotator -> the judge order matching the slots they saw (``ab``: candidate in A)."""
    result: PairResult

    @property
    def consensus(self) -> float:
        return consensus(list(self.labels.values()))

    @property
    def judge(self) -> float | None:
        return judge_outcome(self.result)


def make_items(labels: Labels, results: Mapping[str, PairResult]) -> list[Item]:
    out = []
    for row in labels.primary:
        out.append(
            Item(
                row,
                {lab.annotator: label_value(lab) for lab in row.labels},
                {
                    lab.annotator: ("ab" if lab.shown_a == "candidate" else "ba")
                    for lab in row.labels
                },
                results[row.pair_id],
            )
        )
    return out


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _pairwise_annotators(items: Sequence[Item], annotators: Sequence[str]) -> dict[str, Any]:
    pairs: dict[str, Any] = {}
    for i, a in enumerate(annotators):
        for b in annotators[i + 1 :]:
            both = [it for it in items if a in it.labels and b in it.labels]
            k = cohen_kappa([it.labels[a] for it in both], [it.labels[b] for it in both])
            pairs[f"{a}|{b}"] = {"n": len(both), "kappa_w": k}
    defined = [p["kappa_w"] for p in pairs.values() if p["kappa_w"] is not None]
    return {"pairs": pairs, "mean_kappa_w": _mean(defined)}


def _annotator_flips(labels: Labels) -> dict[str, Any]:
    by_id = {p.pair_id: p for p in labels.pairs}
    swapped = flips = same_order = 0
    for rep in labels.repeats:
        assert rep.repeat_of is not None
        orig = {lab.annotator: lab for lab in by_id[rep.repeat_of].labels}
        for lab in rep.labels:
            first = orig.get(lab.annotator)
            if first is None:
                continue
            if first.shown_a == lab.shown_a:
                same_order += 1
                continue
            swapped += 1
            flips += int(label_value(first) != label_value(lab))
    return {
        "repeat_rows": len(labels.repeats),
        "n": swapped,
        "flips": flips,
        "rate": flips / swapped if swapped else None,
        "same_order": same_order,
    }


def _detection(values: Sequence[float]) -> dict[str, Any]:
    """Against the known truth when the reference is the human reply: picking it is correct."""
    return {
        "n": len(values),
        "accuracy": _mean([1.0 - v for v in values]),
        "decisive_correct": (sum(v == REF for v in values) / len(values)) if values else None,
    }


def position_stats(results: Sequence[PairResult]) -> dict[str, Any]:
    """Flip, hard flip, A-share, both-A / both-B with the exact sign test, and the warnings of
    ``select_l2`` (same definitions as ``l2_report``) over fully answered, non-identical pairs."""
    valid = [r for r in results if not r.failed and not r.identical]
    flips = sum(r.mapped("ab") != r.mapped("ba") for r in valid)
    hard = sum({r.mapped("ab"), r.mapped("ba")} == {"cand", "ref"} for r in valid)
    both_a = sum(r.ab.winner == r.ba.winner == "A" for r in valid)
    both_b = sum(r.ab.winner == r.ba.winner == "B" for r in valid)
    slots = Counter(a.winner for r in valid for a in (r.ab, r.ba))
    decisive = slots["A"] + slots["B"]
    a_share = slots["A"] / decisive if decisive else None
    flip_rate = flips / len(valid) if valid else None
    warnings: list[str] = []
    if a_share is not None and a_share > select_l2.A_SHARE_WARN:
        warnings.append(f"A-share {a_share:.2f} > {select_l2.A_SHARE_WARN:.2f}")
    if flip_rate is not None and flip_rate > select_l2.FLIP_WARN:
        warnings.append(f"flip rate {flip_rate:.2f} > {select_l2.FLIP_WARN:.2f}")
    return {
        "n": len(valid),
        "flip_rate": flip_rate,
        "hard_flip_rate": hard / len(valid) if valid else None,
        "flips": flips,
        "hard_flips": hard,
        "a_share": a_share,
        "decisive_answers": decisive,
        "both_a": both_a,
        "both_b": both_b,
        "sign_test_p": select_l2.sign_test_p(both_a, both_b),
        "warnings": warnings,
    }


def _judge_vs_rows(items: Sequence[Item]) -> tuple[list[float], list[float]]:
    scored = [it for it in items if it.judge is not None]
    return [it.judge for it in scored if it.judge is not None], [it.consensus for it in scored]


def _resample_stats(items: Sequence[Item]) -> Callable[[Sequence[int]], dict[str, float | None]]:
    """Statistics of one item resample, from per-item precomputed parts."""
    fidx = _index(FRAME)
    coinc = [unit_coincidence(list(it.labels.values())) for it in items]
    cells = [(fidx[it.judge], fidx[it.consensus]) if it.judge is not None else None for it in items]
    pairs = [(it.judge, it.consensus) if it.judge is not None else None for it in items]

    def stat(idx: Sequence[int]) -> dict[str, float | None]:
        total: Coincidence = {}
        table = [[0.0] * 3 for _ in range(3)]
        js: list[float] = []
        hs: list[float] = []
        for i in idx:
            _add(total, coinc[i])
            cell, pair = cells[i], pairs[i]
            if cell is not None and pair is not None:
                table[cell[0]][cell[1]] += 1
                js.append(pair[0])
                hs.append(pair[1])
        bias = (sum(js) - sum(hs)) / len(js) if js else None
        return {
            "kappa_w": kappa_from_table(table, "linear"),
            "win_rate_bias": bias,
            "alpha": alpha_from_coincidence(total),
        }

    return stat


def analyse(
    labels: Labels,
    results: Mapping[str, PairResult],
    *,
    seed: str | None = None,
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    """Every statistic of the report except identities and usage. ``results``: pair_id ->
    ``PairResult`` for every primary pair (a failed one is missing and lowers n)."""
    items = make_items(labels, results)
    annotators = sorted({a for it in items for a in it.labels})
    scored = [it for it in items if it.judge is not None]
    js, hs = _judge_vs_rows(items)

    alpha = krippendorff_alpha([[it.labels.get(a) for a in annotators] for it in items])
    alpha_judge = krippendorff_alpha(
        [[*(it.labels.get(a) for a in annotators), it.judge] for it in items]
    )
    hh = _pairwise_annotators(items, annotators)
    per_annotator: dict[str, Any] = {}
    for a in annotators:
        both = [it for it in scored if a in it.labels]
        per_annotator[a] = {
            "n": len(both),
            "kappa_w": cohen_kappa(
                [it.judge for it in both if it.judge is not None], [it.labels[a] for it in both]
            ),
        }
    jh_defined = [v["kappa_w"] for v in per_annotator.values() if v["kappa_w"] is not None]

    order_j: list[float] = []
    order_h: list[float] = []
    for it in items:
        for a, order in it.shown.items():
            v = judge_order_value(it.result, order)
            if v is not None and not it.result.identical:
                order_j.append(v)
                order_h.append(it.labels[a])

    dec = [(j, h) for j, h in zip(js, hs, strict=True) if j in DECISIVE and h in DECISIVE]
    kappa_w = cohen_kappa(js, hs, "linear") if js else None
    boot = item_bootstrap(
        len(items), _resample_stats(items), seed=seed or "calibrate", resamples=resamples
    )
    human_ref = [it for it in scored if (it.row.reference_ref or "").startswith(HUMAN_REF_PREFIX)]
    j_rate, h_rate = _mean(js), _mean(hs)
    ceiling = alpha is not None and alpha < ALPHA_CEILING
    agreement = {
        "annotators": annotators,
        "n_items": len(items),
        "n_labels": sum(len(it.labels) for it in items),
        "labels_per_item": dict(sorted(Counter(len(it.labels) for it in items).items())),
        "alpha": alpha,
        "alpha_ci95": boot.get("alpha", {}).get("ci95"),
        "alpha_undefined_resamples": boot.get("alpha", {}).get("undefined", 0),
        "pairwise_kappa_w": hh["pairs"],
        "mean_pairwise_kappa_w": hh["mean_kappa_w"],
        "flip": _annotator_flips(labels),
        "consensus_counts": {
            name: sum(it.consensus == v for it in items)
            for name, v in zip(FRAME_NAMES, FRAME, strict=True)
        },
        "ceiling_limited": ceiling,
        "note": (
            f"annotator alpha {alpha:.3f} < {ALPHA_CEILING}: a judge kappa >= {KAPPA_MIN} is "
            "ceiling-limited; the fallback criterion is the owner's decision (design Q2)"
            if ceiling and alpha is not None
            else None
        ),
    }
    judge_vs_labels = {
        "rule": f"kappa_w (linear) of the judge's combined outcome vs the label consensus >= "
        f"{KAPPA_MIN} (point estimate, inclusive); overall pass also needs n_missing 0 and "
        f">= {MIN_CALIBRATION_PAIRS} judged pairs",
        "threshold": KAPPA_MIN,
        "n": len(js),
        "kappa_w": kappa_w,
        "kappa_w_ci95": boot.get("kappa_w", {}).get("ci95"),
        "kappa_w_undefined_resamples": boot.get("kappa_w", {}).get("undefined", 0),
        "kappa_unweighted": cohen_kappa(js, hs, "none") if js else None,
        "kappa_decisive": (
            cohen_kappa([d[0] for d in dec], [d[1] for d in dec], "none", DECISIVE) if dec else None
        ),
        "n_decisive": len(dec),
        "raw_agreement": (sum(j == h for j, h in zip(js, hs, strict=True)) / len(js))
        if js
        else None,
        "confusion": {
            "labels": list(FRAME_NAMES),
            "rows": "judge",
            "columns": "label consensus",
            "matrix": confusion(js, hs),
        },
        "judge_as_rater": {
            "mean_kappa_w_judge_label": _mean(jh_defined),
            "mean_kappa_w_between_annotators": hh["mean_kappa_w"],
            "per_annotator": per_annotator,
            "alpha_with_judge": alpha_judge,
        },
        "per_order": {"n": len(order_j), "kappa_w": cohen_kappa(order_j, order_h, "linear")},
        "win_rate": {
            "judge": j_rate,
            "labels": h_rate,
            "bias": (j_rate - h_rate) if j_rate is not None and h_rate is not None else None,
            "bias_ci95": boot.get("win_rate_bias", {}).get("ci95"),
        },
        "detection": {
            "reference": "items whose reference_ref starts with human: (the gold is human)",
            "judge": _detection([it.judge for it in human_ref if it.judge is not None]),
            "label_consensus": _detection([it.consensus for it in human_ref]),
            "annotators": {
                a: _detection([it.labels[a] for it in human_ref if a in it.labels])
                for a in annotators
            },
        },
    }
    position = position_stats([it.result for it in items])
    position["label_flip_rate"] = agreement["flip"]["rate"]
    passed, pass_reasons, fail_reasons = decide(
        kappa_w,
        len(scored),
        len(items) - len(scored),
        min_labels_seen=min((len(it.labels) for it in items), default=0),
        alpha=alpha,
        non_human_refs=sum(
            not (it.row.reference_ref or "").startswith(HUMAN_REF_PREFIX) for it in items
        ),
    )
    return {
        "pass": passed,
        "pass_reasons": pass_reasons,
        "fail_reasons": fail_reasons,
        "n_pairs": len(scored),
        "n_missing": len(items) - len(scored),
        "label_agreement": agreement,
        "judge_vs_labels": judge_vs_labels,
        "position": position,
        "bootstrap": {"resamples": resamples, "seed": seed or "calibrate", "unit": "item"},
    }


# --- verdicts ----------------------------------------------------------------------------------


def judge_items(row: PairRow) -> dict[Order, JudgeItem] | None:
    """Both orders of a pair, rebuilt exactly as ``select_l2`` renders them; ``None`` for
    whitespace-identical replies (no call: an ``identical`` tie)."""
    pair = select_l2.Pair(row.item_id, row.context, row.candidate, row.reference)
    if pair.identical:
        return None
    out: dict[Order, JudgeItem] = {}
    v = row.judge_prompt_version
    for order in ("ab", "ba"):
        a, b = (row.candidate, row.reference) if order == "ab" else (row.reference, row.candidate)
        cid = select_l2.custom_id(row.item_id, row.candidate, row.reference, order, v)
        out[order] = JudgeItem(cid, select_l2.build_user_text(row.context, a, b, version=v))
    return out


def _answer(v: Verdict | None) -> Answer:
    if v is None:
        return Answer(reason="not_stored")
    if v.payload is None:
        return Answer(reason=(v.reason or "no_verdict").split(":", 1)[0], retryable=v.retryable)
    try:
        return Answer(winner=select_l2.PairwiseVerdict.model_validate(v.payload).winner)
    except ValidationError:
        return Answer(reason="bad_verdict")


@dataclass(frozen=True)
class Read:
    results: dict[str, PairResult]
    backends: Counter[str]
    """Backends of the verdicts that answered (one count per order)."""
    missing: Counter[str]
    """Unanswered orders by reason (``not_stored``, ``untraced``, a stored failure's reason,
    ``bad_verdict``)."""


def read_verdicts(rows: Sequence[PairRow], store: gate_l2.GateJudgeStore | None) -> Read:
    """Look every order up in ``store`` (never a call). A verdict of another backend than the
    gate judge's is refused: it would calibrate another judge. A verdict that ``traced.json``
    does not vouch for is missing (``untraced``)."""
    results: dict[str, PairResult] = {}
    backends: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    for row in rows:
        items = judge_items(row)
        len_diff = len(row.candidate) - len(row.reference)
        if items is None:
            results[row.pair_id] = PairResult(
                row.item_id, Answer(), Answer(), identical=True, len_diff=len_diff
            )
            continue
        answers: dict[str, Answer] = {}
        for order, item in items.items():
            v = store.get(item) if store is not None else None
            ans = _answer(v)
            if store is not None and v is None:
                if store.foreign_backend(item):
                    raise Refused(
                        f"judge store {store.root} holds a verdict of another backend "
                        f"({item.custom_id}); the gate judge runs on {store.backend}"
                    )
                if store.stored_untraced(item):
                    ans = Answer(reason=UNTRACED)
            answers[order] = ans
            if ans.winner is not None and v is not None:
                backends[v.backend] += 1
            else:
                missing[ans.reason or "unknown"] += 1
        results[row.pair_id] = PairResult(
            row.item_id, answers["ab"], answers["ba"], len_diff=len_diff
        )
    return Read(results, backends, missing)


def store_dir(runs_dir: Path, spec: JudgeSpec) -> Path:
    """The calibration's judge store: never the gate's, ``eval-select``'s or the data scorer's."""
    return runs_dir / DIR / ("judge-" + spec.digest())


def _partitions(rows: Sequence[PairRow]) -> list[tuple[int, list[select_l2.Pair]]]:
    """Distinct pairs grouped so each group has unique item ids and one prompt version
    (``select_l2.judge_pairs`` needs both)."""
    seen: set[tuple[Any, ...]] = set()
    groups: dict[tuple[int, int], list[select_l2.Pair]] = {}
    occurrence: Counter[tuple[int, str]] = Counter()
    for row in rows:
        key = (row.judge_prompt_version, row.item_id, row.candidate, row.reference)
        if key in seen:
            continue
        seen.add(key)
        v = row.judge_prompt_version
        k = occurrence[(v, row.item_id)]
        occurrence[(v, row.item_id)] += 1
        groups.setdefault((v, k), []).append(
            select_l2.Pair(row.item_id, row.context, row.candidate, row.reference)
        )
    return [(v, pairs) for (v, _), pairs in sorted(groups.items())]


@dataclass
class CallUsage:
    allowed: int
    needed: int = 0
    items_judged: int = 0
    calls: int = 0
    retryable: int = 0
    stopped_at_ceiling: int = 0
    verdicts_seen: int = 0
    traced: int = 0

    def doc(self) -> dict[str, int]:
        return dict(vars(self))


def call_judge(
    rows: Sequence[PairRow],
    scorer: Scorer,
    ledger: select_l2.CallLedger,
    key: str,
    allowed: int,
    observer: JudgeObserver,
    needed: int,
    log: Log,
) -> CallUsage:
    """Judge the orders the store lacks, at most ``allowed`` real calls this run (the ledger
    ceiling is the calls made before plus ``allowed``). Each call goes through
    ``select_l2.judge_pairs`` (store first, chunked reservation, traced)."""
    usage = CallUsage(allowed, needed)
    with ledger.hold():
        ceiling = ledger.made(key) + allowed
    for version, pairs in _partitions(rows):
        if observer.sink is None:
            break  # tracing lost: ask nothing more, the rest stays missing
        try:
            got = select_l2.judge_pairs(
                pairs, scorer, ledger, key, observer=observer,
                item_budget=2 * len(pairs), ceiling=ceiling, prompt_version=version,
            )  # fmt: skip
        except select_l2.CapExceeded as exc:
            log(f"calibrate: judge calls stopped at the ceiling: {exc}")
            usage.stopped_at_ceiling += sum(2 for p in pairs if not p.identical)
            continue
        usage.items_judged += got.items_judged
        usage.calls += got.calls
        usage.stopped_at_ceiling += got.stopped_at_ceiling
        usage.retryable += sum(
            int(a.retryable) for r in got.results for a in (r.ab, r.ba) if a.winner is None
        )
    usage.verdicts_seen, usage.traced = observer.calls, observer.traces
    return usage


# --- run ---------------------------------------------------------------------------------------


class CalibrateTracker(Protocol):
    def check_server(self, timeout_s: int = 10) -> None: ...
    def experiment_id(self) -> str: ...
    def create_child_run(
        self, name: str, parent_run_id: str | None = None, tags: Mapping[str, str] | None = None
    ) -> str: ...
    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None: ...
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_metrics(self, run_id: str, metrics: Mapping[str, float], step: int = 0) -> None: ...
    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None: ...
    def log_text(self, run_id: str, text: str, artifact_file: str) -> None: ...
    def finish_run(self, run_id: str, ok: bool = True) -> None: ...


TraceBackend = Callable[[str], Any]
"""``run_id -> context manager yielding a TraceSink`` (``train.generate.real_backend``)."""


@dataclass(frozen=True)
class CalibrateOptions:
    labels: Path
    store: Path | None = None
    """Judge store to read (read-only), e.g. the gate's store of the same judge spec. Default:
    the calibration store."""
    allow_judge_calls: int = 0
    """Real judge calls this run may make for missing verdicts (calibration store only). 0: no
    call, missing verdicts are reported."""
    out_dir: Path | None = None


@contextmanager
def _top_level() -> Iterator[None]:
    """The calibration run is top-level even inside a job that sets ``CXV_PARENT_RUN_ID``."""
    old = os.environ.pop(PARENT_RUN_ENV, None)
    try:
        yield
    finally:
        if old is not None:
            os.environ[PARENT_RUN_ENV] = old


def _version_tag(rows: Sequence[PairRow]) -> tuple[str, dict[str, int]]:
    counts = Counter(str(r.judge_prompt_version) for r in rows)
    tag = next(iter(counts)) if len(counts) == 1 else "mixed"
    return tag, dict(sorted(counts.items()))


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _ci(ci: Sequence[float] | None) -> str:
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"


def _counts(d: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items())


def summary_md(report: Mapping[str, Any]) -> str:
    h, jv = report["label_agreement"], report["judge_vs_labels"]
    pos, j, lab = report["position"], report["judge"], report["labels"]
    who = {HUMAN: "human", AI: "AI"}.get(lab["kind"], "human and AI")
    lines = [
        f"# Judge calibration: pairwise human-likeness ({'PASS' if report['pass'] else 'FAIL'})",
        "",
        f"- Labels: `{lab['file']}` sha256 `{lab['sha256'][:16]}`, {lab['pairwise_rows']} "
        f"pairwise rows ({lab['repeat_rows']} repeats), {lab['score_rows']} score rows "
        f"(deferred). Pairs left out because a labeller gave no answer: {lab['excluded_rows']} "
        f"({_counts(lab['excluded_by_reason']) or 'none'}).",
        f"- **Label source: {_counts(lab['sources'])}.**"
        + (f" Read this as: {lab['meaning']}." if lab["meaning"] else ""),
        f"- Judge: backend **{j['backend']}** ({_counts(j['backends']) or 'no verdicts'}), "
        f"model `{j['model']}`, HL system sha256 `{j['hl_system_sha256'][:16]}`, prompt version "
        f"{j['prompt_version']}. Store `{j['store']}`.",
        f"- Pairs scored {report['n_pairs']}, missing {report['n_missing']} "
        f"({_counts(report['missing_by_reason']) or 'none'}).",
        f"- Status: {report['status']}.",
        f"- Pass reasons: {'; '.join(report['pass_reasons']) or 'none'}.",
        f"- Fail reasons: {'; '.join(report['fail_reasons']) or 'none'}.",
        "",
        f"## Agreement between annotators ({who} labels)",
        "",
        f"- Krippendorff's alpha (interval) {_fmt(h['alpha'])} {_ci(h['alpha_ci95'])}; mean "
        f"pairwise kappa_w {_fmt(h['mean_pairwise_kappa_w'])}; annotators "
        f"{', '.join(h['annotators'])}.",
        f"- Annotator flip rate on swapped repeats: {_fmt(h['flip']['rate'])} "
        f"({h['flip']['flips']}/{h['flip']['n']}).",
    ]
    if h["note"]:
        lines.append(f"- **Ceiling-limited:** {h['note']}.")
    wr = jv["win_rate"]
    lines += [
        "",
        f"## Judge-{'human' if lab['kind'] == HUMAN else 'label'} agreement ({who} labels)",
        "",
        f"- **kappa_w (linear) {_fmt(jv['kappa_w'])}** {_ci(jv['kappa_w_ci95'])}, threshold "
        f"{KAPPA_MIN} (point estimate, inclusive): "
        f"**{'met' if passes(jv['kappa_w']) else 'not met'}**.",
        f"- Unweighted kappa {_fmt(jv['kappa_unweighted'])}; decisive-only kappa "
        f"{_fmt(jv['kappa_decisive'])} (n {jv['n_decisive']}); raw agreement "
        f"{_fmt(jv['raw_agreement'])}; per-order kappa_w {_fmt(jv['per_order']['kappa_w'])} "
        f"(n {jv['per_order']['n']}).",
        f"- Judge as one more rater: mean kappa_w judge-annotator "
        f"{_fmt(jv['judge_as_rater']['mean_kappa_w_judge_label'])} vs annotator-annotator "
        f"{_fmt(jv['judge_as_rater']['mean_kappa_w_between_annotators'])}.",
        f"- Win rate: judge {_fmt(wr['judge'])}, labels {_fmt(wr['labels'])}, bias "
        f"{_fmt(wr['bias'])} {_ci(wr['bias_ci95'])}.",
        "",
        "| judge \\ labels | ref | tie | cand |",
        "|---|---|---|---|",
    ]
    for name, row in zip(FRAME_NAMES, jv["confusion"]["matrix"], strict=True):
        lines.append(f"| {name} | " + " | ".join(str(c) for c in row) + " |")
    lines += [
        "",
        "## Position bias (labelled pairs)",
        "",
        f"- Flip rate {_fmt(pos['flip_rate'])} (hard {_fmt(pos['hard_flip_rate'])}) vs annotators "
        f"{_fmt(pos['label_flip_rate'])}; A-share {_fmt(pos['a_share'])}; both-A / both-B "
        f"{pos['both_a']} / {pos['both_b']}, sign test p {_fmt(pos['sign_test_p'], 4)}.",
        f"- Warnings: {'; '.join(pos['warnings']) or 'none'}. Reported, never failed: the "
        "both-orders rule is order-symmetric.",
        "",
        f"Score calibration (correctness, policy): {report['score']['status']}.",
        "",
    ]
    for note in report.get("notes", []):
        lines.append(f"- {note}")
    return "\n".join(lines).rstrip() + "\n"


def metrics_of(report: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {
        "calibrate.pass": float(bool(report["pass"])),
        "calibrate.n_pairs": float(report["n_pairs"]),
        "calibrate.n_missing": float(report["n_missing"]),
        "calibrate.n_untraced": float(report["n_untraced"]),
        "calibrate.labels.excluded_rows": float(report["labels"]["excluded_rows"]),
    }
    h, jv, pos = report["label_agreement"], report["judge_vs_labels"], report["position"]
    flat = {
        "calibrate.kappa_w": jv["kappa_w"],
        "calibrate.kappa_unweighted": jv["kappa_unweighted"],
        "calibrate.kappa_decisive": jv["kappa_decisive"],
        "calibrate.raw_agreement": jv["raw_agreement"],
        "calibrate.per_order_kappa_w": jv["per_order"]["kappa_w"],
        "calibrate.judge_win_rate": jv["win_rate"]["judge"],
        "calibrate.label_win_rate": jv["win_rate"]["labels"],
        "calibrate.win_rate_bias": jv["win_rate"]["bias"],
        "calibrate.labels.alpha": h["alpha"],
        "calibrate.labels.mean_pairwise_kappa_w": h["mean_pairwise_kappa_w"],
        "calibrate.labels.flip_rate": h["flip"]["rate"],
        "calibrate.position.flip_rate": pos["flip_rate"],
        "calibrate.position.hard_flip_rate": pos["hard_flip_rate"],
        "calibrate.position.a_share": pos["a_share"],
        "calibrate.position.both_a": pos["both_a"],
        "calibrate.position.both_b": pos["both_b"],
        "calibrate.position.sign_test_p": pos["sign_test_p"],
    }
    for key, ci in (
        ("calibrate.kappa_w", jv["kappa_w_ci95"]),
        ("calibrate.win_rate_bias", jv["win_rate"]["bias_ci95"]),
        ("calibrate.labels.alpha", h["alpha_ci95"]),
    ):
        if ci:
            flat[key + "_ci_lo"], flat[key + "_ci_hi"] = ci
    out.update({k: float(v) for k, v in flat.items() if v is not None})
    out["calibrate.position.warning"] = float(bool(pos["warnings"]))
    for key, value in (report.get("usage") or {}).items():
        out[f"calibrate.usage.{key}"] = float(value)
    return out


@dataclass(frozen=True)
class _Deps:
    """The two ``RunDeps`` fields the default judge and trace backend read."""

    settings: Settings
    tracker: CalibrateTracker


def _default_backend(settings: Settings, tracker: CalibrateTracker) -> TraceBackend:
    from cx_voice.train.generate import real_backend

    return real_backend(_Deps(settings, tracker))  # type: ignore[arg-type]


def run_calibrate(
    settings: Settings,
    opts: CalibrateOptions,
    log: Log,
    *,
    repo: Path,
    tracker: CalibrateTracker | None = None,
    scorer_factory: gate_l2.ScorerFactory | None = None,
    trace_backend: TraceBackend | None = None,
    resamples: int = RESAMPLES,
) -> Result:
    """Exit 0 report written (pass or not), 1 error, incomplete or paused, 3 refused. ``repo``
    holds ``configs/gates/thresholds.yaml``, which names the judge."""
    try:
        judge = gate_judge(settings, repo)
        return _run(settings, opts, log, judge, tracker, scorer_factory, trace_backend, resamples)
    except JudgeLimitReached as exc:
        return EXIT_ERROR, {**select_l2.paused(exc), "pass": None}
    except (Refused, JudgeAuthError, TrackingServerError) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (TrackingError, JudgeError, OSError, ValueError, RuntimeError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _open_store(
    opts: CalibrateOptions, settings: Settings, spec: JudgeSpec, backend: str
) -> tuple[Path, gate_l2.GateJudgeStore | None]:
    own = store_dir(settings.cxv_runs_dir, spec)
    path = opts.store if opts.store is not None else own
    calls = opts.allow_judge_calls > 0
    if calls and path.resolve() != own.resolve():
        raise Refused(
            f"new judge calls go only to the calibration store ({own}); drop --store, or use "
            "--allow-judge-calls 0 to read this store"
        )
    if not calls and not path.is_dir():
        if opts.store is not None:
            raise Refused(f"judge store {path} does not exist")
        return path, None
    try:
        return path, gate_l2.GateJudgeStore(path, spec, backend, read_only=not calls)
    except JudgeError as exc:
        raise Refused(f"judge store {path}: {exc}") from None


def _run(
    settings: Settings,
    opts: CalibrateOptions,
    log: Log,
    judge: JudgeConfig,
    tracker: CalibrateTracker | None,
    scorer_factory: gate_l2.ScorerFactory | None,
    trace_backend: TraceBackend | None,
    resamples: int,
) -> Result:
    if opts.allow_judge_calls < 0:
        raise Refused("--allow-judge-calls must be >= 0")
    labels = load_labels(opts.labels)
    check_independent(labels, judge.model)
    spec = select_l2.build_spec(judge)
    hl_sha = select_l2.system_sha256(spec.system)
    store_path, store = _open_store(opts, settings, spec, judge.backend)
    primary = labels.primary
    if tracker is None:
        from cx_voice.common.tracking import Tracker

        tracker = Tracker(settings)
    tracker.check_server()
    backend = trace_backend or _default_backend(settings, tracker)
    if store is not None:
        items = [it for row in primary for it in (judge_items(row) or {}).values()]
        store.recover_traces(items, backend, log)
    first = read_verdicts(primary, store)
    needed = sum(first.missing.values())
    log(
        f"calibrate: {len(primary)} pairs, {sum(first.backends.values())} stored verdicts, "
        f"{needed} missing in {store_path}" + (" (store absent)" if store is None else "")
    )
    sha8 = labels.sha256[:8]
    version_tag, versions = _version_tag(primary)
    tags = {
        **context_tags(),
        "cxv.kind": "eval",
        "cxv.eval": "calibrate",
        "cxv.calibrate.scope": "pairwise",
        "cxv.calibrate.pass": "false",  # true only once a finished report passes
        "cxv.calibrate.complete": "false",
        "cxv.labels_sha256": labels.sha256,
        "cxv.calibrate.label_kind": labels.kind,
        "cxv.calibrate.label_source": labels.source_tag,
        "cxv.judge.model": spec.model,
        "cxv.judge.hl_system_sha256": hl_sha,
        "cxv.judge.prompt_version": version_tag,
    }
    tags.setdefault("cxv.task", TASK)
    tracker.experiment_id()
    with _top_level():
        run_id = tracker.create_child_run(f"calibrate-{sha8}", None, tags)
    try:
        return _finish(
            settings, opts, log, judge, tracker, run_id, labels, spec, hl_sha, store_path,
            store, first, needed, scorer_factory, backend, resamples, versions, version_tag,
        )  # fmt: skip
    except BaseException:
        with suppress(Exception):  # never mask the original error
            tracker.set_tags(
                run_id,
                {
                    "cxv.calibrate.pass": "false",
                    "cxv.calibrate.complete": "false",
                    "cxv.failure": "error",
                },
            )
            tracker.finish_run(run_id, ok=False)
        raise


def _finish(
    settings: Settings,
    opts: CalibrateOptions,
    log: Log,
    judge: JudgeConfig,
    tracker: CalibrateTracker,
    run_id: str,
    labels: Labels,
    spec: JudgeSpec,
    hl_sha: str,
    store_path: Path,
    store: gate_l2.GateJudgeStore | None,
    first: Read,
    needed: int,
    scorer_factory: gate_l2.ScorerFactory | None,
    backend: TraceBackend,
    resamples: int,
    versions: Mapping[str, int],
    version_tag: str,
) -> Result:
    primary = labels.primary
    tracker.log_params(
        run_id,
        {
            "labels_file": labels.path.name,
            "labels_sha256": labels.sha256,
            "judge_store": str(store_path),
            "judge_spec_digest": spec.digest(),
            "judge_backend": judge.backend,
            "label_source": labels.source_tag,
            "allow_judge_calls": str(opts.allow_judge_calls),
            "bootstrap_resamples": str(resamples),
        },
    )
    read, usage = first, None
    if needed and opts.allow_judge_calls > 0:
        assert store is not None  # opened writable for calls
        factory = scorer_factory or gate_l2.default_scorer(
            _Deps(settings, tracker),  # type: ignore[arg-type]
            judge,
        )
        log(f"calibrate: up to {opts.allow_judge_calls} judge calls for {needed} missing orders")
        with backend(run_id) as raw:
            sink = gate_l2.RecordingSink(raw, run_id)
            store.confirmed = sink.ids
            observer = JudgeObserver(
                model=spec.model, backend=judge.backend, rubric_sha=hl_sha, sample=1.0,
                sink=sink, prefix="calibrate.judge",
            )  # fmt: skip
            try:
                usage = call_judge(
                    primary, factory(spec, store),
                    select_l2.CallLedger(settings.cxv_runs_dir, DIR),
                    LEDGER_PREFIX + labels.sha256[:16], opts.allow_judge_calls, observer, needed,
                    log,
                )  # fmt: skip
            finally:
                store.save_pending(sink)
                sink.confirm()
                store.save_traced(sink.ids)
        # Re-read from disk: what the next run will find.
        read = read_verdicts(
            primary, gate_l2.GateJudgeStore(store_path, spec, judge.backend, read_only=True)
        )
    elif needed:
        log(
            f"calibrate: {needed} judge orders missing and not judged (--allow-judge-calls "
            f"{needed + select_l2.worst_calls(judge.backend) - 1} judges them)"
        )
    seed = f"calibrate|{labels.sha256}"
    stats = analyse(labels, read.results, seed=seed, resamples=resamples)
    lost = usage.verdicts_seen - usage.traced if usage else 0
    untraced = read.missing[UNTRACED]
    problems: list[str] = []
    if untraced:
        problems.append(f"{untraced} stored verdicts have no record of a trace in MLflow")
    if lost:
        problems.append(f"{lost} judge calls could not send a trace")
    if usage and usage.retryable:
        problems.append(f"{usage.retryable} retryable failures")
    if usage and usage.stopped_at_ceiling:
        problems.append(f"{usage.stopped_at_ceiling} orders stopped at the call ceiling")
    complete = not problems
    passed = bool(stats["pass"]) and complete
    pass_reasons = list(stats["pass_reasons"])
    fail_reasons = list(stats["fail_reasons"])
    if complete:
        pass_reasons.append(
            "run complete (every stored verdict used has a record that MLflow holds its trace, no "
            "retryable failure, no ceiling stop)"
        )
    else:
        fail_reasons.append("run incomplete: " + "; ".join(problems))
    notes: list[str] = []
    backends = dict(sorted(read.backends.items()))
    if labels.kind != HUMAN:
        notes.append(f"label source {labels.source_tag}: {AI_MEANING}")
    if store is None:
        notes.append(f"judge store {store_path} does not exist: every verdict is missing")
    if untraced:
        notes.append(
            f"{untraced} verdicts in {store_path} have no matching entry in its "
            f"{gate_l2.TRACED_FILE}, so it is not known whether MLflow holds their traces: they "
            "count as missing. Judge them again in the calibration store with --allow-judge-calls"
            + (" and without --store" if opts.store is not None else "")
        )
    report: dict[str, Any] = {
        "format": FORMAT,
        "task": TASK,
        "status": "finished" if complete else "incomplete",
        "pass": passed,
        "pass_reasons": pass_reasons,
        "fail_reasons": fail_reasons,
        "rule": {
            "kappa_w_min": KAPPA_MIN,
            "min_pairs": MIN_CALIBRATION_PAIRS,
            "n_missing_max": 0,
            "min_labels_per_pair": MIN_LABELS_PER_PAIR,
            "label_alpha_defined": True,
            "reference_ref_prefix": HUMAN_REF_PREFIX,
            "complete": True,
        },
        "mlflow_run_id": run_id,
        "labels": {
            "file": labels.path.name,
            "sha256": labels.sha256,
            "kind": labels.kind,
            "sources": labels.sources,
            "meaning": None if labels.kind == HUMAN else AI_MEANING,
            "pairwise_rows": len(labels.pairs),
            "primary_rows": len(primary),
            "repeat_rows": len(labels.repeats),
            "score_rows": len(labels.scores),
            "excluded_rows": len(labels.excluded),
            "excluded_by_reason": dict(sorted(Counter(x.reason for x in labels.excluded).items())),
        },
        "judge": {
            "backend": judge.backend if backends else "none",
            "backends": backends,
            "model": spec.model,
            "hl_system_sha256": hl_sha,
            "prompt_version": version_tag,
            "prompt_versions": dict(versions),
            "spec_digest": spec.digest(),
            "store": str(store_path),
        },
        **{k: stats[k] for k in ("n_pairs", "n_missing")},
        "n_untraced": untraced,
        "missing_by_reason": dict(sorted(read.missing.items())),
        "missing_pairs": sorted(pid for pid, r in read.results.items() if r.failed),
        "label_agreement": stats["label_agreement"],
        "judge_vs_labels": stats["judge_vs_labels"],
        "position": stats["position"],
        "bootstrap": stats["bootstrap"],
        "usage": usage.doc() if usage else None,
        "score": {
            "status": "deferred",
            "rows": len(labels.scores),
            "reason": "score calibration (correctness, policy) is not built",
        },
        "notes": notes,
    }
    md = summary_md(report)
    out_dir = opts.out_dir or settings.cxv_runs_dir / DIR / f"calibrate-{labels.sha256[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    tracker.log_metrics(run_id, metrics_of(report))
    tracker.log_dict(run_id, report, "calibrate/report.json")
    tracker.log_text(run_id, md, "calibrate/summary.md")
    tracker.set_tags(
        run_id,
        {
            "cxv.calibrate.pass": "true" if passed else "false",
            "cxv.calibrate.complete": "true" if complete else "false",
            "cxv.judge.backend": report["judge"]["backend"],
            "cxv.calibrate.position_warning": "; ".join(stats["position"]["warnings"]) or "none",
            "cxv.failure": "none" if complete else "incomplete",
        },
    )
    tracker.finish_run(run_id, ok=complete)
    for w in stats["position"]["warnings"]:
        log(f"warning: position bias: {w}")
    result = {
        "status": report["status"],
        "pass": passed,
        "kappa_w": stats["judge_vs_labels"]["kappa_w"],
        "n_pairs": stats["n_pairs"],
        "n_missing": stats["n_missing"],
        "n_untraced": untraced,
        "judge_backend": report["judge"]["backend"],
        "label_source": labels.source_tag,
        "mlflow_run_id": run_id,
        "report": str(out_dir / "report.json"),
        "summary": str(out_dir / "summary.md"),
    }
    return (EXIT_OK if complete else EXIT_ERROR), result


__all__ = [
    "ALPHA_CEILING",
    "FORMAT",
    "KAPPA_MIN",
    "MIN_CALIBRATION_PAIRS",
    "MIN_LABELS_PER_PAIR",
    "CalibrateOptions",
    "ExcludedRow",
    "LabelError",
    "Labels",
    "PairLabel",
    "PairRow",
    "ScoreLabel",
    "ScoreRow",
    "ai_source",
    "alpha_from_coincidence",
    "analyse",
    "cohen_kappa",
    "consensus",
    "decide",
    "label_value",
    "item_bootstrap",
    "judge_items",
    "judge_order_value",
    "judge_outcome",
    "kappa_from_table",
    "krippendorff_alpha",
    "load_labels",
    "passes",
    "position_stats",
    "read_verdicts",
    "run_calibrate",
    "store_dir",
    "summary_md",
]

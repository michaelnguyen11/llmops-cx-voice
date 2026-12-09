"""Scoring-budget sample of voice conversations (task 1.7, FR-D5; ADR-017).

Pipeline: load -> clean -> redact -> demacro -> **sample** -> score -> format. Runs only when
``score.max_turns`` is set; without it every conversation passes through unchanged.

The budget counts the agent turns the scorer would be sent (``score.eligible_turns``: voice
agent turns with text, not a macro, after a customer turn), across all ``voice`` sources:

1. Sources with ``sample: false`` are kept whole and their turns count first. If they alone are
   over ``max_turns`` the build fails (:class:`BudgetError`): the budget is never exceeded
   silently, and a ``sample: true`` source is never silently emptied.
2. The rest of the budget is split across ``sample: true`` sources in proportion to their
   ``weight`` (water-filling: a source that has fewer turns than its share is taken whole and
   the leftover is split again among the others; shares are floored to whole turns).
3. Inside a source, units are ranked by ``sha256("<split.seed>:score-sample:<split key>")``
   (ties by the key) and taken in that order while the running total stays within the share;
   the first unit that does not fit ends the sample. A unit is a whole conversation, or all
   conversations sharing ``meta.dialogue_key`` (``format.split_key``), so the training context
   stays intact and a sample never cuts a dialogue. Each source ends under its share by less
   than one unit.

Properties: deterministic across runs and machines; independent of input and source order; the
salt makes the sample independent of the train/dev/eval split hash (``format.split_of``), so the
split fractions hold inside the sample; a larger budget gives a superset (shares only grow and
the ranking is fixed), so verdicts in the resumable judge store are reused. Conversations left
out are removed here and reach no output file: SFT, OPSD and eval are all built from the sample.
``base`` and ``negative`` sources are never scored and pass through.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from cx_voice.common.config import DataConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data.format import split_key
from cx_voice.data.score import eligible_turns

SALT = "score-sample"
RULE = "whole sources first; rest by weight (water-filling); hash-ranked whole conversations"


class BudgetError(ValueError):
    """The ``sample: false`` voice sources alone need more turns than ``score.max_turns``."""


@dataclass
class SourceSample:
    """One voice source: what was available and what the sample keeps."""

    mode: Literal["whole", "sampled"]
    weight: float
    conversations_available: int = 0
    conversations_sampled: int = 0
    turns_eligible: int = 0
    """Agent turns the scorer would be sent for the whole source."""
    turns_quota: int | None = None
    """Share of the budget (``sampled`` sources only)."""
    turns_to_score: int = 0
    """Eligible turns in the kept conversations (before ``--score-limit``)."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "weight": self.weight,
            "conversations_available": self.conversations_available,
            "conversations_sampled": self.conversations_sampled,
            "turns_eligible": self.turns_eligible,
            "turns_quota": self.turns_quota,
            "turns_to_score": self.turns_to_score,
        }


@dataclass
class SampleReport:
    """Budget, per-source counts and totals; goes to the manifest and MLflow metrics."""

    max_turns: int = 0
    seed: int = 0
    whole_turns: int = 0
    by_source: dict[str, SourceSample] = field(default_factory=dict)

    @property
    def turns_to_score(self) -> int:
        return sum(s.turns_to_score for s in self.by_source.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_turns": self.max_turns,
            "seed": self.seed,
            "rule": RULE,
            "whole_turns": self.whole_turns,
            "turns_to_score": self.turns_to_score,
            "by_source": {k: v.as_dict() for k, v in sorted(self.by_source.items())},
        }

    def as_metrics(self) -> dict[str, float]:
        """Flat ``sample.*`` metrics for MLflow."""
        out: dict[str, float] = {
            "sample.max_turns": self.max_turns,
            "sample.whole_turns": self.whole_turns,
            "sample.turns_to_score": self.turns_to_score,
        }
        for name, s in sorted(self.by_source.items()):
            out[f"sample.{name}.conversations_available"] = s.conversations_available
            out[f"sample.{name}.conversations_sampled"] = s.conversations_sampled
            out[f"sample.{name}.turns_eligible"] = s.turns_eligible
            out[f"sample.{name}.turns_to_score"] = s.turns_to_score
            if s.turns_quota is not None:
                out[f"sample.{name}.turns_quota"] = s.turns_quota
        return out


def rank(seed: int, key: str) -> bytes:
    """Sample rank of a unit (lower first). Salted apart from the split hash."""
    return hashlib.sha256(f"{seed}:{SALT}:{key}".encode()).digest()


def allocate(turns: Mapping[str, int], weights: Mapping[str, float], budget: int) -> dict[str, int]:
    """Split ``budget`` turns across sources by weight, never more than a source has.

    Water-filling: a source whose share covers all its turns gets them all, and the leftover is
    split again among the rest; the final shares are floored. The result never sums above
    ``budget`` and does not depend on the order of the mappings. Weight 0 gets nothing.
    """
    quota = {k: 0 for k in turns}
    left = max(budget, 0)
    open_ = sorted(k for k in turns if weights[k] > 0 and turns[k] > 0)
    while open_:
        total_w = math.fsum(weights[k] for k in open_)
        full = [k for k in open_ if turns[k] <= left * weights[k] / total_w]
        if not full:
            for k in open_:
                quota[k] = math.floor(left * weights[k] / total_w)
            break
        for k in full:
            quota[k] = turns[k]
            left -= turns[k]
        open_ = [k for k in open_ if k not in full]
    return quota


def _take(units: Mapping[str, int], quota: int, seed: int) -> set[str]:
    """Units in rank order while the running total of turns stays within ``quota``."""
    chosen: set[str] = set()
    used = 0
    for key, n in sorted(units.items(), key=lambda kv: (rank(seed, kv[0]), kv[0])):
        if used + n > quota:
            break
        chosen.add(key)
        used += n
    return chosen


def sample_for_scoring(
    convs: Sequence[Conversation], cfg: DataConfig, report: SampleReport | None = None
) -> list[Conversation]:
    """Keep whole voice sources and a budget-sized sample of the others (module docstring).

    Input order is kept. Without ``score.max_turns`` the input is returned unchanged.
    Raises :class:`BudgetError` when the whole sources alone exceed the budget.
    """
    budget = cfg.score.max_turns
    if budget is None:
        return list(convs)
    seed = cfg.split.seed
    rep = report if report is not None else SampleReport()
    rep.max_turns, rep.seed = budget, seed
    voice = {name: src for name, src in cfg.sources.items() if src.role == "voice"}
    units: dict[str, dict[str, int]] = {name: {} for name in voice}
    n_convs: Counter[str] = Counter()
    keys: list[str | None] = []
    for c in convs:
        if c.source not in voice:
            keys.append(None)
            continue
        key = split_key(c)
        keys.append(key)
        per = units[c.source]
        per[key] = per.get(key, 0) + len(eligible_turns(c)[0])
        n_convs[c.source] += 1
    turns = {name: sum(u.values()) for name, u in units.items()}
    whole = sorted(name for name, src in voice.items() if not src.sample)
    sampled = sorted(name for name, src in voice.items() if src.sample)
    rep.whole_turns = sum(turns[name] for name in whole)
    if rep.whole_turns > budget:
        detail = ", ".join(f"{name} {turns[name]}" for name in whole)
        raise BudgetError(
            f"score.max_turns is {budget} but the voice sources kept whole need "
            f"{rep.whole_turns} turns ({detail}); raise score.max_turns or set sample: true "
            "on one of them"
        )
    quotas = allocate(
        {name: turns[name] for name in sampled},
        {name: voice[name].weight for name in sampled},
        budget - rep.whole_turns,
    )
    keep = {name: _take(units[name], quotas[name], seed) for name in sampled}
    out: list[Conversation] = []
    kept: Counter[str] = Counter()
    for c, unit in zip(convs, keys, strict=True):
        if unit is not None and c.source in keep and unit not in keep[c.source]:
            continue
        out.append(c)
        kept[c.source] += 1
    for name in sorted(voice):
        is_sampled = name in keep
        rep.by_source[name] = SourceSample(
            mode="sampled" if is_sampled else "whole",
            weight=voice[name].weight,
            conversations_available=n_convs[name],
            conversations_sampled=kept[name],
            turns_eligible=turns[name],
            turns_quota=quotas[name] if is_sampled else None,
            turns_to_score=(sum(units[name][k] for k in keep[name]) if is_sampled else turns[name]),
        )
    return out

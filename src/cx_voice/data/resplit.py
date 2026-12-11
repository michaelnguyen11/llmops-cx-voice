"""Option C re-split of the grounded docs corpus (G.9, ADR-018 amendment 4).

``data.grounded.resplit`` moves a seeded share of whole conversations (per domain) out of train
into test and eval; conversations that were in the ``data.split`` test / eval are then unused (never
retrieved, labelled or built). The plan depends only on conversation metadata, so it is the same
before and after retrieval and labelling. A moved conversation keeps its ``conversation_id`` and
turn numbers, hence its label ``custom_id`` (``custom_id_for(conversation_id, turn)``) and prompt:
its labels are looked up in the label store, not requested again.

Host code: no swift, vllm, trl or anthropic imports.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from cx_voice.common.config import DataConfig, ResplitConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data.format import Split, split_key, split_of

TRAIN: Split = "train"
TEST: Split = "test"
EVAL: Split = "eval"
"""Typed split names (mypy checks them against :data:`~cx_voice.data.format.Split`; no order
dependence)."""


@dataclass
class ResplitPlan:
    """Split of each conversation id that differs from ``data.split``, and the unused ones."""

    assign: dict[str, Split] = field(default_factory=dict)
    """``conversation_id`` -> new split, for the moved conversations."""
    unused: set[str] = field(default_factory=set)
    """Conversations of the ``data.split`` test / eval splits (not used with a re-split)."""
    moved: Counter[tuple[str, str]] = field(default_factory=Counter)
    """Moved conversations by ``(domain, new split)``."""
    unused_by_split: Counter[str] = field(default_factory=Counter)

    def split_of(self, conv: Conversation, cfg: DataConfig) -> Split:
        return self.assign.get(conv.conversation_id) or split_of(conv, cfg.split)


def _domain(conv: Conversation) -> str:
    return str((conv.meta or {}).get("domain") or conv.intent or "unknown")


def _round_half_up(x: float) -> int:
    return int(x + 0.5)


def _order(seed: int, key: str) -> bytes:
    return hashlib.sha256(f"{seed}:resplit:{key}".encode()).digest()


def plan_resplit(convs: Sequence[Conversation], cfg: DataConfig) -> ResplitPlan:
    """The re-split plan (empty when ``data.grounded.resplit`` is not set)."""
    plan = ResplitPlan()
    rs: ResplitConfig | None = cfg.grounded.resplit if cfg.grounded else None
    if rs is None:
        return plan
    # a unit is every conversation of one ``split_key`` (``dialogue_key`` group): it moves whole,
    # also its conversations without an agent turn, and is counted under ONE domain
    units: dict[str, list[Conversation]] = defaultdict(list)
    for conv in convs:
        original = split_of(conv, cfg.split)
        if original != rs.from_:
            plan.unused.add(conv.conversation_id)
            plan.unused_by_split[original] += 1
        else:
            units[split_key(conv)].append(conv)
    by_domain: dict[str, list[str]] = defaultdict(list)
    for key, members in units.items():
        if any(t.role == "agent" for c in members for t in c.turns):
            by_domain[min(_domain(c) for c in members)].append(key)
    for domain, domain_keys in sorted(by_domain.items()):
        keys = sorted(domain_keys, key=lambda k: (_order(rs.seed, k), k))
        n_eval, n_test = _round_half_up(rs.eval * len(keys)), _round_half_up(rs.test * len(keys))
        for n, key in enumerate(keys):
            if n < n_eval:
                new = EVAL
            elif n < n_eval + n_test:
                new = TEST
            else:
                continue
            for conv in units[key]:
                plan.assign[conv.conversation_id] = new
                plan.moved[(domain, new)] += 1  # the unit's domain, not the member's
    return plan


__all__ = ["ResplitPlan", "plan_resplit"]

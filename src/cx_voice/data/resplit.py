"""Option C re-split of the grounded docs corpus (G.9, ADR-018 amendment 4).

``data.grounded.resplit`` moves a seeded share of whole conversations (per domain) out of train
into dev and eval; conversations that were in the corpus's own dev / eval are then unused (never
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
from typing import get_args

from cx_voice.common.config import DataConfig, ResplitConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data.format import Split, split_key, split_of

TRAIN, DEV, EVAL = get_args(Split)


@dataclass
class ResplitPlan:
    """Split of each conversation id that differs from ``data.split``, and the unused ones."""

    assign: dict[str, Split] = field(default_factory=dict)
    """``conversation_id`` -> new split, for the moved conversations."""
    unused: set[str] = field(default_factory=set)
    """Conversations of the corpus's own dev / eval splits (not used with a re-split)."""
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
    units: dict[str, dict[str, list[Conversation]]] = defaultdict(lambda: defaultdict(list))
    for conv in convs:
        original = split_of(conv, cfg.split)
        if original != rs.from_:
            plan.unused.add(conv.conversation_id)
            plan.unused_by_split[original] += 1
        elif any(t.role == "agent" for t in conv.turns):
            units[_domain(conv)][split_key(conv)].append(conv)
    for domain, by_key in sorted(units.items()):
        keys = sorted(by_key, key=lambda k: (_order(rs.seed, k), k))
        n_eval, n_dev = _round_half_up(rs.eval * len(keys)), _round_half_up(rs.dev * len(keys))
        for n, key in enumerate(keys):
            if n < n_eval:
                new = EVAL
            elif n < n_eval + n_dev:
                new = DEV
            else:
                continue
            for conv in by_key[key]:
                plan.assign[conv.conversation_id] = new
                plan.moved[(domain, new)] += 1
    return plan


__all__ = ["ResplitPlan", "plan_resplit"]

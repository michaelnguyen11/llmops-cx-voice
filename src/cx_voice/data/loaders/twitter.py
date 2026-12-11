"""Customer Support on Twitter (``TNE-AI/customer-support-on-twitter-conversation``).

Each row has a ``conversation`` string of ``Customer: ...`` / ``Support: ...`` lines.
Brand replies (``Support``) are agent turns, the rest customer turns. A line without a
speaker prefix continues the previous turn.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Turn, TurnRole
from cx_voice.data.loaders.base import build, hf_rows, lineage_meta, require_hf_id

_LINE = re.compile(r"^(Customer|Support):\s?(.*)$")
_ROLES: dict[str, TurnRole] = {"Customer": "customer", "Support": "agent"}


def fetch_rows(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
    return hf_rows(require_hf_id("twitter", cfg), revision=cfg.revision)


def parse_turns(text: str) -> list[Turn]:
    pairs: list[tuple[TurnRole, list[str]]] = []
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            pairs.append((_ROLES[m.group(1)], [m.group(2)]))
        elif pairs:
            pairs[-1][1].append(line)
    return [Turn(role=r, text="\n".join(p).strip()) for r, p in pairs]


def to_conversation(row: dict[str, Any], cfg: SourceConfig) -> Conversation | None:
    meta: dict[str, Any] = {"company": row.get("company"), **lineage_meta(row)}
    if row.get("summary"):
        meta["summary"] = row["summary"]
    return build(
        "twitter",
        str(row["conversation_id"]),
        cfg,
        parse_turns(row.get("conversation") or ""),
        meta=meta,
    )


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    for row in fetch_rows(cfg):
        conv = to_conversation(row, cfg)
        if conv is not None:
            yield conv

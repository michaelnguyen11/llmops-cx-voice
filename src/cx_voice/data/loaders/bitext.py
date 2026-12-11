"""Bitext customer-support dataset: instruction -> customer, response -> agent.

Bitext replies are templated, so the source has role ``negative`` (never a training target;
enforced later, here it is only tagged in ``meta.source_role``). Rows have no id, so the
original id is the row index in the stream.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data.loaders.base import build, hf_rows, lineage_meta, require_hf_id


def fetch_rows(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
    return hf_rows(require_hf_id("bitext", cfg), revision=cfg.revision)


def to_conversation(row: dict[str, Any], index: int, cfg: SourceConfig) -> Conversation | None:
    turns = [
        Turn(role="customer", text=row.get("instruction") or ""),
        Turn(role="agent", text=row.get("response") or ""),
    ]
    meta = {"category": row.get("category"), "flags": row.get("flags"), **lineage_meta(row)}
    return build("bitext", str(index), cfg, turns, intent=row.get("intent"), meta=meta)


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    for index, row in enumerate(fetch_rows(cfg)):
        conv = to_conversation(row, index, cfg)
        if conv is not None:
            yield conv

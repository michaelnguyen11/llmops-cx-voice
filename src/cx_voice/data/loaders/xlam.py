"""xLAM function calling 60k (gated on the Hub: accept the terms with the HF_TOKEN account).

``query`` is the customer turn. ``tools`` and ``answers`` (JSON strings in the source) are
parsed and kept in ``meta`` so task 1.6 can build OPSD base rows with ``tools``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data.loaders.base import build, drop, hf_rows, lineage_meta, require_hf_id


def fetch_rows(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
    return hf_rows(require_hf_id("xlam", cfg), revision=cfg.revision)


def _json_field(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def to_conversation(row: dict[str, Any], cfg: SourceConfig) -> Conversation | None:
    try:
        tools = _json_field(row["tools"])
        answers = _json_field(row["answers"])
    except json.JSONDecodeError:
        drop("xlam", "bad_json")
        return None
    return build(
        "xlam",
        str(row["id"]),
        cfg,
        [Turn(role="customer", text=row.get("query") or "")],
        meta={"tools": tools, "answers": answers, **lineage_meta(row)},
    )


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    for row in fetch_rows(cfg):
        conv = to_conversation(row, cfg)
        if conv is not None:
            yield conv

"""Ubuntu Dialogs Corpus, read from the CSV mirror ``rojagtap/ubuntu_dialogs_corpus``.

The canonical id ``ubuntu_dialogs_corpus`` is a loading script that current ``datasets`` no
longer runs, so the config names the mirror and lineage records the dataset actually read.
The mirror has columns ``Context``, ``Utterance`` and ``Label`` and no speaker or dialogue ids:

- ``Context`` is split on ``__eot__`` (turn) and ``__eou__`` (utterance inside a turn), then
  the final ``Utterance`` is appended as the last turn;
- a context starts at the start of the dialogue, so the opener is the ``customer`` (the person
  asking) and the two speakers alternate forwards; the other speaker is the helper (``agent``);
- only ``Label == 1`` rows (the true next utterance) are kept;
- the original id is ``<split>-<row index>``.

Rows are sliding windows over the same dialogue (the same first turn, different cut points), and
a window split across train and test would leak. So the loader collapses the windows: per
dialogue it keeps the longest row. The dialogue is keyed by a hash of its first context turn
(``meta.dialogue_key``). This takes two passes over the stream (the first keeps only keys and
lengths), about two minutes for the full train split. The key is also in ``meta`` so a split by
conversation can group on it. Rows dropped here are counted (``ubuntu.collapsed_window``,
``ubuntu.label_0``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Turn, TurnRole
from cx_voice.data.loaders.base import (
    build,
    drop,
    hf_revision,
    hf_rows,
    lineage_meta,
    require_hf_id,
)

SPLIT = "train"
_POSITIVE = {"1", "1.0", "True"}


def fetch_rows(cfg: SourceConfig, revision: str | None = None) -> Iterator[dict[str, Any]]:
    return hf_rows(require_hf_id("ubuntu", cfg), SPLIT, revision or cfg.revision)


def _flat(raw_turn: str) -> str:
    return " ".join(raw_turn.replace("__eou__", " ").split())


def dialogue_key(context: str, utterance: str = "") -> str | None:
    """Hash of the first two turns (all windows of a dialogue share it), or ``None``.

    The turns are the context turns followed by the final utterance, so a window with a
    one-turn context keys the same as the longer windows of its dialogue.
    """
    raw = [p for p in (*context.split("__eot__"), utterance) if _flat(p)]
    if not raw:
        return None
    first_two = "\x1f".join(_flat(p).lower() for p in raw[:2])
    return hashlib.sha1(first_two.encode()).hexdigest()[:16]  # noqa: S324 (not security)


def _join_utterances(raw_turn: str) -> str:
    return "\n".join(u.strip() for u in raw_turn.split("__eou__") if u.strip())


def parse_turns(context: str, utterance: str) -> list[Turn]:
    """Customer opens, speakers alternate. Roles come from the position before empties drop."""
    parts = context.split("__eot__")
    if not parts[-1].strip():  # the context ends with a trailing __eot__
        parts.pop()
    raw = [*parts, utterance]
    turns: list[Turn] = []
    for i, text in enumerate(raw):
        role: TurnRole = "customer" if i % 2 == 0 else "agent"
        joined = _join_utterances(text)
        if joined:
            turns.append(Turn(role=role, text=joined))
    return turns


def _is_positive(row: dict[str, Any]) -> bool:
    return str(row.get("Label", "1")) in _POSITIVE


def longest_rows(cfg: SourceConfig, revision: str | None = None) -> set[int]:
    """Pass 1: stream indexes of the longest row of every dialogue."""
    best: dict[str, tuple[int, int]] = {}
    for index, row in enumerate(fetch_rows(cfg, revision)):
        key = dialogue_key(row.get("Context") or "", row.get("Utterance") or "")
        if not _is_positive(row):
            drop("ubuntu", "label_0")
        elif key is None:
            drop("ubuntu", "empty")
        else:
            size = len(row.get("Context") or "") + len(row.get("Utterance") or "")
            if key in best:
                drop("ubuntu", "collapsed_window")
            if key not in best or size > best[key][0]:
                best[key] = (size, index)
    return {index for _, index in best.values()}


def to_conversation(row: dict[str, Any], index: int, cfg: SourceConfig) -> Conversation | None:
    context = row.get("Context") or ""
    key = dialogue_key(context, row.get("Utterance") or "")
    meta = {"dialogue_key": key, **lineage_meta(row)}
    turns = parse_turns(context, row.get("Utterance") or "")
    return build("ubuntu", f"{SPLIT}-{index}", cfg, turns, meta=meta)


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    revision = cfg.revision or hf_revision(require_hf_id("ubuntu", cfg))  # fixed for both passes
    keep = longest_rows(cfg, revision)
    emitted = 0
    for index, row in enumerate(fetch_rows(cfg, revision)):
        if index not in keep:
            continue
        conv = to_conversation(row, index, cfg)
        if conv is not None:
            yield conv
        emitted += 1
        if emitted == len(keep):
            return

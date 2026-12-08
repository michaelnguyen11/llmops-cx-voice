"""Ubuntu Dialogs Corpus.

The canonical id ``ubuntu_dialogs_corpus`` is a loading script, which current ``datasets``
no longer runs. The maintained CSV mirror ``rojagtap/ubuntu_dialogs_corpus`` (columns
``Context``, ``Utterance``, ``Label``) is used instead. It has no speaker ids or dialogue
ids, so:

- ``Context`` is split on ``__eot__`` (turn) and ``__eou__`` (utterance inside a turn);
- the two speakers alternate, and the speaker of the final ``Utterance`` is the helper
  (agent), so roles are assigned backwards from it;
- only ``Label == 1`` rows (the true next utterance) are kept;
- the original id is ``<split>-<row index>``. Rows are sliding windows over the same dialogue,
  so near-duplicate prefixes exist; de-duplication is task 1.4.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data.loaders.base import build, hf_rows, require_hf_id

MIRROR_ID = "rojagtap/ubuntu_dialogs_corpus"
_SCRIPT_IDS = frozenset({"ubuntu_dialogs_corpus", "ubuntu-dialogs-corpus/ubuntu_dialogs_corpus"})
SPLIT = "train"


def resolve_hf_id(cfg: SourceConfig) -> str:
    hf_id = require_hf_id("ubuntu", cfg)
    return MIRROR_ID if hf_id in _SCRIPT_IDS else hf_id


def fetch_rows(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
    return hf_rows(resolve_hf_id(cfg), SPLIT)


def _turn_texts(context: str, utterance: str) -> list[str]:
    raw = [*context.split("__eot__"), utterance]
    texts = ["\n".join(u.strip() for u in t.split("__eou__") if u.strip()) for t in raw]
    return [t for t in texts if t]


def parse_turns(context: str, utterance: str) -> list[Turn]:
    texts = _turn_texts(context, utterance)
    last = len(texts) - 1
    return [
        Turn(role="agent" if (last - i) % 2 == 0 else "customer", text=t)
        for i, t in enumerate(texts)
    ]


def to_conversation(row: dict[str, Any], index: int, cfg: SourceConfig) -> Conversation | None:
    if str(row.get("Label", "1")) not in {"1", "1.0", "True"}:
        return None
    turns = parse_turns(row.get("Context") or "", row.get("Utterance") or "")
    return build("ubuntu", f"{SPLIT}-{index}", cfg, turns)


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    for index, row in enumerate(fetch_rows(cfg)):
        conv = to_conversation(row, index, cfg)
        if conv is not None:
            yield conv

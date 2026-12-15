"""Deterministic train/test/eval assignment of one conversation (moved verbatim from format.py).

Kept in its own small module so the retrieve stage-cache key (``grounded._code``) hashes only
this code, not all of ``format.py``: an unrelated format change (a prompt, a mix rule) must not
re-run retrieval and restamp ``retrieval.called_at``. ``format`` re-exports the three names.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from cx_voice.common.config import SplitConfig
from cx_voice.common.schemas import Conversation

Split = Literal["train", "test", "eval"]


def split_key(conv: Conversation) -> str:
    """Grouping key: conversations sharing a ``dialogue_key`` are one unit."""
    dk = (conv.meta or {}).get("dialogue_key")
    return f"{conv.source}:dialogue:{dk}" if dk is not None else conv.conversation_id


def split_of(conv: Conversation, cfg: SplitConfig) -> Split:
    """Deterministic split of one conversation (hash of seed and :func:`split_key`)."""
    digest = hashlib.sha256(f"{cfg.seed}:{split_key(conv)}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    if u < cfg.eval:
        return "eval"
    if u < cfg.eval + cfg.test:
        return "test"
    return "train"

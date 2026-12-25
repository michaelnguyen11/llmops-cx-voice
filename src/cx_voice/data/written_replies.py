"""The written replies of the grounded build (``resources/written_replies.yaml``, ADR-018
amendment 7): ``not_covered`` targets and ``small_talk`` exchanges, written by Claude and approved
by the owner. Every other grounded target is real human text.

A reply belongs to one split, by its position in its group: of every ten, the 5th goes to test and
the 10th to eval. A repeated text follows its first use, so no written target of train is also a
test or eval reference.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import yaml

from cx_voice.common.schemas import URL_RE
from cx_voice.data.format import Split
from cx_voice.data.target_rules import claims_change, claims_hands_on, promises_action
from cx_voice.eval.secret_ask import secret_ask

RESOURCE: Final = Path(__file__).resolve().parents[3] / "resources" / "written_replies.yaml"
LICENSE: Final = "LicenseRef-cx-voice-written"
"""Licence of the written text (SPDX custom reference): this project's own."""
RELATED_ONLY: Final = "related_only"
"""The not_covered group that says related pages were found: only true next to chunks of the
conversation's own domain."""
GREETING: Final = "greeting"
"""The small_talk group that opens a conversation; the others follow a finished one."""


@dataclass(frozen=True)
class Reply:
    id: str
    """``written:<variant>/<group>/<n>`` (1-based)."""
    group: str
    split: Split
    text: str
    customer: str | None = None
    """The customer message of a small-talk exchange."""


@dataclass(frozen=True)
class WrittenReplies:
    not_covered: tuple[Reply, ...]
    small_talk: tuple[Reply, ...]
    sha256: str
    """Of the file: the dataset depends on it, so the manifest records it."""


def _split(index: int) -> Split:
    return "test" if index % 10 == 4 else "eval" if index % 10 == 9 else "train"


def _replies(variant: str, groups: Mapping[str, Sequence[Any]]) -> tuple[Reply, ...]:
    out: list[Reply] = []
    split_of_text: dict[str, Split] = {}
    for group, items in groups.items():
        for i, item in enumerate(items):
            customer, text = (None, item) if variant == "not_covered" else item
            split = split_of_text.setdefault(text, _split(i))
            out.append(Reply(f"written:{variant}/{group}/{i + 1}", group, split, text, customer))
    return tuple(out)


def _check(replies: Sequence[Reply]) -> None:
    for r in replies:
        if not r.text.strip():
            raise ValueError(f"{r.id}: empty reply")
        rules = (claims_change, promises_action, claims_hands_on, secret_ask)
        if any(rule(r.text) for rule in rules):
            raise ValueError(f"{r.id}: breaks the rules for reply targets (spec 2.6)")
        if URL_RE.search(r.text):
            raise ValueError(f"{r.id}: holds a URL")
    exchanges = [(r.customer, r.text) for r in replies]
    if len(set(exchanges)) != len(exchanges):
        raise ValueError("written replies: duplicate entries")


@lru_cache(maxsize=4)
def load_written_replies(path: Path = RESOURCE) -> WrittenReplies:
    raw = path.read_bytes()
    doc = yaml.safe_load(raw)
    out = WrittenReplies(
        _replies("not_covered", doc["not_covered"]),
        _replies("small_talk", doc["small_talk"]),
        hashlib.sha256(raw).hexdigest(),
    )
    _check([*out.not_covered, *out.small_talk])
    return out

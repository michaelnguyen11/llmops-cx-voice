"""Source loaders (FR-D1): one module per source, one registry.

``load_source(name, cfg, limit=None)`` yields validated ``Conversation`` rows lazily.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import islice

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data.loaders import abcd, bitext, jira, multidoc2dial, twitter, ubuntu, xlam
from cx_voice.data.loaders.base import LoaderError

Loader = Callable[[SourceConfig], Iterator[Conversation]]

LOADERS: dict[str, Loader] = {
    "abcd": abcd.load,
    "twitter": twitter.load,
    "ubuntu": ubuntu.load,
    "xlam": xlam.load,
    "bitext": bitext.load,
    "multidoc2dial": multidoc2dial.load,
    "jira": jira.load,
}


def load_source(name: str, cfg: SourceConfig, limit: int | None = None) -> Iterator[Conversation]:
    """Yield the conversations of source ``name``, at most ``limit`` of them."""
    if name not in LOADERS:
        raise LoaderError(f"unknown source '{name}' (known: {sorted(LOADERS)})")
    if limit is not None and limit < 0:
        raise LoaderError("limit must be >= 0")
    rows = LOADERS[name](cfg)
    return rows if limit is None else islice(rows, limit)


__all__ = ["LOADERS", "LoaderError", "load_source"]

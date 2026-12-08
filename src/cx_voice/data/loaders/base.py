"""Shared loader helpers: the Hugging Face fetch layer and row construction.

Every source module exposes ``fetch_rows(cfg)`` (raw rows, lazy) and ``load(cfg)``
(``Conversation`` rows, lazy). Tests monkeypatch ``fetch_rows``; nothing else touches the network.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Source, Turn

DEFAULT_LANGUAGE = "en"
"""No language detection yet (FR-D1 scope): every Phase -1 source is English."""


class LoaderError(RuntimeError):
    """A source could not be fetched or parsed. Messages never contain tokens."""


def hf_rows(hf_id: str, split: str = "train") -> Iterator[dict[str, Any]]:
    """Stream rows of a Hugging Face dataset (HF_HOME cache, HF_TOKEN from the env)."""
    from datasets import load_dataset
    from datasets.exceptions import DatasetNotFoundError

    try:
        ds = load_dataset(hf_id, split=split, streaming=True)
    except DatasetNotFoundError as e:
        # Gated datasets need the terms accepted on the Hub with the HF_TOKEN account.
        raise LoaderError(f"cannot load '{hf_id}' (missing, private or gated): {e}") from e
    except RuntimeError as e:
        raise LoaderError(f"cannot load '{hf_id}': {e}") from e
    yield from ds


def require_hf_id(name: str, cfg: SourceConfig) -> str:
    if cfg.hf_id is None:
        raise LoaderError(f"source '{name}' needs hf_id in its config")
    return cfg.hf_id


def build(
    source: Source,
    original_id: str,
    cfg: SourceConfig,
    turns: list[Turn],
    *,
    intent: str | None = None,
    meta: dict[str, Any] | None = None,
) -> Conversation | None:
    """Make a Conversation, or ``None`` when no non-empty turn is left."""
    turns = [t for t in turns if t.text.strip() or t.action]
    if not turns:
        return None
    return Conversation(
        conversation_id=f"{source}:{original_id}",
        source=source,
        license=cfg.license or "unknown",
        turns=turns,
        intent=intent or None,
        meta={"source_role": cfg.role, **(meta or {})},
        language=DEFAULT_LANGUAGE,
    )

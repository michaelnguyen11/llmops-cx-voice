"""Shared loader helpers: the Hugging Face fetch layer, row construction and drop counters.

Every source module exposes ``fetch_rows(cfg)`` (raw rows, lazy) and ``load(cfg)``
(``Conversation`` rows, lazy). Tests monkeypatch ``fetch_rows``; nothing else touches the network.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.schemas import Conversation, Source, Turn

DEFAULT_LANGUAGE = "en"
"""No language detection yet (FR-D1 scope): every Phase -1 source is English."""

_DROPPED: Counter[str] = Counter()


class LoaderError(RuntimeError):
    """A source could not be fetched or parsed. Messages never contain tokens."""


def drop(source: str, reason: str) -> None:
    """Count one row a loader skipped (task 1.7 logs :func:`drop_counts`)."""
    _DROPPED[f"{source}.{reason}"] += 1


def drop_counts() -> dict[str, int]:
    """Rows dropped since the last :func:`reset_drops`, keyed ``<source>.<reason>``."""
    return dict(_DROPPED)


def reset_drops() -> None:
    _DROPPED.clear()


def hf_revision(hf_id: str) -> str | None:
    """Commit sha of the dataset's default branch, or ``None`` if the Hub does not answer."""
    from huggingface_hub import HfApi

    try:
        return HfApi().dataset_info(hf_id).sha
    except OSError:
        return None


def hf_rows(
    hf_id: str, split: str = "train", revision: str | None = None
) -> Iterator[dict[str, Any]]:
    """Stream rows of a Hugging Face dataset (HF_HOME cache, HF_TOKEN from the env).

    Each row also carries ``_hf_id`` and ``_hf_revision`` (see :func:`lineage_meta`). Pass
    ``revision`` (a commit sha) to read exactly that revision, e.g. across two passes.
    """
    from datasets import load_dataset
    from datasets.exceptions import DatasetNotFoundError

    try:
        ds = load_dataset(hf_id, split=split, streaming=True, revision=revision)
    except DatasetNotFoundError as e:
        # Gated datasets need the terms accepted on the Hub with the HF_TOKEN account.
        raise LoaderError(f"cannot load '{hf_id}' (missing, private or gated): {e}") from e
    except (RuntimeError, OSError) as e:  # OSError covers HTTP and connection errors
        raise LoaderError(f"cannot load '{hf_id}': {type(e).__name__}: {e}") from e
    revision = revision or hf_revision(hf_id)
    try:
        for row in ds:
            yield {**row, "_hf_id": hf_id, "_hf_revision": revision}
    except OSError as e:
        raise LoaderError(f"reading '{hf_id}' failed: {type(e).__name__}: {e}") from e


def lineage_meta(row: dict[str, Any]) -> dict[str, Any]:
    """``hf_id`` and ``hf_revision`` for ``meta``, when the row came through :func:`hf_rows`."""
    out: dict[str, Any] = {}
    if row.get("_hf_id"):
        out["hf_id"] = row["_hf_id"]
    if row.get("_hf_revision"):
        out["hf_revision"] = row["_hf_revision"]
    return out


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
    """Make a Conversation, or ``None`` (counted as ``empty``) when no non-empty turn is left."""
    turns = [t for t in turns if t.text.strip() or t.action]
    if not turns:
        drop(source, "empty")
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

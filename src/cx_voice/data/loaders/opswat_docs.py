"""Practice replies Claude wrote from OPSWAT's public documentation (ADR-023).

One JSONL file in the private dataset repo (:data:`FILE`), read at the pinned ``revision``. Each row
is one customer message, one reply and the documents shown with it::

    {"id": "q01.1", "url": "https://www.opswat.com/docs/...", "product": "...", "kind": "answer",
     "customer": "...", "reply": "...", "documents": [{"title": "...", "text": "..."}, ...],
     "read_on": "2026-12-26", "written_by": "<model>", "human_reviewed": false}

The documents go into the customer turn through :mod:`cx_voice.common.rag_prompt`, so scoring,
review and training all see what the reply is based on. A turn longer than the scorer and the
review read is refused: they would miss the question or part of the page. The documents are not
linkable: a reply that holds a ``{{link}}`` or an ``opswat.com`` address is refused (an address the
customer needs, such as a firewall rule's, is fine). ``meta.dialogue_key`` is the page address, so
all examples of a page share a split.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from cx_voice.common.config import SourceConfig
from cx_voice.common.rag_prompt import TEMPLATE_ID, render_last_user
from cx_voice.common.schemas import (
    LINK_LIKE_RE,
    Conversation,
    RagChunk,
    Source,
    Turn,
    chunk_id_fallback,
)
from cx_voice.data.loaders.base import LoaderError, build, lineage_meta, require_hf_id
from cx_voice.data.review import MAX_TURN_CHARS
from cx_voice.data.score import DEFAULT_MAX_TURN_CHARS

NAME: Source = "opswat_docs"
FILE = "sources/opswat-docs.jsonl"
"""Outside the directories a publish rewrites (``publish.DATA_DIRS``)."""
MAX_CHARS = min(MAX_TURN_CHARS, DEFAULT_MAX_TURN_CHARS)
META = ("url", "product", "kind", "read_on", "written_by", "human_reviewed")
FIELDS = {"id", "customer", "reply", "documents", *META}


def fetch_rows(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    repo = require_hf_id(NAME, cfg)
    if cfg.revision is None:  # the repo's head moves with every dataset publish
        raise LoaderError(f"source '{NAME}' needs a pinned revision in its config")
    try:
        path = hf_hub_download(repo, FILE, repo_type="dataset", revision=cfg.revision)
    except (HfHubHTTPError, OSError) as e:
        raise LoaderError(f"cannot read {FILE} of '{repo}': {type(e).__name__}") from e
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise LoaderError(f"{FILE} of '{repo}' is empty")
    for n, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            missing = FIELDS - row.keys()
        except (ValueError, AttributeError) as e:
            raise LoaderError(f"{FILE} line {n} is not a JSON object") from e
        if missing:
            raise LoaderError(f"{FILE} line {n} has no {', '.join(sorted(missing))}")
        yield {**row, "_hf_id": repo, "_hf_revision": cfg.revision}


def to_conversation(row: dict[str, Any], cfg: SourceConfig) -> Conversation | None:
    chunks = [
        RagChunk(
            id=chunk_id_fallback(None, d["title"], d["text"]), title=d["title"], content=d["text"]
        )
        for d in row["documents"]
    ]
    if not chunks:
        raise LoaderError(f"{NAME} row {row['id']} has no documents")
    customer, reply = render_last_user(row["customer"], chunks), row["reply"]
    if len(customer) > MAX_CHARS:
        raise LoaderError(f"{NAME} row {row['id']}: {len(customer)} characters, over {MAX_CHARS}")
    if LINK_LIKE_RE.search(reply) or "opswat.com" in reply.lower():
        raise LoaderError(f"{NAME} row {row['id']}: the reply holds an OPSWAT link")
    turns = [Turn(role="customer", text=customer), Turn(role="agent", text=reply)]
    meta = {
        **{k: row[k] for k in META},
        "dialogue_key": row["url"],
        "template_id": TEMPLATE_ID,
        **lineage_meta(row),
    }
    return build(NAME, row["id"], cfg, turns, meta=meta)


def load(cfg: SourceConfig) -> Iterator[Conversation]:
    for row in fetch_rows(cfg):
        conv = to_conversation(row, cfg)
        if conv is not None:
            yield conv

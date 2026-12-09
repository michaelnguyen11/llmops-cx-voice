"""PROVISIONAL RAG prompt template (spec 2.7, ADR-018): how retrieved chunks are shown to the model.

The production OSCAR prompt layout is not known yet. This layout is a placeholder chosen for the
Phase -1 grounded pilot, NOT the production layout. Changing it changes what the model is trained
on, so it needs a new dataset version ``vN`` and a retrain (and a new eval version ``E`` for
grounded items). Rows keep the raw retrieved chunks in ``rag_context`` (spec 2.2), so a new layout
means rendering the rows again with a new version of this module, with no relabelling.

Every grounded row, eval item and serving request renders chunks through this module only, and
records :func:`template_info` (``id``, ``sha256``, ``provisional``) in the dataset manifest and the
MLflow run, so a model is never used with a layout it was not trained on.

Layout ``provisional-last-user-v0``:

- the student system message (spec 2.6) is unchanged;
- the documents go in the LAST user message, before the customer text::

      <documents>
      [1] <title>
      <content>

      [2] <title>
      <content>
      </documents>

      <customer message>

- ``n`` is the 1-based position of the chunk in ``rag_context``, the number the model cites as
  ``[n]``. A chunk with an empty title renders its header as ``[n]`` alone;
- no URL and no date is shown (the app renders links from chunk metadata, when a url exists);
- an empty chunk list leaves the customer message unchanged (small talk).

Standard library plus the row contract (:mod:`cx_voice.common.schemas`) only: no ``swift``,
``vllm``, ``trl`` or ``anthropic``, so data, eval, serving and UAT code can all use it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from cx_voice.common.schemas import Message, RagChunk

TEMPLATE_ID = "provisional-last-user-v0"
PROVISIONAL = True
"""True until the owner confirms the production OSCAR layout (ADR-018)."""

CHUNK_HEADER = "[{n}] {title}"
CHUNK_HEADER_NO_TITLE = "[{n}]"
CHUNK_FORMAT = "{header}\n{content}"
CHUNK_SEPARATOR = "\n\n"
DOCUMENTS_FORMAT = "<documents>\n{chunks}\n</documents>"
LAST_USER_FORMAT = "{documents}\n\n{customer}"


def _render_chunk(n: int, chunk: RagChunk) -> str:
    header = (
        CHUNK_HEADER.format(n=n, title=chunk.title)
        if chunk.title
        else CHUNK_HEADER_NO_TITLE.format(n=n)
    )
    return CHUNK_FORMAT.format(header=header, content=chunk.content)


def render_documents(chunks: Sequence[RagChunk]) -> str:
    """The ``<documents>`` block for ``chunks``; ``""`` when there are none."""
    if not chunks:
        return ""
    body = CHUNK_SEPARATOR.join(_render_chunk(i, c) for i, c in enumerate(chunks, start=1))
    return DOCUMENTS_FORMAT.format(chunks=body)


def render_last_user(customer_text: str, chunks: Sequence[RagChunk]) -> str:
    """The last user message: documents, a blank line, then the customer text unchanged."""
    if not chunks:
        return customer_text
    return LAST_USER_FORMAT.format(documents=render_documents(chunks), customer=customer_text)


def render_messages(messages: Sequence[Message], chunks: Sequence[RagChunk]) -> list[Message]:
    """A copy of ``messages`` with the documents rendered into the last (user) message only.

    Raises ``ValueError`` if ``messages`` is empty or does not end with a ``user`` message:
    render the prompt first, then append the target (SFT) reply.
    """
    if not messages or messages[-1].role != "user":
        raise ValueError("render_messages needs messages that end with a 'user' message")
    out = [m.model_copy() for m in messages[:-1]]
    last = messages[-1]
    out.append(Message(role="user", content=render_last_user(last.content, chunks)))
    return out


def _canonical_description() -> str:
    return json.dumps(
        {
            "id": TEMPLATE_ID,
            "chunk_header": CHUNK_HEADER,
            "chunk_header_no_title": CHUNK_HEADER_NO_TITLE,
            "chunk_format": CHUNK_FORMAT,
            "chunk_separator": CHUNK_SEPARATOR,
            "documents_format": DOCUMENTS_FORMAT,
            "last_user_format": LAST_USER_FORMAT,
            "placement": "last_user",
            "numbering": "1-based position in rag_context",
            "empty": "customer message unchanged",
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def template_sha256() -> str:
    """Hex SHA-256 of the canonical template description (id + every format string + rules)."""
    return hashlib.sha256(_canonical_description().encode("utf-8")).hexdigest()


def template_info() -> dict[str, str | bool]:
    """``{"id", "sha256", "provisional"}`` for the dataset manifest and MLflow."""
    return {"id": TEMPLATE_ID, "sha256": template_sha256(), "provisional": PROVISIONAL}

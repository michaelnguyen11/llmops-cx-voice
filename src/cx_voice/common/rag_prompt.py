"""PROVISIONAL RAG prompt template (spec 2.7, ADR-018): how retrieved chunks are shown to the model.

The production OSCAR prompt layout is not known yet. This layout is a placeholder chosen for the
Phase -1 grounded pilot, NOT the production layout. Changing it changes what the model is trained
on, so it needs a new dataset version ``vN`` and a retrain (and a new eval version ``E`` for
grounded items). Rows keep the raw retrieved chunks in ``rag_context`` (spec 2.2), so a new layout
means rendering the rows again with a new version of this module, with no relabelling.

Every grounded row, eval item and serving request renders chunks through this module only, and
records :func:`template_info` (``id``, ``sha256``, ``provisional``) in the dataset manifest and the
MLflow run, so a model is never used with a layout it was not trained on.

Layout ``provisional-last-user-v2`` (ADR-018 amendment 5; v0 numbered chunks ``[n]`` and hid the
url, v1 showed a ``URL:`` line to copy):

- the student system message (spec 2.6) is unchanged;
- the documents go in the LAST user message, then the link instruction, then the customer text::

      <documents>
      <document id="1" link="yes">
      Title: <title>
      <content>
      </document>

      <document id="2">
      <content>
      </document>
      </documents>
      <LINK_INSTRUCTION: "Share the relevant link like an agent would, using {{link:n}} ...">

      <customer message>

- chunks are in ``rag_context`` order; ``id`` is the 1-based position, the ``n`` of
  ``{{link:n}}`` (:data:`cx_voice.common.schemas.LINK_RE`);
- ``link="yes"`` marks a linkable chunk (:attr:`cx_voice.common.schemas.RagChunk.linkable`: it
  has a url, or it comes from a public corpus whose documents are real pages, such as
  MultiDoc2Dial); the attribute is left out otherwise. Only a ``link="yes"`` document may be
  linked. The marker depends only on the chunk, so train and serve render it the same way;
- the ``Title:`` line is left out when the title is empty;
- **no url is ever shown** (nothing to copy; the serving layer puts it in,
  :func:`cx_voice.common.links.render_links`);
- no date or other metadata is shown;
- an empty chunk list leaves the customer message unchanged (small talk): no documents and no
  link instruction.

The persona (``resources/persona.md``) stays teacher-only. The link instruction is part of the
rendered last user message, so the OPSD teacher sees it too (its ``teacher_prompt`` contains that
message, spec 2.3).

Standard library plus the row contract (:mod:`cx_voice.common.schemas`) only: no ``swift``,
``vllm``, ``trl`` or ``anthropic``, so data, eval, serving and UAT code can all use it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from cx_voice.common.schemas import LINKABLE_SOURCE_SYSTEMS, Message, RagChunk

TEMPLATE_ID = "provisional-last-user-v2"
PROVISIONAL = True
"""True until the owner confirms the production OSCAR layout (ADR-018)."""

TITLE_LINE = "Title: {title}"
CHUNK_FORMAT = '<document id="{n}"{attrs}>\n{lines}\n</document>'
"""``n``: 1-based position in ``rag_context``; ``attrs``: :data:`LINKABLE_ATTR` when the chunk
is linkable, else empty; ``lines``: the title line (if any), then the content."""
LINKABLE_ATTR = ' link="yes"'
CHUNK_SEPARATOR = "\n\n"
DOCUMENTS_FORMAT = "<documents>\n{chunks}\n</documents>"
LINK_INSTRUCTION = (
    "Share the relevant link like an agent would, using {{link:n}} where n is the id of a "
    'document marked link="yes"; never write URLs.'
)
"""The owner's instruction (ADR-018 amendment 5), with what ``n`` is and which documents."""
LAST_USER_FORMAT = "{documents}\n{instruction}\n\n{customer}"


def _render_chunk(n: int, chunk: RagChunk) -> str:
    lines = [TITLE_LINE.format(title=chunk.title)] if chunk.title else []
    lines.append(chunk.content)
    attrs = LINKABLE_ATTR if chunk.linkable else ""
    return CHUNK_FORMAT.format(n=n, attrs=attrs, lines="\n".join(lines))


def render_documents(chunks: Sequence[RagChunk]) -> str:
    """The ``<documents>`` block for ``chunks``; ``""`` when there are none."""
    if not chunks:
        return ""
    body = CHUNK_SEPARATOR.join(_render_chunk(n, c) for n, c in enumerate(chunks, 1))
    return DOCUMENTS_FORMAT.format(chunks=body)


def render_last_user(customer_text: str, chunks: Sequence[RagChunk]) -> str:
    """The last user message: documents, the link instruction, a blank line, then the customer
    text unchanged."""
    if not chunks:
        return customer_text
    return LAST_USER_FORMAT.format(
        documents=render_documents(chunks), instruction=LINK_INSTRUCTION, customer=customer_text
    )


def strip_documents(last_user: str, chunks: Sequence[RagChunk]) -> str:
    """The customer text of a last user message rendered by :func:`render_last_user` with
    ``chunks``; ``last_user`` unchanged when it does not start with that rendering."""
    if not chunks:
        return last_user
    prefix = render_last_user("", chunks)
    return last_user[len(prefix) :] if last_user.startswith(prefix) else last_user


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
            "title_line": TITLE_LINE,
            "chunk_format": CHUNK_FORMAT,
            "chunk_lines": "title line if title, then content; never the url",
            "link_attribute": f"{LINKABLE_ATTR} if the chunk is linkable, else nothing",
            "linkable": "url, or source_system in LINKABLE_SOURCE_SYSTEMS "
            + str(sorted(LINKABLE_SOURCE_SYSTEMS)),
            "chunk_separator": CHUNK_SEPARATOR,
            "documents_format": DOCUMENTS_FORMAT,
            "link_instruction": LINK_INSTRUCTION,
            "last_user_format": LAST_USER_FORMAT,
            "placement": "last_user",
            "order": "rag_context order, id = 1-based position",
            "empty": "customer message unchanged",
        },
        sort_keys=True,
        ensure_ascii=False,
    )


def template_sha256() -> str:
    """Hex SHA-256 of the canonical template description (id + every format string + rules)."""
    return hashlib.sha256(_canonical_description().encode("utf-8")).hexdigest()


def template_token() -> str:
    """First 8 hex of :func:`template_sha256`: a short filesystem-safe name part (task G.5)."""
    return template_sha256()[:8]


def template_info() -> dict[str, str | bool]:
    """``{"id", "sha256", "provisional"}`` for the dataset manifest and MLflow."""
    return {"id": TEMPLATE_ID, "sha256": template_sha256(), "provisional": PROVISIONAL}

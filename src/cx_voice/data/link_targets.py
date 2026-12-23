"""Link targets for grounded rows (G.5, ADR-018 amendment 5 decision 6, spec 2.2 target rules).

:func:`build_link_target` turns the real agent reply of a ``grounded`` candidate into its SFT
target. Targets stay real agent text; these are the only edits, in this order:

1. **Map.** A URL in the reply (:func:`~cx_voice.common.schemas.url_spans`) that matches the url
   of a shown chunk under :func:`~cx_voice.common.links.normalise_url` is replaced, and only the
   URL, by ``{{link:n}}``. When several chunks match, the supporting ones win, main first
   (:func:`~cx_voice.common.links.chunk_for_url` with ``prefer``).
2. **Drop.** A URL that matches no shown chunk drops the row, ``url_not_in_context`` (it would
   teach link invention). So does a URL that matches only a chunk that does not support the reply
   (a distractor), ``url_not_supporting``: the L2 rule is that a claim next to ``{{link:n}}`` must
   be backed by document ``n``, and a distractor by construction does not back it, so mapping it
   would train an unfaithful link. A URL that cannot become a standalone placeholder (glued to
   other text) or a reply that already holds link-like text (checked first, on the original
   reply, a valid ``{{link:1}}`` included) drops the row, ``link_malformed``.
3. **Cap.** More than :data:`~cx_voice.common.schemas.MAX_LINKS` links drops the row,
   ``too_many_links``.
4. **Append.** A reply with no link, whose main supporting chunk
   (:func:`~cx_voice.common.schemas.main_supporting_position`) is linkable, gets ONE closing line
   ``reply + "\\n" + line``; ``line`` is a mined real agent phrase
   (:data:`RESOURCE`, mined earlier from real chats) chosen by a seeded hash of the row id.
   Hard check: the target minus that line is byte-identical to the reply, else the row is dropped,
   ``link_line_not_identical``. A non-linkable main chunk appends nothing, and neither does a
   line that would push the target over ``max_chars`` (the row is kept, ``append_skipped``).

Placement is the agent's (rule 1: where the URL was) or the closing line (rule 3). No raw URL
survives: every URL is a placeholder or the row is dropped. Deterministic; the only I/O is
:func:`load_phrases`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from cx_voice.common.links import chunk_for_url
from cx_voice.common.schemas import (
    LINK_LIKE_RE,
    URL_RE,
    RagChunk,
    RetrievalRecord,
    link_placeholder,
    link_problems,
    links_in,
    main_supporting_position,
    supporting_positions,
    url_spans,
)

PLACEHOLDER: Final = "{{link:n}}"
"""Where the position goes in a template; :func:`render_line` fills it."""
RESOURCE: Final = Path(__file__).resolve().parents[3] / "resources" / "link_phrases.json"
"""The curated closing lines, each a phrase real agents wrote."""

DROP_REASONS: Final = (
    "url_not_in_context",
    "url_not_supporting",
    "too_many_links",
    "link_malformed",
    "link_line_not_identical",
)
"""Every reason :func:`build_link_target` can drop a row for (``grounded.<reason>`` in the
manifest drops)."""


@dataclass(frozen=True)
class LinkTarget:
    """The target of one grounded candidate, or why it was dropped."""

    target: str | None
    drop: str | None = None
    mapped: int = 0
    """URLs replaced by a placeholder (rule 1)."""
    appended: str | None = None
    """The template of the closing line added (rule 3)."""
    append_skipped: bool = False
    """The closing line would push the target over ``max_chars``: the row is kept with the real
    reply and nothing appended (counted ``links.append_skipped_too_long``)."""
    main_linkable: bool | None = None
    """Whether the main supporting chunk is linkable (``None``: the row has no supporting chunk).
    Counted for every kept row, so rows with a non-linkable main chunk are visible."""


def load_phrases(path: Path = RESOURCE) -> list[str]:
    """The curated templates, in file order (each holds exactly one :data:`PLACEHOLDER`)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = [str(p["template"]) for p in doc["phrases"]]
    if not out or any(t.count(PLACEHOLDER) != 1 for t in out):
        raise ValueError(f"{path}: every template needs exactly one {PLACEHOLDER}")
    return out


def render_line(template: str, n: int) -> str:
    """``template`` with ``{{link:n}}`` for ``n`` (1-based chunk position)."""
    return template.replace(PLACEHOLDER, "{{link:" + str(n) + "}}")


def pick_template(phrases: Sequence[str], seed: int, row_id: str) -> str:
    """The closing-line template of a row: a seeded hash of the row id, so the choice never
    depends on build order or on other rows."""
    digest = hashlib.sha256(f"{seed}:link_line:{row_id}".encode()).digest()
    return phrases[int.from_bytes(digest[:8], "big") % len(phrases)]


def _map_urls(reply: str, chunks: Sequence[RagChunk], sup: Sequence[int]) -> tuple[str, int] | str:
    """``(text with each matching URL replaced, count)``, or the drop reason."""
    out, mapped = reply, 0
    for s, e in reversed(url_spans(reply)):  # right to left: earlier offsets stay valid
        m = URL_RE.search(reply, s, e)
        start = m.start() if m else s
        n = chunk_for_url(reply[start:e], chunks, prefer=sup)
        if n is None:
            return "url_not_in_context"
        if n not in sup:
            return "url_not_supporting"
        out = out[:start] + link_placeholder(n) + out[e:]
        mapped += 1
    return out, mapped


def build_link_target(
    reply: str,
    chunks: Sequence[RagChunk],
    record: RetrievalRecord | None,
    phrases: Sequence[str],
    *,
    seed: int,
    row_id: str,
    max_chars: int | None = None,
) -> LinkTarget:
    """The grounded target for ``reply`` (module docstring). ``chunks`` and ``record`` are the
    row's shown chunks and retrieval record (``record.distractor_ids`` set: supporting chunks
    are the others). ``max_chars``: a target longer than this gets no closing line (rule 3 is
    skipped, the row is kept with the real reply)."""
    if LINK_LIKE_RE.search(reply):  # a real reply never holds a placeholder, valid or not
        return LinkTarget(None, drop="link_malformed")
    sup = supporting_positions(chunks, record)
    got = _map_urls(reply, chunks, sup)
    if isinstance(got, str):
        return LinkTarget(None, drop=got)
    target, mapped = got
    problems = link_problems(target, chunks, links_allowed=True)
    if "too_many_links" in problems:
        return LinkTarget(None, drop="too_many_links")
    if problems:
        return LinkTarget(None, drop="link_malformed")
    main = main_supporting_position(chunks, record)
    main_linkable = None if main is None else chunks[main - 1].linkable
    if links_in(target) or main is None or not chunks[main - 1].linkable:
        return LinkTarget(target, mapped=mapped, main_linkable=main_linkable)
    template = pick_template(phrases, seed, row_id)
    line = render_line(template, main)
    if max_chars is not None and len(reply) + 1 + len(line) > max_chars:
        return LinkTarget(target, append_skipped=True, main_linkable=main_linkable)
    target = append_line(reply, line)
    if not is_reply_plus_line(target, reply, line):
        return LinkTarget(None, drop="link_line_not_identical", main_linkable=main_linkable)
    return LinkTarget(target, appended=template, main_linkable=main_linkable)


def append_line(reply: str, line: str) -> str:
    """``reply`` plus a closing ``line`` on its own line."""
    return reply + "\n" + line


def is_reply_plus_line(target: str, reply: str, line: str) -> bool:
    """The hard check of rule 3: ``target`` minus the line is byte-identical to ``reply``."""
    suffix = "\n" + line
    return (
        target.endswith(suffix)
        and target[: -len(suffix)].encode("utf-8") == reply.encode("utf-8")
        and len(links_in(line)) == 1
    )

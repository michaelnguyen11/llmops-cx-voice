"""Provisional RAG prompt template (spec 2.7, ADR-018 amendment 5) [G.1, G.8, G.10]."""

from __future__ import annotations

import subprocess
import sys

import pytest

from cx_voice.common import rag_prompt
from cx_voice.common.rag_prompt import (
    LINK_INSTRUCTION,
    PROVISIONAL,
    TEMPLATE_ID,
    render_documents,
    render_last_user,
    render_messages,
    template_info,
    template_sha256,
)
from cx_voice.common.schemas import URL_RE, Message, RagChunk, SFTRow, links_in

CHUNKS = [
    RagChunk(
        id="c1",
        title="Renew a licence",
        url="https://gov.example/renew",
        content="Renew online at least 30 days early.",
        last_updated="2026-11-30",
    ),
    RagChunk(id="c2", title="Fees", content="The renewal fee is 25 dollars."),
]

GOLDEN_DOCUMENTS = (
    "<documents>\n"
    '<document id="1" link="yes">\n'
    "Title: Renew a licence\n"
    "Renew online at least 30 days early.\n"
    "</document>\n"
    "\n"
    '<document id="2">\n'
    "Title: Fees\n"
    "The renewal fee is 25 dollars.\n"
    "</document>\n"
    "</documents>"
)
GOLDEN_LAST_USER = (
    GOLDEN_DOCUMENTS
    + "\n"
    + "Share the relevant link like an agent would, using {{link:n}} where n is the id of a "
    + 'document marked link="yes"; never write URLs.\n'
    + "\n"
    + "How do I renew?"
)
# Pinned: changing the layout needs a new TEMPLATE_ID, a new dataset vN and a retrain.
GOLDEN_SHA256 = "b0c41c49e7344922282e783962658172f921482b202f285f6aa08c12074f7aa8"


def test_identity() -> None:
    assert TEMPLATE_ID == "provisional-last-user-v2"
    assert PROVISIONAL is True
    assert "production OSCAR prompt layout is not known" in (rag_prompt.__doc__ or "")
    assert template_info() == {"id": TEMPLATE_ID, "sha256": template_sha256(), "provisional": True}


def test_template_sha256_is_pinned() -> None:
    assert template_sha256() == GOLDEN_SHA256
    assert len(template_sha256()) == 64


def test_template_sha256_tracks_the_format(monkeypatch: pytest.MonkeyPatch) -> None:
    before = template_sha256()
    monkeypatch.setattr(rag_prompt, "CHUNK_SEPARATOR", "\n---\n")
    assert template_sha256() != before


def test_two_chunk_golden() -> None:
    assert render_last_user("How do I renew?", CHUNKS) == GOLDEN_LAST_USER
    assert render_documents(CHUNKS) == GOLDEN_DOCUMENTS


def test_no_url_and_no_date_shown() -> None:
    """Nothing to copy: the url is never shown (ADR-018 amendment 5), nor any date."""
    text = render_last_user("How do I renew?", CHUNKS)
    assert "https://gov.example/renew" not in text and "URL" not in text.replace("URLs.", "")
    assert "2026-11-30" not in text
    assert not URL_RE.search(render_documents(CHUNKS))
    other = CHUNKS[0].model_copy(update={"url": "https://other.example/x"})
    assert render_documents([CHUNKS[0]]) == render_documents([other])  # only whether, not which


def test_link_attribute_marks_linkable_chunks_only() -> None:
    """Amendment 5: link="yes" on a linkable chunk (a url, or a MultiDoc2Dial page), else no
    attribute; no url text either way."""
    no_url = CHUNKS[0].model_copy(update={"url": None})
    md2d = no_url.model_copy(update={"source_system": "multidoc2dial"})
    assert '<document id="1" link="yes">' in render_documents([CHUNKS[0]])
    assert '<document id="1">' in render_documents([no_url])
    assert render_documents([md2d]) == render_documents([CHUNKS[0]])  # same marker, no url
    assert render_documents([CHUNKS[0]]).replace(' link="yes"', "") == render_documents([no_url])


def test_document_ids_are_the_link_positions() -> None:
    text = render_documents(CHUNKS)
    assert '<document id="1" link="yes">' in text and '<document id="2">' in text
    assert "[1]" not in text and "[2]" not in text  # no citation-style list label


def test_link_instruction() -> None:
    assert LINK_INSTRUCTION.startswith("Share the relevant link like an agent would")
    assert "{{link:n}}" in LINK_INSTRUCTION and LINK_INSTRUCTION.endswith("never write URLs.")
    assert links_in(LINK_INSTRUCTION) == []  # "n" is not a valid placeholder to copy
    text = render_last_user("How do I renew?", CHUNKS)
    assert text.count(LINK_INSTRUCTION) == 1
    assert text.index("</documents>") < text.index(LINK_INSTRUCTION) < text.index("How do I")
    assert LINK_INSTRUCTION not in render_last_user("hi", [])  # no docs, no instruction


def test_empty_chunks_leave_the_message_unchanged() -> None:
    assert render_documents([]) == ""
    assert render_last_user("hi there", []) == "hi there"
    msgs = [Message(role="system", content="s"), Message(role="user", content="hi")]
    assert render_messages(msgs, []) == msgs


def test_empty_title_header() -> None:
    chunk = RagChunk(id="x", title="", content="Body.")
    assert render_documents([chunk]) == (
        '<documents>\n<document id="1">\nBody.\n</document>\n</documents>'
    )


def test_render_messages_touches_the_last_user_only() -> None:
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="first"),
        Message(role="assistant", content="reply"),
        Message(role="user", content="How do I renew?"),
    ]
    out = render_messages(msgs, CHUNKS)
    assert out[:3] == msgs[:3]
    assert out[3] == Message(role="user", content=GOLDEN_LAST_USER)
    assert msgs[3].content == "How do I renew?"  # input not mutated


@pytest.mark.parametrize(
    "msgs",
    [[], [Message(role="user", content="q"), Message(role="assistant", content="a")]],
)
def test_render_messages_needs_a_last_user(msgs: list[Message]) -> None:
    with pytest.raises(ValueError, match="end with a 'user'"):
        render_messages(msgs, CHUNKS)


def test_rendered_row_passes_the_contract() -> None:
    prompt = render_messages(
        [Message(role="system", content="s"), Message(role="user", content="How do I renew?")],
        CHUNKS,
    )
    SFTRow(
        id="multidoc2dial:d#1",
        source="multidoc2dial",
        license="Apache-2.0",
        messages=[
            *prompt,
            Message(
                role="assistant",
                content="Renew online for 25 dollars.\nHere's the article: {{link:1}}",
            ),
        ],
        variant="grounded",
        rag_context=CHUNKS,
        retrieval={  # type: ignore[arg-type]
            "backend": "multidoc2dial",
            "index_version": "2026-12-09",
            "query": "How do I renew?",
            "top_k": 2,
            "called_at": "2026-12-09T10:00:00Z",
            "distractor_ids": [],
        },
    )


def test_standard_library_and_contract_only() -> None:
    code = (
        "import sys, cx_voice.common.rag_prompt\n"
        "bad = {'swift', 'vllm', 'trl', 'anthropic', 'unsloth'} & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_opsd_teacher_sees_the_instruction_student_never_sees_the_persona() -> None:
    """The instruction is in the rendered last user message, so the teacher prompt (which
    contains that message, spec 2.3) has it too; the persona stays teacher-only."""
    from cx_voice.train.privileged import build_teacher_prompt

    student = render_messages(
        [Message(role="system", content="s"), Message(role="user", content="How do I renew?")],
        CHUNKS,
    )
    teacher = build_teacher_prompt([m.model_dump() for m in student], "PERSONA NOTES")
    assert LINK_INSTRUCTION in student[-1].content and LINK_INSTRUCTION in teacher
    assert student[-1].content in teacher
    assert all("PERSONA NOTES" not in m.content for m in student)

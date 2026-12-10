"""Provisional RAG prompt template (spec 2.7, ADR-018 amendment 3) [G.1, G.8]."""

from __future__ import annotations

import subprocess
import sys

import pytest

from cx_voice.common import rag_prompt
from cx_voice.common.rag_prompt import (
    PROVISIONAL,
    TEMPLATE_ID,
    render_documents,
    render_last_user,
    render_messages,
    template_info,
    template_sha256,
)
from cx_voice.common.schemas import Message, RagChunk, SFTRow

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

GOLDEN_LAST_USER = (
    "<documents>\n"
    "<document>\n"
    "Title: Renew a licence\n"
    "URL: https://gov.example/renew\n"
    "Renew online at least 30 days early.\n"
    "</document>\n"
    "\n"
    "<document>\n"
    "Title: Fees\n"
    "The renewal fee is 25 dollars.\n"
    "</document>\n"
    "</documents>\n"
    "\n"
    "How do I renew?"
)
# Pinned: changing the layout needs a new TEMPLATE_ID, a new dataset vN and a retrain.
GOLDEN_SHA256 = "6b0d7f3c8b2112d0f945a616473bb82681590e9761fc382e7ec06cb219a76c28"


def test_identity() -> None:
    assert TEMPLATE_ID == "provisional-last-user-v1"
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
    assert render_documents(CHUNKS) == GOLDEN_LAST_USER.rsplit("\n\n", 1)[0]


def test_url_line_only_when_the_chunk_has_one_and_no_date() -> None:
    text = render_last_user("How do I renew?", CHUNKS)
    assert text.count("URL: ") == 1 and "URL: https://gov.example/renew\n" in text
    assert "2026-11-30" not in text
    assert "URL:" not in render_documents([CHUNKS[1]])


def test_no_chunk_numbers_that_prime_citation_markers() -> None:
    text = render_documents(CHUNKS)
    assert "[1]" not in text and "[2]" not in text


def test_empty_chunks_leave_the_message_unchanged() -> None:
    assert render_documents([]) == ""
    assert render_last_user("hi there", []) == "hi there"
    msgs = [Message(role="system", content="s"), Message(role="user", content="hi")]
    assert render_messages(msgs, []) == msgs


def test_empty_title_header() -> None:
    chunk = RagChunk(id="x", title="", content="Body.")
    assert render_documents([chunk]) == "<documents>\n<document>\nBody.\n</document>\n</documents>"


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
                content="Renew online at https://gov.example/renew for 25 dollars.",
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
        },
    )


def test_standard_library_and_contract_only() -> None:
    code = (
        "import sys, cx_voice.common.rag_prompt\n"
        "bad = {'swift', 'vllm', 'trl', 'anthropic', 'unsloth'} & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

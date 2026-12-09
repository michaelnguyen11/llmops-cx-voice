"""Grounded row contracts: rag_context, variant, retrieval, citations (spec 2.2-2.4) [G.1]."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from cx_voice.common.schemas import (
    CITATION_RE,
    URL_RE,
    EvalItem,
    OPSDRow,
    RagChunk,
    RetrievalRecord,
    SFTRow,
    chunk_id_fallback,
    citation_numbers,
    strip_citations,
)

LINEAGE = {"id": "multidoc2dial:d1#3", "source": "multidoc2dial", "license": "Apache-2.0"}
SYSTEM = {"role": "system", "content": "You are a customer support agent chatting with a customer."}
C1 = {"id": "c1", "title": "Renew a licence", "content": "Renew online at least 30 days early."}
C2 = {"id": "c2", "title": "Fees", "content": "The renewal fee is 25 dollars."}
DOCS_USER = {
    "role": "user",
    "content": (
        "<documents>\n[1] Renew a licence\nRenew online at least 30 days early.\n\n"
        "[2] Fees\nThe renewal fee is 25 dollars.\n</documents>\n\nHow do I renew?"
    ),
}
PLAIN_USER = {"role": "user", "content": "hi there, how are you?"}
RETRIEVAL: dict[str, Any] = {
    "backend": "multidoc2dial",
    "index_version": "2026-12-09",
    "query": "How do I renew?",
    "top_k": 3,
    "called_at": "2026-12-09T10:00:00Z",
}


def _sft(
    variant: str = "grounded", target: str = "Renew online [1]; it costs 25 dollars [2].", **kw: Any
) -> dict[str, Any]:
    docs = variant != "small_talk"
    row: dict[str, Any] = {
        **LINEAGE,
        "messages": [
            SYSTEM,
            DOCS_USER if docs else PLAIN_USER,
            {"role": "assistant", "content": target},
        ],
        "variant": variant,
        "rag_context": [C1, C2] if docs else [],
    }
    if docs:
        row["retrieval"] = RETRIEVAL
    row.update(kw)
    return row


def _opsd(**kw: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        **LINEAGE,
        "messages": [SYSTEM, DOCS_USER],
        "teacher_id": "voice",
        "teacher_prompt": "Persona...\n\n" + DOCS_USER["content"],
        "variant": "grounded",
        "rag_context": [C1, C2],
        "retrieval": RETRIEVAL,
    }
    row.update(kw)
    return row


def _eval(**kw: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        **LINEAGE,
        "context": [SYSTEM, DOCS_USER],
        "reference": "Renew online, it costs 25 dollars.",
        "kind": "voice",
        "rag_context": [C1, C2],
        "retrieval": RETRIEVAL,
        "expected_behavior": "answer",
    }
    item.update(kw)
    return item


# --- helpers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "nums", "stripped"),
    [
        ("Renew online [1].", [1], "Renew online."),
        ("see [1][2] now", [1, 2], "see now"),
        ("see [1] [2] now", [1, 2], "see now"),
        ("[1] Yes", [1], " Yes"),  # no space before the marker: only [1] goes
        ("two  [3]", [3], "two "),  # exactly one preceding space is removed
        ("cost [12] and [1]", [12, 1], "cost and"),
        ("no markers here", [], "no markers here"),
        ("not [a] marker [ 1] [1a] []", [], "not [a] marker [ 1] [1a] []"),
        ("repeat [2] then [2]", [2, 2], "repeat then"),
        ("line\n[1] next", [1], "line\n next"),  # a newline is not the removed space
        ("arabic [\u0661] digit", [], "arabic [\u0661] digit"),  # ASCII digits only
    ],
)
def test_citation_helpers(text: str, nums: list[int], stripped: str) -> None:
    assert citation_numbers(text) == nums
    assert strip_citations(text) == stripped
    assert [int(m) for m in CITATION_RE.findall(text)] == nums


def test_strip_restores_a_reply_with_inserted_markers() -> None:
    reply = "Sure, you can renew online. The fee is 25 dollars."
    marked = "Sure, you can renew online [1]. The fee is 25 dollars [2]."
    assert strip_citations(marked) == reply


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("http://x.org", True),
        ("HTTPS://x", True),
        ("go to www.gov.uk", True),
        ("visit ssa.gov", True),
        ("visit ssa.gov.", True),
        ("example.com/refund", True),
        ("see Example.COM", True),
        ("forms at dmv.ny.gov/renew?x=1", True),
        ("Awww. sorry", False),
        ("e.g. this", False),
        ("i.e. that", False),
        ("U.S. citizens", False),
        ("version 2.0 is out", False),
        ("it costs 25.00 dollars", False),
        ("the end.Coffee", False),
    ],
)
def test_url_re(text: str, hit: bool) -> None:
    assert bool(URL_RE.search(text)) is hit


def test_chunk_id_fallback() -> None:
    a = chunk_id_fallback("https://x/1", "T", "body")
    assert len(a) == 16 and all(ch in "0123456789abcdef" for ch in a)
    assert a == chunk_id_fallback("https://x/1", "T", "body")
    assert a != chunk_id_fallback("https://x/2", "T", "body")
    assert chunk_id_fallback(None, "T", "body") == chunk_id_fallback("", "T", "body")
    import hashlib

    assert a == hashlib.sha256(b"https://x/1\nT\nbody").hexdigest()[:16]


# --- RagChunk / RetrievalRecord --------------------------------------------------------------


def test_rag_chunk_full_v3_fields_and_empty_url() -> None:
    c = RagChunk.model_validate(
        {
            "id": "confluence-5559780208_chunk-12_3f9a1c2e",
            "doc_id": "confluence-5559780208",
            "chunk_index": 12,
            "title": "Install",
            "url": "",
            "content": "Run the installer.",
            "source_system": "confluence",
            "knowledge_domain": "MetaDefender-Core",
            "tags": ["sensitivity:public"],
            "last_updated": "2026-11-30T08:00:00+00:00",
            "ingested_at": "2026-12-01",
        }
    )
    assert c.url is None
    assert RagChunk.model_validate({"id": "x", "title": "", "content": "c"}).chunk_index is None


@pytest.mark.parametrize(
    "patch",
    [
        {"id": ""},
        {"content": ""},
        {"content": "   "},
        {"url": "ftp://x"},
        {"url": "not a url"},
        {"last_updated": "30/11/2026"},
        {"last_updated": "2026-13-01"},
        {"last_updated": "2026-11-30 08:00"},
        {"ingested_at": "yesterday"},
        {"chunk_index": -1},
        {"score": 0.9},  # unknown key
    ],
)
def test_rag_chunk_rejects(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RagChunk.model_validate({**C1, **patch})


def test_retrieval_record() -> None:
    r = RetrievalRecord.model_validate(
        {
            **RETRIEVAL,
            "backend": "oscar_rag",
            "index_name": "devhub",
            "filters": {"knowledgeDomain": "MetaDefender-Core"},
            "access_mode": "mop_public_only",
            "filled_fields": ["title", "url", "content"],
        }
    )
    assert r.top_k == 3 and r.access_mode == "mop_public_only"


@pytest.mark.parametrize(
    "patch",
    [
        {"backend": ""},
        {"index_version": ""},
        {"top_k": 0},
        {"called_at": "2026-12-09"},  # a datetime, not a date
        {"called_at": "now"},
        {"filled_fields": ["title", "body"]},
        {"filled_fields": ["title", "title"]},
        {"access_mode": ""},
        {"extra": 1},
    ],
)
def test_retrieval_record_rejects(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RetrievalRecord.model_validate({**RETRIEVAL, **patch})


@pytest.mark.parametrize("key", ["top_k", "called_at", "query"])
def test_retrieval_record_required(key: str) -> None:
    with pytest.raises(ValidationError):
        RetrievalRecord.model_validate({k: v for k, v in RETRIEVAL.items() if k != key})


# --- SFT -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "target"),
    [
        ("grounded", "Renew online [1]; it costs 25 dollars [2]."),
        ("grounded", "Renew online, no citation needed."),
        ("not_covered", "Let me check that for you."),
        ("small_talk", "I'm good, thanks! How can I help?"),
    ],
)
def test_sft_grounded_ok(variant: str, target: str) -> None:
    row = SFTRow.model_validate(_sft(variant, target))
    dumped = row.model_dump(mode="json", exclude_none=True)
    assert dumped["variant"] == variant
    assert ("retrieval" in dumped) is (variant != "small_talk")


def test_plain_sft_row_unchanged() -> None:
    row = SFTRow.model_validate(
        {**LINEAGE, "messages": [PLAIN_USER, {"role": "assistant", "content": "hey"}]}
    )
    assert set(row.model_dump(exclude_none=True)) == {"id", "source", "license", "messages"}


@pytest.mark.parametrize(
    ("row", "msg"),
    [
        (_sft(variant=None), "both present or both absent"),
        (_sft(rag_context=None), "both present or both absent"),
        ({**_sft(), "variant": None, "rag_context": None}, "retrieval needs rag_context"),
        (_sft(rag_context=[]), "non-empty rag_context"),
        (_sft(retrieval=None), "needs a retrieval record"),
        (_sft("small_talk", "hi", rag_context=[C1]), "empty rag_context"),
        (_sft("small_talk", "hi", retrieval=RETRIEVAL), "must not have a retrieval"),
        (_sft(rag_context=[C1, {**C2, "id": "c1"}]), "ids must be unique"),
        (_sft(rag_context=[C1, {**C2, "content": "Not in the prompt."}]), "one prompt message"),
        (_sft(target="See https://gov.example/renew [1]"), "URL"),
        (_sft(target="See www.gov.example [1]"), "URL"),
        (_sft(target="Renew online [3]."), r"out of range"),
        (_sft(target="Renew online [0]."), r"out of range"),
        (_sft("not_covered", "Let me check [1]."), "must not contain"),
        (_sft("small_talk", "Hello [1]"), "must not contain"),
        (_sft(variant="other"), "variant"),
    ],
)
def test_sft_grounded_rejects(row: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        SFTRow.model_validate(row)


def test_sft_docs_only_in_target_do_not_count() -> None:
    """The prompt must show the docs: content that is only in the target is rejected."""
    target = "Renew online at least 30 days early. The renewal fee is 25 dollars."
    row = _sft(target=target)
    row["messages"][1] = {"role": "user", "content": "How do I renew?"}
    with pytest.raises(ValidationError, match="one prompt message"):
        SFTRow.model_validate(row)


# --- OPSD ------------------------------------------------------------------------------------


def test_opsd_grounded_ok() -> None:
    row = OPSDRow.model_validate(_opsd())
    assert row.variant == "grounded" and row.teacher_prompt is not None
    assert C1["content"] in row.teacher_prompt  # docs in the last user turn reach the teacher
    small = OPSDRow.model_validate(
        _opsd(
            messages=[SYSTEM, PLAIN_USER],
            teacher_prompt="Persona...\n\n" + PLAIN_USER["content"],
            variant="small_talk",
            rag_context=[],
            retrieval=None,
        )
    )
    assert small.rag_context == []


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"teacher_id": "base", "teacher_prompt": None}, "teacher_id 'voice'"),
        ({"variant": None}, "both present or both absent"),
        ({"retrieval": None}, "needs a retrieval record"),
        ({"rag_context": [C1, {**C2, "content": "elsewhere"}]}, "one prompt message"),
        ({"teacher_prompt": "Persona only"}, "contain the customer turn"),
    ],
)
def test_opsd_grounded_rejects(patch: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        OPSDRow.model_validate(_opsd(**patch))


# --- Eval ------------------------------------------------------------------------------------


def test_eval_grounded_ok() -> None:
    assert EvalItem.model_validate(_eval()).expected_behavior == "answer"
    assert EvalItem.model_validate(_eval(expected_behavior="abstain")).rag_context
    small = EvalItem.model_validate(
        _eval(
            context=[SYSTEM, PLAIN_USER],
            expected_behavior="small_talk",
            rag_context=[],
            retrieval=None,
        )
    )
    assert small.rag_context == []


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"expected_behavior": None}, "both present or both absent"),
        ({"rag_context": None}, "both present or both absent"),
        ({"rag_context": []}, "non-empty rag_context"),
        ({"expected_behavior": "abstain", "rag_context": []}, "non-empty rag_context"),
        ({"expected_behavior": "small_talk"}, "empty rag_context"),
        ({"retrieval": None}, "needs a retrieval record"),
        ({"context": [SYSTEM, PLAIN_USER]}, "one prompt message"),
        ({"kind": "slop_negative"}, "voice items only"),
        ({"expected_behavior": "refuse"}, "expected_behavior"),
    ],
)
def test_eval_grounded_rejects(patch: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        EvalItem.model_validate(_eval(**patch))


def test_eval_retrieval_without_docs_rejected() -> None:
    item = {
        **LINEAGE,
        "context": [PLAIN_USER],
        "reference": "ok",
        "kind": "voice",
        "retrieval": RETRIEVAL,
    }
    with pytest.raises(ValidationError, match="retrieval needs rag_context"):
        EvalItem.model_validate(item)


def test_multidoc2dial_conversation_id() -> None:
    """The source name has a digit; the id prefix pattern must accept it."""
    from cx_voice.common.schemas import Conversation

    c = Conversation.model_validate(
        {
            "conversation_id": "multidoc2dial:dmv_1",
            "source": "multidoc2dial",
            "license": "Apache-2.0",
            "language": "en",
            "turns": [{"role": "customer", "text": "hi"}],
        }
    )
    assert c.source == "multidoc2dial"


# --- review fixes: order, timezone, lineage ids, eval reference --------------------------------


def test_chunks_must_be_in_one_message_in_order() -> None:
    swapped = _sft(rag_context=[C2, C1], target="It costs 25 dollars [1].")
    with pytest.raises(ValidationError, match="one prompt message"):
        SFTRow.model_validate(swapped)
    split = _sft()
    split["messages"] = [
        {"role": "system", "content": SYSTEM["content"] + "\n" + C1["content"]},
        {"role": "user", "content": C2["content"] + "\n\nHow do I renew?"},
        split["messages"][-1],
    ]
    with pytest.raises(ValidationError, match="one prompt message"):
        SFTRow.model_validate(split)


def test_same_content_twice_needs_two_occurrences() -> None:
    twin = {**C1, "id": "c9"}
    with pytest.raises(ValidationError, match="one prompt message"):
        SFTRow.model_validate(_sft(rag_context=[C1, twin], target="Renew online [1]."))


def test_called_at_needs_a_timezone() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        RetrievalRecord.model_validate({**RETRIEVAL, "called_at": "2026-12-09T10:00:00"})
    ok = RetrievalRecord.model_validate({**RETRIEVAL, "called_at": "2026-12-09T10:00:00+07:00"})
    assert ok.called_at.endswith("+07:00")


def test_retrieval_lineage_ids() -> None:
    r = RetrievalRecord.model_validate(
        {
            **RETRIEVAL,
            "retrieved_ids": ["c1", "c2"],
            "distractor_ids": ["c7"],
            "removed_ids": ["c3"],
            "dropped": {"deny_tag": 2, "crm_catalog": 0},
        }
    )
    assert r.dropped == {"deny_tag": 2, "crm_catalog": 0}
    with pytest.raises(ValidationError, match=">= 0"):
        RetrievalRecord.model_validate({**RETRIEVAL, "dropped": {"deny_tag": -1}})


@pytest.mark.parametrize(
    ("behavior", "reference", "msg"),
    [
        ("answer", "See https://gov.example/renew", "URL"),
        ("answer", "Renew online [3].", "out of range"),
        ("abstain", "Let me check [1].", "must not contain"),
        ("abstain", "Check ssa.gov", "URL"),
    ],
)
def test_eval_reference_follows_target_rules(behavior: str, reference: str, msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        EvalItem.model_validate(_eval(expected_behavior=behavior, reference=reference))


def test_eval_reference_ok() -> None:
    EvalItem.model_validate(_eval(reference="Renew online [1], fee 25 dollars [2]."))
    EvalItem.model_validate(_eval(expected_behavior="abstain", reference="Let me check."))

"""Grounded row contracts: rag_context, variant, retrieval, links and raw URLs [G.1, G.10]."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from cx_voice.common.schemas import (
    MAX_LINKS,
    URL_RE,
    EvalItem,
    OPSDRow,
    RagChunk,
    RetrievalRecord,
    SFTRow,
    chunk_id_fallback,
    link_placeholder,
    link_problems,
    links_in,
    main_supporting_position,
    malformed_links,
    supporting_positions,
    url_spans,
    urls_in,
)

LINEAGE = {"id": "multidoc2dial:d1#3", "source": "multidoc2dial", "license": "Apache-2.0"}
SYSTEM = {"role": "system", "content": "You are a customer support agent chatting with a customer."}
URL1 = "https://dmv.example.gov/renew"
C1 = {
    "id": "c1",
    "title": "Renew a licence",
    "url": URL1,
    "content": "Renew online at least 30 days early.",
}
C2 = {"id": "c2", "title": "Fees", "content": "The renewal fee is 25 dollars."}
DOCS_USER = {
    "role": "user",
    "content": (
        '<documents>\n<document id="1">\nTitle: Renew a licence\n'
        'Renew online at least 30 days early.\n</document>\n\n<document id="2">\nTitle: Fees\n'
        "The renewal fee is 25 dollars.\n</document>\n</documents>\n\nHow do I renew?"
    ),
}
PLAIN_USER = {"role": "user", "content": "hi there, how are you?"}
RETRIEVAL: dict[str, Any] = {
    "backend": "multidoc2dial",
    "index_version": "2026-12-09",
    "query": "How do I renew?",
    "top_k": 3,
    "called_at": "2026-12-09T10:00:00Z",
    "distractor_ids": [],
}


def _sft(
    variant: str = "grounded", target: str = "Renew online; it costs 25 dollars.", **kw: Any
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
    ("text", "urls"),
    [
        ("no link here", []),
        ("Renew at https://dmv.example.gov/renew.", ["https://dmv.example.gov/renew"]),
        ("(see https://x.gov/a), then", ["https://x.gov/a"]),
        ("<https://x.gov/a>", ["https://x.gov/a"]),
        ("https://www.ssa.gov/x is one", ["https://www.ssa.gov/x"]),  # three matches, one token
        ("ssa.gov or www.va.gov", ["ssa.gov", "www.va.gov"]),
        ("link:https://x.gov/a!", ["https://x.gov/a"]),
        ("e.g. this, U.S. citizens", []),
        ("short: bit.ly/3xYz and t.co/abc", ["bit.ly/3xYz", "t.co/abc"]),
        ("Here's the article: {{link:1}}", []),  # a placeholder is not a URL
        ("ftp://files.x.org/a ok", ["x.org/a"]),  # rule 1 key: from the first match
    ],
)
def test_urls_in(text: str, urls: list[str]) -> None:
    assert urls_in(text) == urls


def test_url_spans_point_into_the_text() -> None:
    text = "See (https://x.gov/a). Or ssa.gov!"
    spans = url_spans(text)
    assert [text[s:e] for s, e in spans] == ["https://x.gov/a", "ssa.gov"]
    assert spans[0] == (5, 20)


@pytest.mark.parametrize(
    ("text", "span"),
    [
        # review N2: a span is the whole token, so removing it leaves no partial URL
        ("get ftp://files.x.org now", "ftp://files.x.org"),
        ("cdn //cdn.example.com/x now", "//cdn.example.com/x"),
        ("see link:https://x.gov/a!", "link:https://x.gov/a"),
        # review B1: a glued placeholder goes with the URL, no "}}" survives
        ("Go to https://x.com/{{link:1}} now", "https://x.com/{{link:1}}"),
        ("Go to https://x.com/{{link:1}}}.", "https://x.com/{{link:1}}}"),
    ],
)
def test_url_spans_cover_the_whole_token(text: str, span: str) -> None:
    assert [text[s:e] for s, e in url_spans(text)] == [span]


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        # schemes, www, the old TLD list
        ("http://x.org", True),
        ("HTTPS://x", True),
        ("go to www.gov.uk", True),
        ("visit ssa.gov", True),
        ("visit ssa.gov.", True),
        ("example.com/refund", True),
        ("see Example.COM", True),
        ("forms at dmv.ny.gov/renew?x=1", True),
        # the G.10 gap: shorteners and TLDs outside the old 12
        ("bit.ly", True),
        ("goo.gl/maps", True),
        ("t.co/x", True),
        ("youtu.be/abc", True),  # "be" needs a path
        ("amzn.to/3abc", True),  # "to" needs a path
        ("docs.opswat.io", True),
        ("myapp.ai", True),
        ("example.de", True),
        ("shop.example.store/x", True),  # a URL_PATH_TLDS entry with a path
        ("mail help@ssa.gov", True),  # an e-mail's domain: no invented contacts either
        # not URLs
        ("Awww. sorry", False),
        ("e.g. this", False),
        ("i.e. that", False),
        ("U.S. citizens", False),
        ("open 9 a.m. to 5 p.m.", False),
        ("version 2.0 is out", False),
        ("it costs 25.00 dollars", False),
        ("the end.Coffee", False),
        ("ok.so what now", False),  # English two-letter TLD without a path
        ("done.it works", False),
        ("fill in form.pdf", False),  # file names are not URLs
        ("upload form.pdf/scan", False),
        ("run install.pl", False),
        ("edit main.cc", False),
        ("node.js and ASP.NET", True),  # "net" is a TLD; node.js is not
        ("look in /etc/cron.daily/", False),  # a file path
        ("C:\\files\\report.docx\\", False),
        ("tar.gz/tar.bz2", False),
        ("Ph.D./M.Sc.", False),
        ("1.5/2 stars", False),
        # review N2: chat abbreviations with a slash are not URLs (static path-TLD list)
        ("from St.Louis/MO", False),
        ("the Dept.of/Health", False),
        ("Sr.Manager/Lead", False),
        ("this vs.it/them", False),
        # accepted false negatives (documented on URL_PATH_TLDS)
        ("example.it", False),
        ("example.it/x", False),
    ],
)
def test_url_re(text: str, hit: bool) -> None:
    assert bool(URL_RE.search(text)) is hit


def test_node_js_alone_is_not_a_url() -> None:
    assert urls_in("node.js") == []
    assert urls_in("ASP.NET") == ["ASP.NET"]  # accepted false positive: .net is a real TLD


@pytest.mark.parametrize(
    ("text", "ns"),
    [
        ("no link", []),
        ("Here's the article: {{link:1}}", [1]),
        ("{{link:2}} and {{link:12}}.", [2, 12]),
        ("({{link:1}}), [{{link:2}}].", [1, 2]),
        ("{{link:1}}{{link:1}}", []),  # glued: malformed
        ("{{link:1}}/extra x{{link:1}} {{link:1}}} {{link:1}}.com", []),  # glued: malformed
        ("{{ link:1 }} {{link: 1}} {link:1} {{Link:1}} {{link:0}} {{link:01}} {{link:n}}", []),
    ],
)
def test_links_in(text: str, ns: list[int]) -> None:
    assert links_in(text) == ns


def test_malformed_links() -> None:
    text = "{{link:1}} {{ link:1 }} {link:2} {{Link:3}} {{link:0}} {{link:n}} {{linked}}"
    assert malformed_links(text) == ["{{ link:1 }}", "{link:2}", "{{Link:3}}", "{{link:0}}",
                                     "{{link:n}}"]  # fmt: skip
    assert malformed_links("{{link:1}} plain {braces} {{name}} {{linked}}") == []
    # review N1: unclosed, plural, extra brace, glued
    assert malformed_links("{{link:1 then") == ["{{link:1"]
    assert malformed_links("{{links:1}}") == ["{{links:1}}"]
    assert malformed_links("{{link:1}}}") == ["{{link:1}}}"]
    assert malformed_links("{{link:1}}/extra") == ["{{link:1}}"]


def test_link_placeholder() -> None:
    assert link_placeholder(1) == "{{link:1}}"
    assert links_in(link_placeholder(12)) == [12]
    with pytest.raises(ValueError, match="1-based"):
        link_placeholder(0)


@pytest.mark.parametrize(
    ("text", "kinds", "allowed", "problems"),
    [
        # kinds: one letter per chunk, U = has a url, P = source page (linkable, no url),
        # N = not linkable
        ("Renew online. {{link:1}}", "UN", True, []),
        ("Renew online. {{link:1}} {{link:2}}", "UU", True, []),
        ("Renew online.", "", False, []),
        ("Renew online.", "NN", True, []),  # no link on unlinkable chunks: fine
        ("See {{link:1}}", "PN", True, []),  # a MultiDoc2Dial page resolves, no url
        ("See https://x.gov", "UN", True, ["raw_url"]),
        ("See {{link:1}}", "UN", False, ["links_not_allowed"]),
        ("See {{link:3}}", "UN", True, ["unresolved_link"]),
        ("See {{link:2}}", "UN", True, ["link_not_linkable"]),
        ("See {{link:1 }}", "UN", True, ["malformed_link"]),
        ("Check {{link:1}}/extra", "UN", True, ["malformed_link"]),  # review B1
        ("Go to https://x.com/{{link:1}} now", "UN", True, ["raw_url", "malformed_link"]),
        ("{{link:1}} {{link:1}} {{link:2}}", "UU", True, ["too_many_links"]),
        (
            "x.gov {{link:0}} {{link:5}} {{link:2}} {{link:1}}",
            "UN",
            False,
            [
                "raw_url",
                "malformed_link",
                "links_not_allowed",
                "unresolved_link",
                "link_not_linkable",
                "too_many_links",
            ],
        ),
    ],
)
def test_link_problems(text: str, kinds: str, allowed: bool, problems: list[str]) -> None:
    chunks = [
        RagChunk(
            id=f"k{i}",
            title="",
            content="x",
            url="https://x.example/a" if k == "U" else None,
            source_system="multidoc2dial" if k == "P" else None,
        )
        for i, k in enumerate(kinds)
    ]
    assert link_problems(text, chunks, links_allowed=allowed) == problems
    assert MAX_LINKS == 2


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
        ("grounded", "Renew online; it costs 25 dollars."),
        ("grounded", "Renew online.\nHere's the article: {{link:1}}"),
        ("grounded", "Renew online {{link:1}}. Fees: {{link:1}}"),  # the same chunk twice, max
        ("grounded", "The fee is 25 dollars."),  # chunk 2 is not linkable: no link, fine
        ("grounded", "Renew online [1]."),  # a stray bracket is not a contract matter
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
        (_sft(rag_context=[C1, {**C2, "content": "Not in the prompt."}]), "any prompt message"),
        (_sft(target=f"See {URL1}"), "raw_url"),  # even a shown chunk's url, verbatim
        (_sft(target="See www.gov.example"), "raw_url"),
        (_sft(target="See dmv.example.gov/renew"), "raw_url"),
        (_sft(target="See bit.ly/abc"), "raw_url"),
        (_sft("not_covered", "Let me check https://gov.example/x."), "raw_url"),
        (_sft("small_talk", f"Hello, see {URL1}"), "raw_url"),
        (_sft(target="See {{link:3}}"), "unresolved_link"),  # two chunks
        (_sft(target="See {{ link:1 }}"), "malformed_link"),
        (_sft(target="See {{link:0}}"), "malformed_link"),
        (_sft(target="See {{link:n}}"), "malformed_link"),
        (_sft(target="A {{link:1}} B {{link:1}} C {{link:1}}"), "too_many_links"),
        (_sft(target="The fee is 25 dollars. {{link:2}}"), "link_not_linkable"),
        (_sft("not_covered", "Let me check {{link:1}}"), "links_not_allowed"),
        (_sft("small_talk", "Hi! {{link:1}}"), "links_not_allowed"),
        (_sft(rag_context=[C2, C1]), "rag_context order"),  # {{link:n}} names the n-th chunk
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
    with pytest.raises(ValidationError, match="any prompt message"):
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
        ({"rag_context": [C1, {**C2, "content": "elsewhere"}]}, "any prompt message"),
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
        ({"context": [SYSTEM, PLAIN_USER]}, "any prompt message"),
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


def test_chunks_in_one_message_in_rag_context_order() -> None:
    """``{{link:n}}`` names the n-th chunk, so the prompt must show the chunks in one message in
    ``rag_context`` order (ADR-018 amendment 5; amendment 3 had made order and message free)."""
    with pytest.raises(ValidationError, match="rag_context order"):
        SFTRow.model_validate(_sft(rag_context=[C2, C1]))
    split = _sft()
    split["messages"] = [
        {"role": "system", "content": SYSTEM["content"] + "\n" + C1["content"]},
        {"role": "user", "content": C2["content"] + "\n\nHow do I renew?"},
        split["messages"][-1],
    ]
    with pytest.raises(ValidationError, match="rag_context order"):
        SFTRow.model_validate(split)
    plain = _sft()  # any layout that keeps the order passes (layout-agnostic)
    plain["messages"][1] = {
        "role": "user",
        "content": f"{C1['content']} / {C2['content']}\n\nHow do I renew?",
    }
    SFTRow.model_validate(plain)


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
        ("answer", "See https://gov.example/renew", "raw_url"),
        ("answer", "See dmv.example.gov/renew", "raw_url"),
        ("answer", "See {{link:9}}", "unresolved_link"),
        ("abstain", "Check ssa.gov", "raw_url"),
        ("abstain", "Let me check {{link:1}}", "links_not_allowed"),
    ],
)
def test_eval_reference_follows_target_rules(behavior: str, reference: str, msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        EvalItem.model_validate(_eval(expected_behavior=behavior, reference=reference))


def test_eval_reference_ok() -> None:
    EvalItem.model_validate(_eval(reference="Renew online, fee 25 dollars.\nMore: {{link:1}}"))
    EvalItem.model_validate(_eval(expected_behavior="abstain", reference="Let me check."))


def test_linkable_is_derived_from_url_or_source_system() -> None:
    """ADR-018 amendment 5: linkable = a url, or a source in LINKABLE_SOURCE_SYSTEMS."""
    from cx_voice.common.schemas import LINKABLE_SOURCE_SYSTEMS
    from cx_voice.data.loaders.multidoc2dial import SOURCE

    assert SOURCE in LINKABLE_SOURCE_SYSTEMS
    with_url = RagChunk.model_validate(C1)
    plain = RagChunk.model_validate(C2)
    md2d = RagChunk.model_validate({**C2, "source_system": "multidoc2dial"})
    other = RagChunk.model_validate({**C2, "source_system": "confluence"})
    assert (with_url.link_source, with_url.linkable) == ("url", True)
    assert (md2d.link_source, md2d.linkable) == ("source_page", True)
    assert md2d.url is None  # no url is invented
    assert (plain.link_source, plain.linkable) == (None, False)
    assert (other.link_source, other.linkable) == (None, False)
    # derived, never stored: the wire format is unchanged
    assert "linkable" not in md2d.model_dump() and "link_source" not in md2d.model_dump()


def test_grounded_row_may_link_a_multidoc2dial_page() -> None:
    md2d = {**C2, "source_system": "multidoc2dial"}
    SFTRow.model_validate(
        _sft(rag_context=[C1, md2d], target="The fee is 25 dollars.\nHere it is: {{link:2}}")
    )


def _rec(retrieved: list[str] | None, distractors: list[str] | None) -> RetrievalRecord:
    return RetrievalRecord.model_validate(
        {
            **RETRIEVAL,
            "retrieved_ids": retrieved,
            "distractor_ids": distractors,
        }
    )


def test_main_supporting_chunk_is_the_best_ranked_supporting_one() -> None:
    """Review B3: one rule for target rule 3 and the eval L1 link checks [G.10]."""
    chunks = [RagChunk(id=i, title="", content="x") for i in ("d", "s2", "gold", "s1")]
    rec = _rec(["s1", "d", "s2"], ["d"])  # gold was injected, not retrieved
    assert supporting_positions(chunks, rec) == [4, 2, 3]
    assert main_supporting_position(chunks, rec) == 4
    # no retrieval ranks: prompt order
    assert main_supporting_position(chunks, _rec(None, ["d"])) == 2
    # every shown chunk is a distractor, or no chunks
    assert main_supporting_position(chunks, _rec(None, ["d", "s2", "gold", "s1"])) is None
    assert main_supporting_position([], None) is None


@pytest.mark.parametrize(
    ("make", "model"),
    [(_sft, SFTRow), (_opsd, OPSDRow), (_eval, EvalItem)],
)
def test_supporting_rows_need_distractor_ids(make: Any, model: Any) -> None:
    """Re-review: a grounded row / answer item lists its distractors, all of them shown [G.10]."""
    model.model_validate(make(retrieval={**RETRIEVAL, "distractor_ids": [C2["id"]]}))
    without = {k: v for k, v in RETRIEVAL.items() if k != "distractor_ids"}
    with pytest.raises(ValidationError, match="distractor_ids is required"):
        model.model_validate(make(retrieval=without))
    with pytest.raises(ValidationError, match="not in rag_context"):
        model.model_validate(make(retrieval={**RETRIEVAL, "distractor_ids": ["ghost"]}))


def test_not_covered_and_abstain_need_no_distractor_ids() -> None:
    without = {k: v for k, v in RETRIEVAL.items() if k != "distractor_ids"}
    SFTRow.model_validate(_sft("not_covered", "Let me check that for you.", retrieval=without))
    EvalItem.model_validate(
        _eval(expected_behavior="abstain", reference="Let me check.", retrieval=without)
    )

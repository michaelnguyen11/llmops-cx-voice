"""Retrievers (BM25, oscar_rag with a fake transport), query builder [G.2]. No network."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from cx_voice.common.config import RetrieverConfig
from cx_voice.common.schemas import Conversation, RagChunk, chunk_id_fallback
from cx_voice.data import retrieve as rt
from cx_voice.data.retrieve import (
    Multidoc2DialRetriever,
    OscarRagRetriever,
    RetrieverError,
    build_query,
    make_retriever,
)

KEY = "k-test-0123456789"
URL = "https://oscar.example.com/api/v1/rag/search/mop"


def chunk(i: str, title: str, content: str, domain: str = "ssa") -> RagChunk:
    return RagChunk(id=i, title=title, content=content, knowledge_domain=domain)


DOCS = [
    chunk("a", "Apply online", "You can apply for retirement benefits online."),
    chunk("b", "Fees", "The renewal fee for a driver license is 25 dollars.", "dmv"),
    chunk("c", "Vision", "A vision test is required for driver license renewal.", "dmv"),
    chunk("d", "Amount", "Your benefit amount depends on lifetime earnings."),
]


def test_bm25_ranks_the_relevant_chunk_first() -> None:
    r = Multidoc2DialRetriever(DOCS, "v1")
    out = r.search("how much is the driver license renewal fee", top_k=2)
    assert [c.id for c in out][0] == "b"
    assert len(out) == 2
    assert r.filled_fields[:2] == ["id", "title"]


def test_bm25_domain_filter_and_no_match() -> None:
    r = Multidoc2DialRetriever(DOCS, "v1")
    out = r.search("license renewal benefits", top_k=5, filters={"knowledge_domain": "ssa"})
    assert out and {c.knowledge_domain for c in out} == {"ssa"}
    assert r.search("zzzz qqqq", top_k=3) == []
    assert r.search("the and of", top_k=3) == []  # stopwords only


def test_bm25_tie_break_is_by_id() -> None:
    twins = [chunk("z", "T", "same words here"), chunk("m", "T", "same words here")]
    out = Multidoc2DialRetriever(twins, "v1").search("same words", top_k=2)
    assert [c.id for c in out] == ["m", "z"]


def conv(turns: list[tuple[str, str]], **meta: Any) -> Conversation:
    return Conversation.model_validate(
        {
            "conversation_id": "multidoc2dial:x",
            "source": "multidoc2dial",
            "license": "Apache-2.0",
            "language": "en",
            "turns": [{"role": r, "text": t} for r, t in turns],
            "meta": meta,
        }
    )


def test_build_query() -> None:
    c = conv([("customer", "first"), ("agent", "a1"), ("customer", "second"), ("agent", "a2")])
    assert build_query(c, 3) == "second"
    assert build_query(c, 3, "DMV") == "second (product: DMV)"
    assert build_query(c, 1) == "first"
    assert build_query(c, 0) is None
    assert rt.product_hint(conv([("customer", "x")], domain="studentaid")) == (
        "Federal Student Aid"
    )
    assert rt.product_hint(conv([("customer", "x")])) is None


# --- oscar_rag --------------------------------------------------------------------------------


class Fake:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[tuple[str, dict[str, str], dict[str, Any], float]] = []

    def __call__(self, url: str, headers: Mapping[str, str], body: bytes, t: float) -> bytes:
        self.calls.append((url, dict(headers), json.loads(body), t))
        return json.dumps(self.payload).encode()


def oscar(payload: Any, **cfg: Any) -> tuple[OscarRagRetriever, Fake]:
    fake = Fake(payload)
    rc = RetrieverConfig(backend="oscar_rag", url=URL, **cfg)
    return OscarRagRetriever(rc, transport=fake, index_version="2026-12-09"), fake


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OSCAR_RAG_API_KEY", KEY)


def item(**kw: Any) -> dict[str, Any]:
    return {"title": "T", "url": "https://docs.example.com/a", "content": "body", **kw}


def test_request_shape_and_today_response_shape() -> None:
    r, fake = oscar({"results": [item(), item(title="U", url="", content="other")]})
    out = r.search("q?", top_k=3)
    url, headers, body, timeout = fake.calls[0]
    assert (url, body, timeout) == (URL, {"query": "q?", "top_k": 3}, 30.0)
    assert headers["X-API-Key"] == KEY
    assert out[0].id == chunk_id_fallback("https://docs.example.com/a", "T", "body")
    assert out[1].url is None
    assert r.filled_fields == ["title", "url", "content"]
    assert r.access_mode == "mop_public_only"
    assert r.index_version == "2026-12-09"


def test_knowledge_domain_filter_only_when_given() -> None:
    r, fake = oscar({"results": []})
    r.search("q", top_k=1, filters={"knowledgeDomain": "MetaDefender-Core"})
    assert fake.calls[0][2] == {"query": "q", "top_k": 1, "knowledgeDomain": "MetaDefender-Core"}


def test_v3_field_mapping() -> None:
    full = item(
        documentId="confluence-1_chunk-2_abcd",
        docId="confluence-1",
        chunkId=None,
        sourceSystem="confluence",
        knowledgeDomain="MetaDefender-Core",
        tags=["sensitivity:public", "location:global"],
        updatedAt="2026-11-01",
        ingestedAt="2026-11-02T10:00:00Z",
    )
    r, _ = oscar({"results": [full]})
    (c,) = r.search("q", top_k=3)
    assert (c.id, c.doc_id, c.chunk_index) == ("confluence-1_chunk-2_abcd", "confluence-1", 0)
    assert (c.source_system, c.knowledge_domain) == ("confluence", "MetaDefender-Core")
    assert c.tags == ["sensitivity:public", "location:global"]
    assert (c.last_updated, c.ingested_at) == ("2026-11-01", "2026-11-02T10:00:00Z")
    assert "tags" in r.filled_fields and "chunk_index" not in r.filled_fields


def test_access_filter_by_reason() -> None:
    items = [
        item(documentId="ok", tags=["sensitivity:public", "region:global"], content="ok"),
        item(documentId="hr", tags=["hr-private"], content="hr"),
        item(documentId="draft", tags=["status:Draft"], content="draft"),
        item(documentId="own", tags=["ownerscope:team-x"], content="own"),
        item(documentId="loc", tags=["location:emea"], content="loc"),
        item(documentId="crm", sourceSystem="crm_catalog", content="crm"),
        item(documentId="blank", content="  "),
        item(documentId="notags", content="notags"),
    ]
    r, _ = oscar({"results": items})
    assert [c.id for c in r.search("q", top_k=8)] == ["ok", "notags"]
    assert dict(r.drops) == {
        "deny_tag": 2,
        "deny_tag_prefix": 2,
        "deny_source_system": 1,
        "empty_content": 1,
    }


def test_allow_tags_do_not_override_deny_tags() -> None:
    r, _ = oscar(
        {"results": [item(documentId="x", tags=["sensitivity:public", "intern"])]},
    )
    assert r.search("q", top_k=3) == []
    assert r.drops["deny_tag"] == 1


def test_require_tags_fails_closed() -> None:
    items = [item(documentId="t", tags=["sensitivity:public"], content="t"), item(documentId="n")]
    r, _ = oscar({"results": items}, require_tags=True)
    assert [c.id for c in r.search("q", top_k=3)] == ["t"]
    assert r.drops["missing_tags"] == 1


def test_stale_versions_dropped_then_ids_deduped() -> None:
    items = [
        item(documentId="old1", docId="D", chunkId=1, ingestedAt="2026-01-01", content="v1"),
        item(documentId="new1", docId="D", chunkId=1, ingestedAt="2026-06-01", content="v2"),
        item(documentId="old2", docId="D", chunkId=2, ingestedAt="2026-01-01", content="v3"),
        item(documentId="new3", docId="D", chunkId=3, ingestedAt="2026-06-01", content="v4"),
        item(documentId="new1", docId="D", chunkId=1, ingestedAt="2026-06-01", content="v2"),
        item(documentId="nodate", docId="D", chunkId=4, content="v5"),
        item(documentId="e1", docId="E", ingestedAt="2026-01-01", content="e"),
    ]
    r, _ = oscar({"results": items})
    ids = [c.id for c in r.search("q", top_k=7)]
    assert ids == ["new1", "new3", "nodate", "e1"]
    assert dict(r.drops) == {"stale_version": 2, "duplicate_id": 1}


def test_key_never_leaks() -> None:
    r, _ = oscar({"results": [item()]})
    r.search("q", top_k=1)
    assert KEY not in repr(r)
    assert KEY not in repr({k: v for k, v in vars(r).items() if k != "_transport"})
    assert KEY not in json.dumps(r.filled_fields) + repr(dict(r.drops))


def test_missing_key_error_names_the_variable_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OSCAR_RAG_API_KEY")
    r, _ = oscar({"results": []})
    with pytest.raises(Exception, match="OSCAR_RAG_API_KEY") as ei:
        r.search("q", top_k=1)
    assert KEY not in str(ei.value)


def test_transport_errors_do_not_echo_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    def boom(*a: Any, **k: Any) -> Any:
        raise urllib.error.URLError(f"cannot reach {KEY}")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    r = OscarRagRetriever(RetrieverConfig(backend="oscar_rag", url=URL))
    with pytest.raises(RetrieverError) as ei:
        r.search("q", top_k=1)
    assert KEY not in str(ei.value) and KEY not in repr(ei.value)


def test_bad_response_shape() -> None:
    r, _ = oscar({"nope": []})
    with pytest.raises(RetrieverError, match="results"):
        r.search("q", top_k=1)


def test_factory_by_config_only() -> None:
    m = make_retriever(RetrieverConfig(backend="multidoc2dial"), DOCS, index_version="v")
    assert isinstance(m, Multidoc2DialRetriever)
    o = make_retriever(RetrieverConfig(backend="oscar_rag", url=URL), None)
    assert isinstance(o, OscarRagRetriever)
    with pytest.raises(RetrieverError):
        make_retriever(RetrieverConfig(backend="multidoc2dial"), None)


def test_tags_match_case_insensitively() -> None:
    items = [
        item(documentId="a", tags=["HR-Private"], content="a"),
        item(documentId="b", tags=["Sensitivity:Internal"], content="b"),
        item(documentId="c", tags=["SENSITIVITY:PUBLIC"], content="c"),
    ]
    r, _ = oscar({"results": items})
    assert [c.id for c in r.search("q", top_k=3)] == ["c"]


def test_updated_at_rfc1123_converted_else_raw() -> None:
    items = [
        item(documentId="a", updatedAt="Tue, 03 Nov 2026 10:00:00 GMT", content="a"),
        item(documentId="b", updatedAt="2026-11-03", content="b"),
    ]
    r, _ = oscar({"results": items})
    a, b = r.search("q", top_k=3)
    assert a.last_updated == "2026-11-03T10:00:00+00:00" and b.last_updated == "2026-11-03"


def test_source_system_deny_is_casefolded() -> None:
    items = [
        item(documentId=str(i), sourceSystem=s)
        for i, s in enumerate(["crm_catalog", "CRM_Catalog", "Crm_CATALOG"])
    ]
    r, _ = oscar({"results": items})
    assert r.search("q", top_k=3) == []
    assert r.drops["deny_source_system"] == 3


def test_ingested_at_compares_instants_across_offsets() -> None:
    items = [
        item(documentId="old", docId="d", ingestedAt="2026-01-01T10:00:00+02:00", content="old"),
        item(documentId="new", docId="d", ingestedAt="2026-01-01T09:00:00+00:00", content="new"),
        item(documentId="naive", docId="n", ingestedAt="2026-01-01T09:00:00", content="naive"),
        item(documentId="naive2", docId="n", ingestedAt="2026-01-01T10:00:00+01:00", content="n2"),
    ]
    r, _ = oscar({"results": items})
    # 10:00+02:00 is 08:00Z (older than 09:00Z); naive counts as UTC, equal to 10:00+01:00
    assert [c.id for c in r.search("q", top_k=4)] == ["new", "naive", "naive2"]
    assert r.drops["stale_version"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"url": "ftp://x"},
        {"chunkId": -1},
        {"tags": ["a"], "title": None, "url": 5},
    ],
)
def test_malformed_item_is_dropped_not_fatal(bad: dict[str, Any]) -> None:
    r, _ = oscar({"results": [item(documentId="bad", **bad), item(documentId="ok", content="ok")]})
    assert [c.id for c in r.search("q", top_k=3)] == ["ok"]
    assert r.drops["malformed_item"] == 1


def test_doc_id_coerced_and_dates_normalised() -> None:
    items = [
        item(
            documentId="a",
            docId=123,
            ingestedAt="2026-01-01 10:00:00",
            updatedAt="Tue, 03 Nov 2026 10:00:00 GMT",
        ),
        item(documentId="b", updatedAt="yesterday", content="b"),
    ]
    r, _ = oscar({"results": items})
    a, b = r.search("q", top_k=3)
    assert (a.doc_id, a.ingested_at) == ("123", "2026-01-01T10:00:00")
    assert a.last_updated == "2026-11-03T10:00:00+00:00"
    assert b.last_updated is None and r.drops["bad_date"] == 1


def test_transport_refuses_redirects_and_keeps_the_key_home() -> None:
    import http.server
    import threading

    got: dict[str, Any] = {}

    class Target(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            got["key"] = self.headers.get("X-API-Key")
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a: Any) -> None:
            pass

    target = http.server.HTTPServer(("127.0.0.1", 0), Target)

    class Redirect(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/x")
            self.end_headers()

        def log_message(self, *a: Any) -> None:
            pass

    first = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
    for srv in (first, target):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(RetrieverError, match="HTTP 302") as ei:
            rt.urllib_transport(
                f"http://127.0.0.1:{first.server_port}/api/v1/rag/search/mop",
                {"X-API-Key": KEY},
                b"{}",
                5.0,
            )
    finally:
        first.shutdown()
        target.shutdown()
    assert got == {} and KEY not in str(ei.value)


def test_product_word_is_not_a_bm25_term() -> None:
    assert rt.tokenize("fee (product: DMV)") == ["fee", "dmv"]

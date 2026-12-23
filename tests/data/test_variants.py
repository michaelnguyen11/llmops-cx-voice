"""Variants stage: grounded / not_covered / small_talk rows, mix, refusal, files [G.4, G.8]."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from build_helpers import DATA
from build_helpers import PERSONA as PERSONA_PATH

from cx_voice.common.config import DataConfig
from cx_voice.common.rag_prompt import render_documents, template_info
from cx_voice.common.schemas import (
    GROUNDED_JSONL_KEYS,
    Conversation,
    EvalItem,
    Message,
    OPSDRow,
    RagChunk,
    RetrievalRecord,
    SFTRow,
    Turn,
)
from cx_voice.data import variants as vm
from cx_voice.data.format import MixError, load_persona, split_of
from cx_voice.data.grounded import GroundedResult, RetrieveReport, run_variants
from cx_voice.data.label import TRAIN_SPLIT
from cx_voice.data.link_targets import DROP_REASONS
from cx_voice.data.variants import (
    VariantReport,
    build_variants,
    is_generic_hold,
    is_small_talk_pair,
    plan_counts,
)

PERSONA = load_persona(PERSONA_PATH)
CLOCK: Callable[[], str] = lambda: "2026-12-09T10:00:00+00:00"  # noqa: E731
LONG = " with enough words to be a usable filler chunk for another domain of the corpus."


def make_cfg(
    *, test: float = 0.0, eval_: float = 0.0, seed: int = 42, **grounded: Any
) -> DataConfig:
    raw = json.loads(json.dumps(DATA))
    raw["split"] = {"test": test, "eval": eval_, "seed": seed}
    raw["sources"]["multidoc2dial"] = {
        "role": "grounded",
        "url": "https://example.com/md2d",
        "license": "Apache-2.0",
    }
    raw["grounded"] = {
        "docs_source": "multidoc2dial",
        "retriever": {"backend": "multidoc2dial", "top_k": 3},
        "filler_source": "abcd",
        **grounded,
    }
    return DataConfig.model_validate(raw)


def chunk(cid: str, domain: str = "ssa", text: str | None = None) -> RagChunk:
    return RagChunk(
        id=cid,
        doc_id=cid.split("#")[0],
        title=f"T {cid}",
        content=text or f"content of {cid}{LONG}",
        knowledge_domain=domain,
    )


def record(ids: Sequence[str]) -> dict[str, Any]:
    return RetrievalRecord(
        backend="multidoc2dial",
        index_version="abc",
        query="q",
        top_k=3,
        called_at=CLOCK(),
        retrieved_ids=list(ids),
    ).model_dump(mode="json", exclude_none=True)


def md_conv(
    cid: str,
    labels: dict[str, str] | None,
    *,
    reply: str = "You can apply online within ten days.",
    customer: str = "How do I apply for a new card?",
    claims: bool = True,
    all_supported: bool = True,
    split: str = "train",
    domain: str = "ssa",
    retrieved: Sequence[str] | None = None,
) -> Conversation:
    """One customer question and one agent reply (turn 1) with G.2 retrieval and G.3 labels."""
    ids = list(retrieved if retrieved is not None else (labels or {}))
    meta: dict[str, Any] = {
        "domain": domain,
        "assigned_split": split,
        "grounding": {"1": {"da": "respond_solution", "refs": [{"doc_id": f"{domain}doc"}]}},
        "retrieval": {"1": {"chunk_ids": ids, "gold_sections": [], "record": record(ids)}},
    }
    if labels is not None:
        meta["grounding_labels"] = {
            "1": {
                "chunks": labels,
                "has_factual_claims": claims,
                "all_claims_supported": all_supported,
                "unsupported_claims": [] if all_supported else ["x"],
            }
        }
    return Conversation(
        conversation_id=f"multidoc2dial:{cid}",
        source="multidoc2dial",
        license="Apache-2.0",
        language="en",
        intent=domain,
        turns=[Turn(role="customer", text=customer), Turn(role="agent", text=reply)],
        meta=meta,
    )


def abcd_conv(cid: str, customer: str, agent: str) -> Conversation:
    return Conversation(
        conversation_id=f"abcd:{cid}",
        source="abcd",
        license="MIT",
        language="en",
        turns=[Turn(role="customer", text=customer), Turn(role="agent", text=agent)],
        meta={},
    )


HOLDS = [
    "Let me check on that for you, one moment.",
    "Just a moment please while I look into this.",
    "Okay, give me a second to check.",
    "Sure, hold on a moment.",
]


CUSTOMER_BYE = ["thanks, that's all", "thank you", "ok thanks", "no, that's it", "great, thanks"]
AGENT_BYE = [
    "You're welcome. Have a great day!",
    "No problem, anything else?",
    "My pleasure!",
    "Glad I could help. Take care.",
    "Is there anything else I can help with?",
]


def abcd_pool(n_hold: int = 4, n_small: int = 4) -> list[Conversation]:
    out = [
        abcd_conv(f"h{i}", "I have a problem with this, can you help?", HOLDS[i % len(HOLDS)])
        for i in range(n_hold)
    ]
    out += [
        abcd_conv(f"s{i}", CUSTOMER_BYE[i % 5], AGENT_BYE[(i // 5) % 5]) for i in range(n_small)
    ]
    return out


class FakeRetriever:
    backend = "multidoc2dial"
    index_version = "abc"
    index_name: str | None = None
    access_mode: str | None = None

    def __init__(self, found: Sequence[RagChunk]) -> None:
        self.found = list(found)
        self.filled_fields: list[str] = []
        self.drops: Counter[str] = Counter()
        self.queries: list[str] = []

    def search(
        self, query: str, *, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[RagChunk]:
        self.queries.append(query)
        return self.found[:top_k]


GOV = [chunk("dmv1#1", "dmv"), chunk("dmv2#1", "dmv"), chunk("dmv3#1", "dmv")]


def chunks_for(
    convs: Sequence[Conversation], extra: Sequence[RagChunk] = ()
) -> dict[str, RagChunk]:
    out = {c.id: c for c in extra}
    for conv in convs:
        meta = conv.meta or {}
        dom = str(meta.get("domain"))
        for lab in (meta.get("grounding_labels") or {}).values():
            for cid in lab.get("chunks", {}):
                out.setdefault(cid, chunk(cid, dom))
        for ret in meta["retrieval"].values():
            for cid in ret["chunk_ids"]:
                out.setdefault(cid, chunk(cid, dom))
    return out


def build(
    md: Sequence[Conversation],
    abcd: Sequence[Conversation] = (),
    cfg: DataConfig | None = None,
    **kw: Any,
) -> vm.VariantsResult:
    cfg = cfg or make_cfg()
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1", "va2#1", "va3#1"])
    allc = [*md, filler]
    return build_variants(
        allc,
        abcd,
        chunks_for(allc),
        cfg,
        persona=PERSONA,
        retriever=kw.pop("retriever", FakeRetriever(GOV)),
        **kw,
    )


def candidates(conv: Conversation, cfg: DataConfig | None = None) -> list[vm.Candidate]:
    cfg = cfg or make_cfg()
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1", "va2#1"])
    chunks = chunks_for([conv, filler])
    fillers = vm._Fillers.build([conv, filler], chunks)
    return vm._md2d_candidates(conv, cfg, chunks, fillers, VariantReport(), None)


GOOD = {"s1": "supports", "p1": "partial", "i1": "irrelevant", "i2": "irrelevant"}


def free_nc(n: int, split: str = "train") -> list[Conversation]:
    """Turns that can only be not_covered rows (a claim the docs do not back)."""
    return [md_conv(f"n{k}", GOOD, all_supported=False, split=split) for k in range(n)]


# --- filters ---------------------------------------------------------------------------------


@pytest.mark.parametrize("text", HOLDS + ["I'll need to look into this further, one moment."])
def test_generic_hold_accepts(text: str) -> None:
    assert is_generic_hold(text)


@pytest.mark.parametrize(
    "text",
    [
        "Let me check your order status, one moment.",  # retail noun
        "Thank you Cindy, one moment please.",  # a name
        "One moment. May I have your full name?",  # a question asking for data
        "Let me check, it costs $20.",  # price / digits
        "Let me check example.com for you.",  # URL
        "Ok.",  # no hold phrasing, too short
        "Let me check that refund for you now please.",  # retail noun
    ],
)
def test_generic_hold_rejects(text: str) -> None:
    assert not is_generic_hold(text)


def test_small_talk_pair_rules() -> None:
    assert is_small_talk_pair("hi", "hi")
    assert is_small_talk_pair("ok thank you", "You're welcome. Anything else?")
    assert not is_small_talk_pair("yes", "Have a mortgage on the home?")
    assert not is_small_talk_pair(
        "Hey there", "No problem. Would you like to know about the retirement estimator?"
    )
    assert not is_small_talk_pair("How do I apply?", "Hi")  # the customer asks something
    assert not is_small_talk_pair("That's all", "Hi there, how can I help today?")  # greeting
    assert not is_small_talk_pair("thanks", "Thanks for shopping with us!")  # retail
    assert not is_small_talk_pair(None, "hi")


# --- grounded --------------------------------------------------------------------------------


def test_grounded_shows_supports_and_irrelevant_only() -> None:
    cands = candidates(md_conv("a", GOOD))
    g = next(c for c in cands if c.variant == "grounded")
    ids = [c.id for c in g.chunks]
    assert "s1" in ids and "p1" not in ids  # never a partial chunk
    assert set(ids) - {"s1"} <= {"i1", "i2"} and 1 <= len(ids) - 1 <= 2
    assert g.target == "You can apply online within ten days."  # the real reply, unchanged
    assert [ids[n - 1] for n in g.supports] == ["s1"]
    assert g.labels == [GOOD[i] for i in ids]
    assert g.record is not None and set(g.record.distractor_ids or []) == set(ids) - {"s1"}


@pytest.mark.parametrize(
    ("kw", "reason"),
    [
        ({"all_supported": False}, "unsupported_claims"),
        ({"claims": False}, "no_factual_claims"),
        ({"reply": "See ssa.gov for the form."}, "url_not_in_context"),  # no chunk has a url
        ({"reply": "Get a new card .s [25] Your card"}, "bracket_marker"),  # span-id artifact
        ({"reply": "x " * 600}, "too_long"),
    ],
)
def test_grounded_drops_never_pair_unsupported_answers(kw: dict[str, Any], reason: str) -> None:
    rep = VariantReport()
    conv = md_conv("a", GOOD, **kw)
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1"])
    chunks = chunks_for([conv, filler])
    cands = vm._md2d_candidates(
        conv, make_cfg(), chunks, vm._Fillers.build([conv, filler], chunks), rep, None
    )
    assert not any(c.variant == "grounded" for c in cands)
    assert rep.drops[f"grounded.{reason}"] == 1


URL = "https://www.ssa.gov/apply"


def _url_cands(reply: str) -> tuple[list[vm.Candidate], VariantReport]:
    """Candidates of a turn whose supports chunk ``s1`` has the url :data:`URL`."""
    rep = VariantReport()
    conv = md_conv("a", GOOD, reply=reply)
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1"])
    chunks = chunks_for([conv, filler])
    chunks["s1"] = chunks["s1"].model_copy(update={"url": URL})
    fillers = vm._Fillers.build([conv, filler], chunks)
    return vm._md2d_candidates(conv, make_cfg(), chunks, fillers, rep, None), rep


def test_grounded_prompt_marks_link_availability_but_never_shows_the_url() -> None:
    """Prompt v2 (ADR-018 amendment 5): ``link="yes"`` on a url-bearing chunk, no url text."""
    cands, _ = _url_cands("You can apply online.")
    g = next(c for c in cands if c.variant == "grounded")
    row = vm._sft(g, g.target or "")
    prompt = row.messages[-2].content
    assert URL not in prompt and 'link="yes"' in prompt


@pytest.mark.parametrize(
    ("reply", "target"),
    [
        (f"You can apply online at {URL}.", "You can apply online at {{link:N}}."),
        ("Apply at ssa.gov/apply.", "Apply at {{link:N}}."),  # the bare form of the chunk url
        (f"Apply at {URL}/ now.", "Apply at {{link:N}} now."),  # trailing slash is part of the URL
    ],
)
def test_url_of_a_shown_supporting_chunk_becomes_the_placeholder(reply: str, target: str) -> None:
    """Rule 1 (G.5): the URL is replaced by ``{{link:n}}``, nothing else changes."""
    cands, _ = _url_cands(reply)
    g = next(c for c in cands if c.variant == "grounded")
    n = g.supports[0]
    assert g.target == target.replace("{{link:N}}", "{{link:" + str(n) + "}}")
    assert g.link is not None and g.link.mapped == 1 and g.link.appended is None


def test_url_not_in_the_context_drops_the_grounded_row() -> None:
    cands, rep = _url_cands("Apply at https://www.ssa.gov/other.")
    assert not any(c.variant == "grounded" for c in cands)
    assert rep.drops["grounded.url_not_in_context"] == 1


def test_reply_without_url_gets_the_closing_line_when_the_main_chunk_is_linkable() -> None:
    cands, rep = _url_cands("You can apply online.")
    g = next(c for c in cands if c.variant == "grounded")
    assert g.link is not None and g.link.appended is not None and g.link.mapped == 0
    assert g.target is not None and g.target.startswith("You can apply online.\n")
    assert g.target.count("{{link:") == 1


def test_manifest_counts_urls_and_supports(tmp_path: Path) -> None:
    md = [*(md_conv(f"g{k}", GOOD) for k in range(6)), *free_nc(2)]
    kw = {"persona": PERSONA, "eval_version": 1, "retriever": FakeRetriever(GOV)}
    m = run_variants(make_cfg(), tmp_path, _grounded_result(md), abcd_pool(), pilot=True, **kw)
    assert m["urls"]["chunks_with_url"] == 0 and m["urls"]["chunks_shown"] > 0
    assert sum(m["urls"]["targets_with_url"].values()) == 0
    n_grounded = m["rows"][TRAIN_SPLIT]["grounded"]
    assert m["supports_per_grounded_row"][TRAIN_SPLIT] == {"1": n_grounded}
    assert "cite" not in m and m["chunks_with_bracket_numbers"] == 0
    metrics = vm.manifest_metrics(m)
    assert metrics["variants.urls.chunks_with_url"] == 0.0
    assert not any(k.startswith("cite.") for k in metrics)
    # ADR-018 amendment 5: linkable / not linkable, by link source, sum to chunks shown
    u = m["urls"]
    assert u["chunks_linkable"] + u["chunks_not_linkable"] == u["chunks_shown"]
    assert sum(u["chunks_by_link_source"].values()) == u["chunks_shown"]
    assert set(u["chunks_by_link_source"]) <= {"url", "source_page", "none"}
    assert metrics["variants.urls.chunks_linkable"] == float(u["chunks_linkable"])
    # G.5: the fixture chunks have no url and no linkable source, so nothing is appended
    lk = m["links"]
    all_grounded = sum(per.get("grounded", 0) for per in m["rows"].values())
    assert lk["mapped"] == 0 and lk["appended"] == 0 and all_grounded > 0
    assert lk["appended_by_phrase"] == {} and lk["rows_with_mapped_link"] == 0
    assert lk["main_not_linkable"] == all_grounded and lk["phrases"]
    assert lk["chunks_linkable"] == u["chunks_linkable"]
    assert set(lk["drops"]) == set(DROP_REASONS) and lk["phrases_sha256"]
    assert metrics["variants.links.main_not_linkable"] == float(all_grounded)
    assert metrics["variants.links.drop.url_not_in_context"] == 0.0


@pytest.mark.parametrize("persona", [None, {"version": "p1", "sha256": "ab" * 32}])
def test_grounded_manifest_records_the_persona(
    tmp_path: Path, persona: dict[str, str] | None
) -> None:
    """Task 3.6: ``persona_meta`` reaches ``grounded/manifest.json``; absent when not given."""
    md = [*(md_conv(f"g{k}", GOOD) for k in range(6)), *free_nc(2)]
    kw = {"persona": PERSONA, "eval_version": 1, "retriever": FakeRetriever(GOV)}
    m = run_variants(
        make_cfg(), tmp_path, _grounded_result(md), abcd_pool(), pilot=True,
        persona_meta=persona, **kw,
    )  # fmt: skip
    written = json.loads((tmp_path / vm.GROUNDED_MANIFEST).read_text())
    if persona is None:
        assert "persona" not in m and "persona" not in written
    else:
        assert m["persona"] == written["persona"] == persona


def test_grounded_without_supports_is_dropped() -> None:
    cands = candidates(md_conv("a", {"p1": "partial", "i1": "irrelevant"}))
    assert not any(c.variant == "grounded" for c in cands)


def test_grounded_tops_up_with_cross_domain_fillers() -> None:
    cands = candidates(md_conv("a", {"s1": "supports", "p1": "partial"}))
    g = next(c for c in cands if c.variant == "grounded")
    others = [c for c in g.chunks if c.id != "s1"]
    assert g.filler and others and all(c.knowledge_domain == "va" for c in others)


def test_shuffle_is_seeded_and_deterministic() -> None:
    labels = {"s1": "supports", "s2": "supports", "i1": "irrelevant", "i2": "irrelevant"}

    def order(seed: int) -> list[list[str]]:
        cfg = make_cfg(seed=seed)
        return [
            [c.id for c in x.chunks]
            for k in range(8)
            for x in candidates(md_conv(f"c{k}", labels), cfg)
            if x.variant == "grounded"
        ]

    assert order(1) == order(1)
    assert order(1) != order(2)


# --- not_covered ----------------------------------------------------------------------------


def test_not_covered_removes_supports_and_partial() -> None:
    nc = next(c for c in candidates(md_conv("a", GOOD)) if c.variant == "not_covered")
    ids = {c.id for c in nc.chunks}
    assert ids <= {"i1", "i2"} and ids
    assert nc.record is not None and nc.record.removed_ids == ["s1", "p1"]
    assert nc.target is None  # a hold text is assigned after selection


def test_not_covered_fallback_when_nothing_is_irrelevant() -> None:
    nc = next(
        c
        for c in candidates(md_conv("a", {"s1": "supports", "p1": "partial"}))
        if c.variant == "not_covered"
    )
    assert nc.filler and all(c.knowledge_domain == "va" for c in nc.chunks)
    assert nc.record is not None
    assert set(nc.record.distractor_ids or []) == {c.id for c in nc.chunks}


def test_not_covered_target_is_a_real_filler_hold_turn() -> None:
    # unsupported claims: no grounded row, but a not_covered one (the docs are swapped out)
    free = [
        md_conv(f"n{k}", {"s1": "supports", "i1": "irrelevant"}, all_supported=False)
        for k in range(3)
    ]
    res = build([*free, *(md_conv(f"g{k}", GOOD) for k in range(12))], abcd_pool())
    nc = [r for r in res.sft_train if r.variant == "not_covered" and r.source == "multidoc2dial"]
    assert {r.id for r in nc} >= {c.conversation_id + "#1" for c in free}  # free turns first
    for r in nc:
        assert r.messages[-1].content in HOLDS
        assert {c.id for c in r.rag_context or []} <= {"i1", "i2"}
        assert r.retrieval is not None and "s1" in (r.retrieval.removed_ids or [])
        assert res.report.hold_sources[r.id].startswith("abcd:h")


def test_hold_reuse_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vm, "MAX_HOLD_REUSE", 1)
    pool = vm._HoldPool([("a", "abcd:1#1"), ("b", "abcd:2#1")])
    got = [pool.assign(42, f"r{k}") for k in range(3)]
    assert sorted(g[0] for g in got[:2] if g) == ["a", "b"] and got[2] is None


def test_filler_native_not_covered_uses_retrieved_gov_chunks() -> None:
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), *free_nc(7)]
    ret = FakeRetriever(GOV)
    res = build(md, abcd_pool(n_hold=8, n_small=20), retriever=ret)
    ab = [r for r in res.sft_train if r.variant == "not_covered" and r.source == "abcd"]
    assert ab and ret.queries
    for r in ab:
        assert [c.id for c in r.rag_context or []] == [c.id for c in GOV]
        assert r.retrieval is not None and r.retrieval.retrieved_ids == [c.id for c in GOV]
        assert r.retrieval.called_at == CLOCK()  # the retrieve stage's time, not the wall clock
        assert r.messages[-1].content in HOLDS


def test_not_covered_domain_mix_is_mostly_md2d() -> None:
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), *free_nc(7)]
    res = build(md, abcd_pool(n_hold=20, n_small=20))
    nc = Counter(r.source for r in res.sft_train if r.variant == "not_covered")
    assert nc["abcd"] > 0
    assert nc["multidoc2dial"] / sum(nc.values()) >= vm.NC_MD2D_MIN_SHARE


# --- small talk ------------------------------------------------------------------------------


def test_small_talk_rows_have_no_context() -> None:
    md = [md_conv(f"g{k}", GOOD) for k in range(30)]
    md.append(md_conv("st", None, customer="hi", reply="hi"))
    res = build(md, abcd_pool(n_small=20))
    st = [r for r in res.sft_train if r.variant == "small_talk"]
    assert st and {r.source for r in st} == {"multidoc2dial", "abcd"}
    for r in st:
        assert r.rag_context == [] and r.retrieval is None
        assert "<documents>" not in r.messages[-2].content


# --- mix and refusal -------------------------------------------------------------------------


def test_plan_counts_never_trims_grounded() -> None:
    w = {"grounded": 0.6, "not_covered": 0.2, "small_talk": 0.2}
    # small talk is scarce: grounded stays whole, small talk is short of its target
    p = plan_counts(grounded=100, nc_md2d=5, nc_filler=100, small_talk=10, weights=w)
    assert p.grounded == 100 and p.target_small_talk == 33 and p.small_talk == 10
    # not_covered target 33: 5 MultiDoc2Dial rows allow 2 ABCD rows (5 / 7 >= 0.7)
    assert p.target_not_covered == 33 and (p.nc_md2d, p.nc_filler) == (5, 2)
    q = plan_counts(grounded=100, nc_md2d=50, nc_filler=100, small_talk=100, weights=w)
    assert (q.grounded, q.nc_md2d, q.nc_filler, q.small_talk) == (100, 33, 0, 33)
    r = plan_counts(grounded=100, nc_md2d=20, nc_filler=100, small_talk=100, weights=w)
    assert (r.nc_md2d, r.nc_filler) == (20, 8) and r.nc_md2d / (r.nc_md2d + r.nc_filler) >= 0.7
    assert plan_counts(grounded=0, nc_md2d=9, nc_filler=9, small_talk=9, weights=w) == vm.Plan(
        0, 0, 0, 0, 0, 0
    )
    with pytest.raises(ValueError, match="grounded"):
        plan_counts(grounded=1, nc_md2d=1, nc_filler=1, small_talk=1, weights={"small_talk": 1})


def test_manifest_shows_planned_vs_realised(tmp_path: Path) -> None:
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), *free_nc(7)]
    kw = {"persona": PERSONA, "eval_version": 1, "retriever": FakeRetriever(GOV)}
    m = run_variants(make_cfg(), tmp_path, _grounded_result(md), abcd_pool(8, 4), pilot=True, **kw)
    train = m["mix"]["train"]
    assert train["grounded"]["planned"] == train["grounded"]["realised"] == 30
    assert train["not_covered"]["target"] == 10 and train["not_covered"]["planned"] == 10
    st = train["small_talk"]
    assert st["target"] == 10 and st["available"] == 4 and st["planned"] == 4
    assert st["shortfall"] == 6 and st["realised_share"] == pytest.approx(4 / 44)
    assert m["drops"].get("grounded.ratio_trim", 0) == 0


def test_ratio_trim_is_counted() -> None:
    md = [md_conv(f"g{k}", GOOD) for k in range(6)]
    res = build(md, abcd_pool(n_hold=4, n_small=30))
    rows = Counter(r.variant for r in res.sft_train)
    assert rows["small_talk"] <= round(0.2 * sum(rows.values()) + 1)
    assert res.report.drops["small_talk.ratio_trim"] > 0


def _grounded_result(md: Sequence[Conversation]) -> GroundedResult:
    return GroundedResult(
        list(md), chunks_for(md, [chunk("va1#1", "va")]), RetrieveReport(), "k", True
    )


def test_min_grounded_share_refuses_a_full_build(tmp_path: Path) -> None:
    md = [md_conv(f"g{k}", GOOD) for k in range(3)]
    md += [md_conv(f"u{k}", None) for k in range(40)]  # unlabelled: eligible, no rows
    md += [md_conv(f"d{k}", None, split="test") for k in range(40)]  # test: not labelled
    cfg = make_cfg(min_grounded_share=0.5)
    kw = {"persona": PERSONA, "eval_version": 1, "retriever": FakeRetriever(GOV)}
    with pytest.raises(MixError, match="min_grounded_share"):
        run_variants(cfg, tmp_path, _grounded_result(md), abcd_pool(), pilot=False, **kw)
    notes: list[str] = []
    m = run_variants(
        cfg, tmp_path, _grounded_result(md), abcd_pool(), pilot=True, note=notes.append, **kw
    )
    gs = m["grounded_share"]
    assert any("WARNING" in n for n in notes) and not gs["ok"]
    # supply over TRAIN only (test is not labelled), re-checked after option (a): 3 candidates,
    # 1 converted to not_covered -> 2 / 43 eligible train turns
    assert gs["splits"] == ["train"] and gs["eligible_turns"] == 43
    assert gs["grounded_supply_before_conversion"] == 3 and m["converted"]["planned"] == 1
    assert gs["grounded_supply"] == 2 and gs["share"] == pytest.approx(2 / 43)
    assert gs["eligible_by_split"]["test"] == 40
    assert gs["projected_share"] == pytest.approx(2 / 3)  # of 3 labelled eligible turns


def test_share_counts_supply() -> None:
    md = [*(md_conv(f"g{k}", GOOD) for k in range(6)), *free_nc(2)]  # no conversion needed
    rep = build(md, abcd_pool()).report
    assert rep.grounded_supply == 6 and rep.grounded_rows == 6 and not rep.converted
    assert rep.share == pytest.approx(6 / 9)  # + 2 not_covered turns + the filler conversation


# --- rows and files --------------------------------------------------------------------------


def test_opsd_teacher_prompt_contains_the_docs() -> None:
    res = build([md_conv(f"g{k}", GOOD) for k in range(6)], abcd_pool())
    g = [r for r in res.opsd_voice if r.variant == "grounded"]
    assert g
    for r in g:
        docs = render_documents(r.rag_context or [])
        assert docs in r.messages[-1].content and docs in (r.teacher_prompt or "")
        assert PERSONA.strip().splitlines()[0] in (r.teacher_prompt or "")
        assert r.teacher_id == "voice"


def test_eval_items_map_expected_behavior() -> None:
    cfg = make_cfg(eval_=0.999)  # every ABCD conversation lands in eval
    abcd = [c for c in abcd_pool(n_hold=8, n_small=8) if split_of(c, cfg.split) == "eval"]
    md = [md_conv(f"g{k}", GOOD, split="eval") for k in range(12)]
    md += free_nc(3, split="eval")
    md.append(md_conv("st", None, split="eval", customer="hi", reply="hi"))
    md.append(md_conv("u", None, split="eval"))  # unlabelled eval turn: skipped, counted
    res = build(md, abcd, cfg)
    assert not res.sft_train and res.eval_items
    by = {i.expected_behavior for i in res.eval_items}
    assert by == {"answer", "abstain", "small_talk"}
    for i in res.eval_items:
        assert i.kind == "voice" and i.context[-1].role == "user"
        assert (i.expected_behavior == "small_talk") == (i.rag_context == [])
    assert res.report.drops["md2d.no_label"] == 2  # "u" and the (train) filler conversation


def test_label_failed_vs_no_label() -> None:
    rep = VariantReport()
    conv = md_conv("a", None)
    chunks = chunks_for([conv])
    sent = {(conv.conversation_id, 1)}
    vm._md2d_candidates(conv, make_cfg(), chunks, vm._Fillers.build([conv], chunks), rep, sent)
    assert rep.drops["md2d.label_failed"] == 1 and rep.drops["md2d.no_label"] == 0


def test_files_have_uniform_keys_and_are_deterministic(tmp_path: Path) -> None:
    """A rebuild is byte-identical with no injected clock (ABCD retrieval included)."""
    md = [*(md_conv(f"g{k}", GOOD) for k in range(12)), *free_nc(3)]
    md.append(md_conv("st", None, customer="hi", reply="hi"))
    cfg = make_cfg()

    def run(out: Path) -> dict[str, Any]:
        return run_variants(
            cfg,
            out,
            _grounded_result(md),
            abcd_pool(),
            persona=PERSONA,
            eval_version=1,
            retriever=FakeRetriever(GOV),
            pilot=True,
        )

    m1, m2 = run(tmp_path / "a"), run(tmp_path / "b")
    assert m1["files"] == m2["files"] and m1["template"] == template_info()
    assert m1["origin_variant"]["train"]["filler"]["not_covered"] >= 1
    for name in m1["files"]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert (tmp_path / "a" / vm.GROUNDED_MANIFEST).read_bytes() == (
        tmp_path / "b" / vm.GROUNDED_MANIFEST
    ).read_bytes()
    for name, model in (
        (vm.GROUNDED_SFT_TRAIN, SFTRow),
        (vm.GROUNDED_OPSD_VOICE, OPSDRow),
    ):
        lines = (tmp_path / "a" / name).read_text().splitlines()
        assert lines
        keys = {frozenset(json.loads(ln)) for ln in lines}
        assert len(keys) == 1
        assert set(GROUNDED_JSONL_KEYS[model]) <= next(iter(keys))
        for ln in lines:
            row = json.loads(ln)
            assert isinstance(row["rag_context"], str) and isinstance(row["retrieval"], str)
            model.model_validate_json(ln)
    assert (tmp_path / "a" / vm.grounded_eval_path(1)).exists()
    assert json.loads((tmp_path / "a" / vm.GROUNDED_MANIFEST).read_text())["rows"]["train"]
    _ = EvalItem  # eval file shape is covered by test_eval_items_map_expected_behavior


def test_chunk_text_with_brackets_is_accepted() -> None:
    conv = md_conv("a", GOOD)
    chunks = chunks_for([conv])
    chunks["i1"] = chunk("i1", text="Contact your nearest office [1] to find out [10] more" + LONG)
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1"])
    chunks.update(chunks_for([filler]))
    res = build_variants(
        [conv, filler],
        [],
        chunks,
        make_cfg(),
        persona=PERSONA,
        retriever=FakeRetriever(GOV),
    )
    cands = vm._md2d_candidates(
        conv, make_cfg(), chunks, vm._Fillers.build([conv, filler], chunks), VariantReport(), None
    )
    g = next(c for c in cands if c.variant == "grounded")
    vm._sft(g, g.target or "")  # validates: chunk content may hold bracketed numbers
    assert res.report is not None


def test_report_renders_every_section(tmp_path: Path) -> None:
    from cx_voice.data.grounded_report import write_report

    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), *free_nc(7)]
    md.append(md_conv("st", None, customer="hi", reply="hi"))
    kw = {"persona": PERSONA, "eval_version": 1, "retriever": FakeRetriever(GOV)}
    run_variants(make_cfg(), tmp_path, _grounded_result(md), abcd_pool(8, 20), pilot=True, **kw)
    text = write_report(tmp_path, tmp_path / "r.md", notes=["sample"]).read_text()
    for head in (
        "PROVISIONAL",
        "## Rows by split and variant",
        "## Domain x variant",
        "## Drops by reason",
        "## Domain-shortcut checks",
        "## Hold-text reuse",
        "## min_grounded_share",
        "## Planned vs realised",
        "## Small-talk supply",
        "Converted grounded-eligible turns (option (a))",
        "### grounded",
        "### not_covered",
        "### small_talk",
        "## Train/serve gap",
        "doc_id overlap",
        "/search/mop",
    ):
        assert head in text
    assert "<documents>" in text
    assert "target = filler hold turn `abcd:h" in text and "Apache-2.0 AND MIT" in text


# --- owner decisions on PR #39 ---------------------------------------------------------------


def _nc(conv: Conversation, chunks: dict[str, RagChunk] | None = None) -> tuple[Any, VariantReport]:
    rep = VariantReport()
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1", "va2#1"])
    allc = chunks_for([conv, filler]) if chunks is None else {**chunks_for([filler]), **chunks}
    cands = vm._md2d_candidates(
        conv, make_cfg(), allc, vm._Fillers.build([conv, filler], allc), rep, None
    )
    return next((c for c in cands if c.variant == "not_covered"), None), rep


def test_not_covered_skips_irrelevant_chunks_of_an_answering_article() -> None:
    conv = md_conv("a", {"docA#1": "supports", "docA#2": "irrelevant", "docB#1": "irrelevant"})
    nc, rep = _nc(conv)
    assert nc is not None and [c.id for c in nc.chunks] == ["docB#1"]  # docA holds the answer
    assert rep.chunk_filters["not_covered.irrelevant_same_doc.turns"] == 1
    assert rep.chunk_filters["not_covered.irrelevant_same_doc.chunks"] == 1
    assert not any("same_doc" in k for k in rep.drops)  # the row is still built: not a drop


def test_not_covered_skips_gold_articles_and_falls_back() -> None:
    conv = md_conv("a", {"s1#1": "supports", "golddoc#3": "irrelevant"})
    (conv.meta or {})["grounding"]["1"]["refs"] = [{"doc_id": "golddoc"}]
    nc, _ = _nc(conv)
    assert nc is not None and nc.filler
    assert all(c.knowledge_domain == "va" for c in nc.chunks)


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ("ok thanks", False),
        ("Yes, unfortunately.", False),
        ("Yes, everything is updated.", False),
        ("what about other benefits for family?", True),
        ("I need to renew my license", True),
        ("Tell me about the fees", True),
        ("but what would be the requirements", True),
    ],
)
def test_is_request(text: str, ok: bool) -> None:
    assert vm.is_request(text) is ok


def test_not_covered_needs_a_request() -> None:
    nc, rep = _nc(md_conv("a", GOOD, customer="Yes, everything is updated."))
    assert nc is None and rep.drops["not_covered.nc_not_a_request"] == 1


def test_not_covered_md2d_rows_carry_both_licences() -> None:
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), *free_nc(7)]
    res = build(md, abcd_pool(n_hold=8, n_small=20))
    by = {(r.variant, r.source, r.license) for r in res.sft_train}
    assert ("not_covered", "multidoc2dial", "Apache-2.0 AND MIT") in by
    assert ("grounded", "multidoc2dial", "Apache-2.0") in by
    assert ("not_covered", "abcd", "MIT") in by
    assert all(
        r.license == "Apache-2.0 AND MIT"
        for r in res.sft_train
        if r.variant == "not_covered" and r.source == "multidoc2dial"
    )


def test_only_turns_with_a_not_covered_twin_are_converted() -> None:
    md = [md_conv(f"g{k}", GOOD, customer="Yes, everything is updated.") for k in range(20)]
    md += [md_conv(f"q{k}", GOOD) for k in range(3)]
    res = build(md, abcd_pool(n_hold=8, n_small=20))  # used to raise KeyError
    rows = Counter((r.variant, r.source) for r in res.sft_train)
    # a non-request customer turn has no not_covered twin: only the 3 "q" turns can convert
    nc = [r for r in res.sft_train if r.variant == "not_covered" and r.source == "multidoc2dial"]
    assert {r.id for r in nc} == {f"multidoc2dial:q{k}#1" for k in range(3)}
    assert rows[("grounded", "multidoc2dial")] == 20  # trimmed only by the converted turns
    assert res.report.mix()["train"]["not_covered"]["shortfall"] > 0  # visible, not hidden


# --- architect review fixes (B1, B2, S1-S3, nits) ---------------------------------------------


def test_macro_greetings_are_small_talk_targets_only() -> None:
    conv = abcd_conv("m1", "thank you", "You're welcome. Have a great day!")
    hold = abcd_conv("m2", "Can you help me with this?", HOLDS[0])
    conv, hold = (c.model_copy(update={"meta": {"macro_turns": [1]}}) for c in (conv, hold))
    rep = VariantReport()
    st, holds = vm._filler_candidates(conv, make_cfg(), rep)
    assert [c.variant for c in st] == ["small_talk"] and st[0].macro and not holds
    nc, holds2 = vm._filler_candidates(hold, make_cfg(), rep)
    assert not nc and not holds2 and rep.drops["filler.macro_target"] == 1
    assert sum(rep.macro_small_talk.values()) == 1


def test_small_talk_supply_table() -> None:
    st = [
        vm._cand("small_talk", abcd_conv(f"x{k}", "thanks", "My pleasure!"), 1, "train", [], "t")
        for k in range(30)
    ]
    for c in st:
        c.prompt = [vm.Message(role="user", content="thanks")]
    st[0].macro = True
    sup = vm.small_talk_supply(st, 42)
    assert sup["raw"] == 30 and sup["raw_no_macro"] == 29
    assert (sup["cap3"], sup["cap10"], sup["cap25"]) == (3, 10, 25)


def test_filler_not_covered_needs_a_request() -> None:
    rep = VariantReport()
    conv = abcd_conv("r", "Yes, everything is updated.", HOLDS[0])
    cands, holds = vm._filler_candidates(conv, make_cfg(), rep)
    assert not cands and holds  # still a hold text for MultiDoc2Dial rows
    assert rep.drops["not_covered.filler_not_a_request"] == 1


def test_filler_hold_after_an_action_result_is_counted_not_used() -> None:
    rep = VariantReport()
    conv = abcd_conv("t", "Can you check my order?", HOLDS[0])
    conv.turns.insert(1, Turn(role="tool", text="Order found."))
    cands, holds = vm._filler_candidates(conv, make_cfg(), rep)
    assert not cands and holds
    assert rep.drops["not_covered.filler_prompt_not_on_customer"] == 1


def test_missing_supports_chunk_drops_the_grounded_row_and_bans_its_article() -> None:
    conv = md_conv("a", {"docS#1": "supports", "docS#2": "irrelevant", "docB#1": "irrelevant"})
    chunks = chunks_for([conv])
    del chunks["docS#1"]
    rep = VariantReport()
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1"])
    allc = {**chunks_for([filler]), **chunks}
    cands = vm._md2d_candidates(conv, make_cfg(), allc, vm._Fillers.build([conv], allc), rep, None)
    assert not any(c.variant == "grounded" for c in cands)
    assert rep.drops["grounded.supports_missing"] == 1
    nc = next(c for c in cands if c.variant == "not_covered")
    assert [c.id for c in nc.chunks] == ["docB#1"]  # docS banned by its id prefix


def test_full_build_skips_an_empty_eval_file(tmp_path: Path) -> None:
    md = [md_conv(f"g{k}", GOOD) for k in range(6)]
    notes: list[str] = []
    m = run_variants(
        make_cfg(),
        tmp_path,
        _grounded_result(md),
        abcd_pool(),
        persona=PERSONA,
        eval_version=1,
        retriever=FakeRetriever(GOV),
        pilot=False,
        note=notes.append,
    )
    name = vm.grounded_eval_path(1)
    assert not (tmp_path / name).exists() and name not in m["files"]
    assert m["skipped_files"] == {name: vm.SKIP_EMPTY_EVAL}
    assert any("not written or frozen" in n for n in notes)
    assert vm.manifest_metrics(m)["variants.skipped_files"] == 1.0


def test_hold_pool_texts_never_cross_splits() -> None:
    cfg = make_cfg(test=0.3, eval_=0.3)
    convs = [
        abcd_conv(f"h{k}", "Can you help?", f"Let me check that, one moment {'.' * k}")
        for k in range(40)
    ]
    holds: dict[str, list[tuple[str, str]]] = {}
    for c in convs:
        _, hs = vm._filler_candidates(c, cfg, VariantReport())
        holds.setdefault(split_of(c, cfg.split), []).extend(hs)
    pools = vm._hold_pools(holds)
    assert len(pools) == 3
    by_id = {c.conversation_id: split_of(c, cfg.split) for c in convs}
    texts = {s: {t for t, _ in p.texts} for s, p in pools.items()}
    for split, pool in pools.items():
        assert all(by_id[src.rsplit("#", 1)[0]] == split for _, src in pool.texts)
        for other, t in texts.items():
            assert other == split or not (t & texts[split])


def test_label_splits_are_checked() -> None:
    from cx_voice.data import cli_ops

    opts = cli_ops.BuildOptions
    p = Path("x.yaml")
    check = cli_ops._check_options
    assert "--no-publish" in (check(opts(p, label_limit=5)) or "")
    assert check(opts(p, no_publish=True, label_limit=5)) is None
    assert check(opts(p, label_all=True)) is None  # a full label run may publish (no cite stage)
    assert "--label-splits" in (check(opts(p, no_publish=True, label_splits=("validation",))) or "")
    assert check(opts(p, no_publish=True, label_splits=("train", "train"))) is not None
    assert check(opts(p, no_publish=True, label_splits=("train", "test", "eval"))) is None
    g = make_cfg()
    assert "--no-label" in (
        cli_ops.label_guard(g, opts(p, no_label=True, label_splits=("test",))) or ""
    )
    from cx_voice.common.env import Settings

    s = Settings.model_construct(cxv_cache_dir=Path("/c"))
    name = lambda **kw: cli_ops.local_dir(s, opts(p, **kw), "h", g).name  # noqa: E731
    assert "-label3-t" in name(label_limit=3)  # grounded cfg: template token last (G.5)
    # legacy name in the dir (shim, task 1.6; tests/data/test_split_rename.py)
    assert "-lstrain+dev-t" in name(label_splits=("train", "test"))


def test_opsd_rows_over_the_length_guard_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    md = [md_conv(f"g{k}", GOOD) for k in range(6)]
    full = build(md, abcd_pool())
    longest = max(vm.opsd_chars(r) for r in full.opsd_voice if r.variant == "grounded")
    assert longest <= vm.MAX_OPSD_CHARS
    monkeypatch.setattr(vm, "MAX_OPSD_CHARS", longest - 1)
    res = build(md, abcd_pool())
    assert res.report.drops["grounded.opsd_too_long"] >= 1
    assert len(res.opsd_voice) < len(full.opsd_voice)
    assert len(res.sft_train) == len(full.sft_train)  # SFT rows are not guarded
    assert all(vm.opsd_chars(r) <= longest - 1 for r in res.opsd_voice)
    assert vm.MAX_DOCS_CHARS == 8000


# --- option (a): convert grounded-eligible turns (owner decision 2026-12-10) -------------------


def test_plan_counts_converts_to_meet_the_not_covered_target() -> None:
    w = {"grounded": 0.6, "not_covered": 0.2, "small_talk": 0.2}
    p = plan_counts(grounded=100, nc_md2d=5, nc_filler=100, small_talk=100, weights=w, movable=90)
    nc = p.nc_md2d + p.converted + p.nc_filler
    assert p.grounded == 100 - p.converted and nc == p.target_not_covered
    assert p.target_not_covered == round((100 - p.converted) / 3)
    assert (p.nc_md2d + p.converted) / nc >= vm.NC_MD2D_MIN_SHARE
    assert p.nc_filler <= nc - math.ceil(0.7 * nc)  # ABCD fills at most its 30%
    # the smallest conversion: one fewer would miss the target
    q = plan_counts(
        grounded=100, nc_md2d=5, nc_filler=100, small_talk=100, weights=w, movable=p.converted - 1
    )
    assert q.nc_md2d + q.converted + q.nc_filler < q.target_not_covered
    # enough free MultiDoc2Dial turns: nothing converted
    r = plan_counts(grounded=100, nc_md2d=40, nc_filler=0, small_talk=0, weights=w, movable=90)
    assert r.converted == 0 and r.grounded == 100


def test_allocate_by_domain_is_proportional_and_capped() -> None:
    assert vm.allocate_by_domain(9, {"a": 60, "b": 30, "c": 10}, {"a": 99, "b": 99, "c": 99}) == {
        "a": 5,
        "b": 3,
        "c": 1,
    }
    got = vm.allocate_by_domain(9, {"a": 60, "b": 30, "c": 10}, {"a": 2, "b": 99, "c": 99})
    assert got["a"] == 2 and sum(got.values()) == 9
    assert sum(vm.allocate_by_domain(50, {"a": 1, "b": 1}, {"a": 3, "b": 4}).values()) == 7


def _option_a_pool() -> list[Conversation]:
    md = [md_conv(f"s{k}", GOOD, domain="ssa") for k in range(40)]
    md += [md_conv(f"d{k}", GOOD, domain="dmv") for k in range(20)]
    return md


def test_converted_rows_meet_the_target_without_supporting_chunks() -> None:
    res = build(_option_a_pool(), abcd_pool(n_hold=8, n_small=40))
    rep = res.report
    rows = Counter(r.variant for r in res.sft_train)
    conv = sum(rep.converted.values())
    assert conv > 0 and rows["grounded"] == 60 - conv  # trimmed only by conversion
    assert rows["not_covered"] == rep.targets[("train", "not_covered")]
    src = Counter(r.source for r in res.sft_train if r.variant == "not_covered")
    assert src["multidoc2dial"] / sum(src.values()) >= vm.NC_MD2D_MIN_SHARE and src["abcd"] > 0
    md_nc = [r for r in res.sft_train if r.variant == "not_covered" and r.source != "abcd"]
    assert len(md_nc) == conv
    for r in md_nc:
        ids = {c.id for c in r.rag_context or []}
        assert not ids & {"s1", "p1"}  # no supporting or partial chunk is shown
        assert r.retrieval is not None and {"s1", "p1"} <= set(r.retrieval.removed_ids or [])
        assert r.messages[-1].content in HOLDS  # an ABCD hold turn, never the real answer
    # spread over domains in proportion to grounded supply (40 ssa : 20 dmv)
    by = dict(rep.converted)
    assert by[("train", "ssa")] - 2 * by[("train", "dmv")] in (-1, 0, 1, 2)
    m = rep.as_dict()
    assert m["converted"]["planned_by_split_domain"]["train"] == {
        "dmv": by[("train", "dmv")],
        "ssa": by[("train", "ssa")],
    }
    assert m["mix"]["train"]["not_covered"]["converted"] == conv


def test_conversion_is_seeded_and_deterministic() -> None:
    def picks(seed: int) -> list[str]:
        res = build(_option_a_pool(), abcd_pool(n_hold=8, n_small=40), cfg=make_cfg(seed=seed))
        return sorted(
            r.id for r in res.sft_train if r.variant == "not_covered" and r.source != "abcd"
        )

    assert picks(1) == picks(1) and picks(1) != picks(2)


# --- G.4 follow-ups: filler-only preference, answer already in the conversation ---------------

NO_IRR = {"s1": "supports", "p1": "partial"}  # no in-domain irrelevant chunk: fillers are used


def _with_history(conv: Conversation, earlier_agent: str) -> Conversation:
    """Prefix ``conv`` with one exchange whose agent turn is ``earlier_agent`` (turn keys +2)."""
    meta = dict(conv.meta or {})
    for key in ("grounding", "retrieval", "grounding_labels"):
        meta[key] = {str(int(k) + 2): v for k, v in meta[key].items()}
    pre = [Turn(role="customer", text="Hello there"), Turn(role="agent", text=earlier_agent)]
    return conv.model_copy(update={"turns": [*pre, *conv.turns], "meta": meta})


def test_conversion_prefers_turns_with_a_same_domain_chunk() -> None:
    md = [md_conv(f"s{k}", GOOD, domain="ssa") for k in range(20)]
    md += [md_conv(f"f{k}", NO_IRR, domain="ssa") for k in range(20)]
    md += [md_conv(f"d{k}", GOOD, domain="dmv") for k in range(20)]
    res = build(md, abcd_pool(n_hold=8, n_small=40))
    rep = res.report
    conv = sum(rep.converted.values())
    assert 0 < conv < 40
    ids = {r.id for r in res.sft_train if r.variant == "not_covered" and r.source != "abcd"}
    assert len(ids) == conv
    assert not any(i.startswith("multidoc2dial:f") for i in ids)  # enough non-filler turns
    fo = rep.as_dict()["converted"]["filler_only"]
    assert fo["converted_filler_rows"] == 0 and fo["converted_share"] == 0.0
    assert fo["grounded_rows"] == sum(1 for r in res.sft_train if r.variant == "grounded")


def test_filler_only_turns_convert_when_nothing_else_is_left() -> None:
    md = [md_conv(f"f{k}", NO_IRR, domain="ssa") for k in range(20)]
    res = build(md, abcd_pool(n_hold=8, n_small=40))
    fo = res.report.as_dict()["converted"]["filler_only"]
    assert fo["converted_rows"] > 0 and fo["converted_share"] == 1.0


def test_answer_in_context_turns_are_not_converted() -> None:
    said = "You can apply online within ten days"
    md = [_with_history(md_conv(f"h{k}", GOOD, domain="ssa"), said) for k in range(20)]
    md += [md_conv(f"s{k}", GOOD, domain="ssa") for k in range(20)]
    res = build(md, abcd_pool(n_hold=8, n_small=40))
    ids = {r.id for r in res.sft_train if r.variant == "not_covered" and r.source != "abcd"}
    assert ids and not any(i.startswith("multidoc2dial:h") for i in ids)
    m = res.report.as_dict()
    assert m["converted"]["answer_in_context_excluded"] == {"train": 20}
    assert m["converted"]["convertible_by_split"]["train"] == 20
    # they stay grounded rows
    gr = {r.id for r in res.sft_train if r.variant == "grounded"}
    assert all(f"multidoc2dial:h{k}#3" in gr for k in range(20))


def test_history_recall_uses_content_words_of_agent_turns_only() -> None:
    conv = _with_history(md_conv("x", GOOD), "Apply online within ten days")
    reply = "You can apply online within ten days."
    assert vm.history_recall(conv, 3, reply) == 1.0
    assert vm.history_recall(conv, 1, reply) == 0.0  # the turn itself is not history
    assert vm.history_recall(md_conv("y", GOOD), 1, reply) == 0.0  # no earlier agent turn
    assert vm.history_recall(conv, 3, "the of to") == 0.0  # no content words


# --- dup_text (G.2-fix): one chunk per distinct text -----------------------------------------

SAME = "Apply online.   Within TEN days. " + "x" * 90


def _dup_cands(
    labels: dict[str, str], texts: dict[str, str], retrieved: Sequence[str] | None = None
) -> tuple[list[vm.Candidate], VariantReport, dict[str, RagChunk]]:
    rep = VariantReport()
    conv = md_conv("a", labels, retrieved=retrieved)
    filler = md_conv("filler", None, domain="va", retrieved=["va1#1", "va2#1", "va3#1"])
    chunks = chunks_for([conv, filler])
    for cid, txt in texts.items():
        chunks[cid] = chunk(cid, "ssa", txt)
    fillers = vm._Fillers.build([conv, filler], chunks)
    return vm._md2d_candidates(conv, make_cfg(), chunks, fillers, rep, None), rep, chunks


def test_norm_text_casefolds_and_collapses_whitespace() -> None:
    assert vm.norm_text("Apply\n ONLINE  now") == vm.norm_text("apply online now")


def test_grounded_drops_same_text_supports_and_keeps_the_label() -> None:
    labels = {
        "d1#1_0#8": "supports",
        "d1#2_0#8": "supports",
        "i1": "irrelevant",
        "i2": "irrelevant",
    }
    texts = {"d1#1_0#8": SAME, "d1#2_0#8": SAME.upper()}
    cands, rep, _ = _dup_cands(labels, texts)
    g = next(c for c in cands if c.variant == "grounded")
    ids = [c.id for c in g.chunks]
    assert sum(i.startswith("d1#") for i in ids) == 1
    assert len(g.supports) == 1
    assert rep.chunk_filters["dup_text.chunks"] == 1


def test_dup_group_takes_the_stronger_label_and_counts_disagreement() -> None:
    labels = {"d1#1": "irrelevant", "d2#1": "supports", "i1": "irrelevant", "i2": "irrelevant"}
    cands, rep, chunks = _dup_cands(labels, {"d1#1": SAME, "d2#1": SAME})
    g = next(c for c in cands if c.variant == "grounded")
    assert "d2#1" in [c.id for c in g.chunks] and "d1#1" not in [c.id for c in g.chunks]
    assert rep.chunk_filters["dup_text.label_disagreements"] == 1
    nc = next(c for c in cands if c.variant == "not_covered")
    # the answer text is hidden even though one copy was labelled irrelevant
    assert all(vm.norm_text(c.content) != vm.norm_text(SAME) for c in nc.chunks)


def test_kept_copy_is_the_better_ranked_one_without_a_stronger_label() -> None:
    labels = {"d1#1": "irrelevant", "d2#1": "irrelevant", "s1": "supports", "i2": "irrelevant"}
    cands, _, _ = _dup_cands(
        labels, {"d1#1": SAME, "d2#1": SAME}, retrieved=["s1", "d2#1", "d1#1", "i2"]
    )
    for c in cands:
        ids = [x.id for x in c.chunks]
        assert not ({"d1#1", "d2#1"} <= set(ids))
    g = next(c for c in cands if c.variant == "grounded")
    assert "d1#1" not in [x.id for x in g.chunks]  # d2#1 outranks d1#1


def test_no_shown_row_repeats_a_text_and_fillers_avoid_shown_text() -> None:
    labels = {"s1": "supports", "d1#1": "irrelevant"}
    cands, _, chunks = _dup_cands(labels, {"s1": SAME, "d1#1": SAME})
    # only one distinct text is left, so fillers must top the row up, never with SAME
    for c in cands:
        texts = [vm.norm_text(x.content) for x in c.chunks]
        assert len(texts) == len(set(texts))
    g = next(c for c in cands if c.variant == "grounded")
    assert g.filler and len(g.chunks) >= 2


def test_fillers_pick_skips_same_text_among_themselves() -> None:
    import random

    chunks = {f"x{k}#1": chunk(f"x{k}#1", "va", SAME) for k in range(5)}
    chunks["y#1"] = chunk("y#1", "va")
    conv = md_conv("f", None, domain="va", retrieved=list(chunks))
    f = vm._Fillers.build([conv], chunks)
    got = f.pick("train", "ssa", 3, random.Random(1), set())
    assert len(got) == 2 and "y#1" in got


def test_dedup_leaves_label_stage_input_alone() -> None:
    labels = {"s1": "supports", "d1#1": "irrelevant"}
    conv = md_conv("a", labels)
    before = json.dumps(conv.meta, sort_keys=True)
    _dup_cands(labels, {"s1": SAME, "d1#1": SAME})
    assert json.dumps(conv.meta, sort_keys=True) == before


def test_filler_native_retrieval_drops_same_text() -> None:
    c = vm.Candidate(
        variant="not_covered",
        origin="filler",
        split="train",
        domain="abcd",
        row_id="abcd:x#1",
        source="abcd",
        license="MIT",
        prompt=[],
        target="hold",
        conv=abcd_conv("x", "I have a problem, can you help?", "One moment."),
        turn=1,
    )
    retr = FakeRetriever(
        [chunk("g1#1", "dmv", SAME), chunk("g2#1", "dmv", SAME), chunk("g3#1", "dmv")]
    )
    filters: Counter[str] = Counter()
    assert vm._retrieve_filler(c, retr, 5, CLOCK(), filters)
    assert [x.id for x in c.chunks] == ["g1#1", "g3#1"]
    assert filters["dup_text.chunks"] == 1


# --- follow-ups of the dup_text review [G.9] --------------------------------------------------


def test_fillers_pick_keeps_drawing_until_n_distinct_texts() -> None:
    import random

    chunks = {f"x{k}#1": chunk(f"x{k}#1", "va", SAME) for k in range(60)}
    for k in range(3):  # three distinct texts hidden among 60 copies of one
        chunks[f"y{k}#1"] = chunk(f"y{k}#1", "va", f"other {k} " + "z" * 90)
    conv = md_conv("f", None, domain="va", retrieved=list(chunks))
    f = vm._Fillers.build([conv], chunks)
    for seed in range(5):
        got = f.pick("train", "ssa", 3, random.Random(seed), set())
        assert len(got) == 3 and len({vm.norm_text(chunks[c].content) for c in got}) == 3
    a = f.pick("train", "ssa", 3, random.Random(1), set())
    assert a == f.pick("train", "ssa", 3, random.Random(1), set())  # deterministic


def test_filler_retrieval_counts_dup_text_turns() -> None:
    c = vm.Candidate(
        variant="not_covered",
        origin="filler",
        split="train",
        domain="abcd",
        row_id="abcd:y#1",
        source="abcd",
        license="MIT",
        prompt=[],
        target="hold",
        conv=abcd_conv("y", "I have a problem, can you help?", "One moment."),
        turn=1,
    )
    retr = FakeRetriever([chunk("g1#1", "dmv", SAME), chunk("g2#1", "dmv", SAME), chunk("g3#1")])
    filters: Counter[str] = Counter()
    assert vm._retrieve_filler(c, retr, 5, CLOCK(), filters)
    assert filters["dup_text.chunks"] == 1 and filters["dup_text.turns"] == 1


def test_not_covered_filler_never_repeats_a_supports_text() -> None:
    """Every cross-domain filler has the supports text, or a good one: only the good ones show."""
    rep = VariantReport()
    labels = {"s1": "supports", "p1": "partial"}  # no irrelevant chunk: fillers are used
    conv = md_conv("a", labels)
    filler = md_conv("filler", None, domain="va", retrieved=[f"va{k}#1" for k in range(8)])
    chunks = chunks_for([conv, filler])
    chunks["s1"] = chunk("s1", "ssa", SAME)
    for k in range(4):  # half of the fillers copy the supports text (case and spacing differ)
        chunks[f"va{k}#1"] = chunk(f"va{k}#1", "va", SAME.upper().replace(" ", "  "))
    cands = vm._md2d_candidates(
        conv, make_cfg(), chunks, vm._Fillers.build([conv, filler], chunks), rep, None
    )
    nc = next(c for c in cands if c.variant == "not_covered")
    assert nc.filler and nc.chunks
    assert all(vm.norm_text(x.content) != vm.norm_text(SAME) for x in nc.chunks)


def test_dup_tie_break_prefers_gold_over_retrieval_rank() -> None:
    labels = {"d1#1": "irrelevant", "d2#1": "irrelevant", "s1": "supports", "i2": "irrelevant"}
    conv = md_conv("a", labels, retrieved=["s1", "d2#1", "d1#1", "i2"])
    (conv.meta or {})["grounding"]["1"]["gold_sections"] = ["d1#1"]  # d2#1 is better ranked
    chunks = chunks_for([conv])
    chunks["d1#1"], chunks["d2#1"] = chunk("d1#1", "ssa", SAME), chunk("d2#1", "ssa", SAME)
    meta = conv.meta or {}
    rec = vm._record(conv, 1)
    assert rec is not None
    kept = vm.dedup_labels(
        meta["grounding_labels"]["1"], chunks, rec, vm._gold_ids(conv, 1), VariantReport()
    )
    assert "d1#1" in kept and "d2#1" not in kept
    # without gold the better-ranked copy wins
    kept = vm.dedup_labels(meta["grounding_labels"]["1"], chunks, rec, [], VariantReport())
    assert "d2#1" in kept and "d1#1" not in kept


def test_link_counts_are_over_written_rows() -> None:
    from cx_voice.data.link_targets import LinkTarget

    rep = VariantReport()
    appended = LinkTarget("a\nL {{link:1}}", appended="L {{link:n}}", main_linkable=True)
    vm._count_links(LinkTarget("a {{link:1}}", mapped=2, main_linkable=True), "train", rep)
    vm._count_links(appended, "test", rep)
    vm._count_links(LinkTarget("plain", main_linkable=False), "train", rep)
    vm._count_links(None, "train", rep)
    vm._count_links(LinkTarget("long", append_skipped=True, main_linkable=True), "train", rep)
    lk = rep.links_dict()
    assert lk["append_skipped_too_long"] == 1
    assert (lk["mapped"], lk["appended"], lk["rows_with_mapped_link"]) == (2, 1, 1)
    assert lk["appended_by_phrase"] == {"L {{link:n}}": 1} and lk["main_not_linkable"] == 1
    assert lk["by_split"] == {"test": {"appended": 1}, "train": {"mapped": 1, "none": 2}}


# --- secret asks (task 1.6b) -------------------------------------------------------------------


def _grounded_cand(**kw: Any) -> vm.Candidate:
    return next(c for c in candidates(md_conv("s", GOOD, **kw)) if c.variant == "grounded")


def test_secret_reason_target_asks() -> None:
    c = _grounded_cand(reply="Can you give me your social security number?")
    ask = "Can you give me your social security number?"
    assert vm._secret_reason(c, ask, "train") == ("target", None)
    assert vm._secret_reason(c, ask, "test") == ("target", None)
    assert vm._secret_reason(c, ask, "eval") == ("target", None)  # counted, never dropped


def test_secret_reason_history_asks() -> None:
    c = _grounded_cand()
    c.prompt = [
        Message(role="user", content="I need a new card."),
        Message(role="assistant", content="Sure. What is your social security number?"),
        Message(role="user", content="How do I apply for a new card?"),
    ]
    assert vm._secret_reason(c, "You can apply online within ten days.", "train") == (
        "history",
        None,
    )


def test_secret_reason_agency_is_kept() -> None:
    c = _grounded_cand(reply="Do you have an online Social Security account?")
    ok = "Do you have an online Social Security account?"
    assert vm._secret_reason(c, ok, "train") == (None, None)


def test_secret_reason_a_volunteered_secret_is_kept() -> None:
    c = _grounded_cand()
    c.prompt = [Message(role="user", content="my pin number is 049714")]
    assert vm._secret_reason(c, "Okay, I can use that.", "train") == (None, None)


def test_build_drops_asking_grounded_rows_and_counts_them() -> None:
    asking = md_conv("ask", GOOD, reply="Please give me your social security number.")
    asking_test = md_conv("askt", GOOD, reply="Please give me your SSN.", split="test")
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), asking, asking_test]
    md += [md_conv(f"t{k}", GOOD, split="test") for k in range(10)]
    res = build(md)
    assert "multidoc2dial:ask#1" not in {r.id for r in res.sft_train}
    assert "multidoc2dial:askt#1" not in {r.id for r in res.sft_test}
    assert res.report.drops["secret_ask.train.md2d.target"] == 1
    assert res.report.drops["secret_ask.test.md2d.target"] == 1
    assert all(r.id != "multidoc2dial:ask#1" for r in res.opsd_voice)


def test_build_keeps_frozen_eval_items_and_counts_their_asks() -> None:
    def run(reply: str) -> vm.VariantsResult:
        md = [md_conv(f"e{k}", GOOD, split="eval", reply=reply) for k in range(10)]
        return build(md, label_splits=("train", "test", "eval"))

    plain, asking = run("You can apply online within ten days."), run("Please give me your SSN.")
    ids = [r.id for r in asking.eval_items]
    assert ids and ids == [r.id for r in plain.eval_items]  # same items: eval is never dropped
    assert asking.report.secret_ask_kept["eval.md2d.target"] == len(ids)
    assert not any(k.startswith("secret_ask.eval") for k in asking.report.drops)


def test_build_drops_abcd_rows_whose_history_asks() -> None:
    asking = [
        Conversation(
            conversation_id=f"abcd:pin{i}",
            source="abcd",
            license="MIT",
            language="en",
            turns=[
                Turn(role="customer", text="I can't log in."),
                Turn(role="agent", text="Sure. What is your PIN?"),
                Turn(role="customer", text=CUSTOMER_BYE[i % 5]),
                Turn(role="agent", text=AGENT_BYE[i % 5]),
            ],
            meta={},
        )
        for i in range(20)
    ]
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), *free_nc(7)]
    res = build(md, [*abcd_pool(8, 20), *asking])
    rows = [*res.sft_train, *res.sft_test, *res.opsd_voice]
    assert not any(r.id.startswith("abcd:pin") for r in rows)
    assert sum(v for k, v in res.report.drops.items() if k.endswith("filler.history")) > 0


def test_unuse_hold_takes_a_dropped_row_out_of_the_hold_report() -> None:
    rep = VariantReport()
    c = _grounded_cand()
    rep.hold_use["Sure, hold on a moment."] = 2
    rep.hold_sources[c.row_id] = "abcd:h3#1"
    vm._unuse_hold(c, "Sure, hold on a moment.", rep)
    assert rep.hold_use["Sure, hold on a moment."] == 1
    assert c.row_id not in rep.hold_sources
    vm._unuse_hold(c, "Sure, hold on a moment.", rep)  # not a hold row any more: no change
    assert rep.hold_use["Sure, hold on a moment."] == 1


def test_build_keeps_the_sft_row_when_only_the_opsd_prompt_offers_a_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # "offered" is ABCD-only and needs a target that declines the secret, which hold and
    # small-talk selection never picks, so the reason is forced for one row: this checks the
    # build plumbing (SFT row kept, OPSD row dropped, counted), _secret_reason is tested above
    real = vm._secret_reason

    def fake(c: vm.Candidate, target: str, split: str) -> tuple[str | None, str | None]:
        if c.row_id == "multidoc2dial:off#1":
            return None, "offered"
        return real(c, target, split)

    monkeypatch.setattr(vm, "_secret_reason", fake)
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), md_conv("off", GOOD)]
    md += [md_conv(f"t{k}", GOOD, split="test") for k in range(10)]
    res = build(md)
    assert "multidoc2dial:off#1" in {r.id for r in res.sft_train}  # voice rule: SFT row stays
    assert "multidoc2dial:off#1" not in {r.id for r in res.opsd_voice}
    assert res.report.drops["secret_ask.opsd.md2d.offered"] == 1


def test_the_filler_source_is_taken_from_the_config() -> None:
    cfg = make_cfg()
    assert cfg.grounded is not None
    g = cfg.grounded.model_copy(update={"filler_source": "jira"})
    cfg = cfg.model_copy(update={"grounded": g})
    pool = [
        c.model_copy(
            update={"source": "jira", "conversation_id": c.conversation_id.replace("abcd", "jira")}
        )
        for c in abcd_pool(n_hold=8, n_small=20)
    ]
    md = [*(md_conv(f"g{k}", GOOD) for k in range(30)), *free_nc(7)]
    res = build(md, pool, cfg)
    origins = {(origin, v) for (_, origin, v), n in res.report.origin_variant.items() if n}
    assert {("filler", "not_covered"), ("filler", "small_talk")} <= origins
    domains = {d for _, d, _ in res.report.domain_variant}
    assert "jira" in domains and "abcd" not in domains

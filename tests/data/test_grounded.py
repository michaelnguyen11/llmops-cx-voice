"""Retrieve stage: meta, chunk store, recall@k, stage cache, build integration [G.2]."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from build_helpers import DATA, PERSONA, StubJudge, no_pii, patch_loaders
from test_multidoc2dial import cfg as src_cfg

from cx_voice.common.config import DataConfig
from cx_voice.common.schemas import Conversation, RagChunk, RetrievalRecord
from cx_voice.data import grounded as g
from cx_voice.data.build import build_dataset
from cx_voice.data.format import split_of
from cx_voice.data.grounded import RetrieveReport, run_retrieve
from cx_voice.data.loaders import multidoc2dial as md

FIX_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fix = json.loads((FIX_DIR / "multidoc2dial.json").read_text())
    d = tmp_path / "md2d"
    d.mkdir()
    (d / "multidoc2dial_doc.json").write_text(json.dumps(fix["doc"]))
    (d / "multidoc2dial_dial_train.json").write_text(json.dumps(fix["train"]))
    (d / "multidoc2dial_dial_validation.json").write_text(json.dumps(fix["validation"]))
    monkeypatch.setattr(md, "ensure_data", lambda *a, **k: d)
    return d


def make_cfg(top_k: int = 3) -> DataConfig:
    raw = json.loads(json.dumps(DATA))
    raw["sources"]["multidoc2dial"] = {
        "role": "grounded",
        "url": "https://example.com/md2d",
        "license": "Apache-2.0",
    }
    raw["grounded"] = {
        "docs_source": "multidoc2dial",
        "retriever": {"backend": "multidoc2dial", "top_k": top_k},
        "filler_source": "abcd",
    }
    return DataConfig.model_validate(raw)


CLOCK: Callable[[], str] = lambda: "2026-12-09T10:00:00+00:00"  # noqa: E731


def test_stage_meta_chunks_and_recall(data_dir: Path, tmp_path: Path) -> None:
    cfg = make_cfg(top_k=3)
    res = run_retrieve(cfg, tmp_path / "out", clock=CLOCK)
    assert len(res.convs) == 3 and not res.cached
    c = next(x for x in res.convs if x.conversation_id == "multidoc2dial:d1")
    meta: dict[str, Any] = c.meta or {}
    assert meta["assigned_split"] == split_of(c, cfg.split)
    assert set(meta["retrieval"]) == {"1", "3"}
    r1 = meta["retrieval"]["1"]
    assert r1["query"] == "How do I apply for retirement benefits? (product: Social Security)"
    assert r1["gold_sections"] == ["Retirement Benefits#1_0#1"]
    assert r1["chunk_ids"][0] == "Retirement Benefits#1_0#1"
    assert set(r1["chunk_ids"]) <= set(res.chunks)
    rec = RetrievalRecord.model_validate(r1["record"])
    assert (rec.backend, rec.index_version, rec.top_k) == ("multidoc2dial", md.INDEX_VERSION, 3)
    assert rec.called_at == CLOCK()
    assert rec.retrieved_ids == r1["chunk_ids"] and rec.dropped is None
    # every distinct chunk is stored once and rows can be rebuilt from the store
    stored = g.load_chunks(tmp_path / "out" / ".stages" / g.CHUNKS_FILE)
    assert stored == res.chunks
    assert all(isinstance(x, RagChunk) for x in stored.values())
    assert res.report.turns_for() == 4 and res.report.hit() == 1.0
    assert res.report.as_metrics()["retrieve.hit_at_k"] == 1.0
    assert res.report.recall() is not None and res.report.gold_missing == 0
    assert sum(res.report.conversations.values()) == 3


def test_second_run_never_queries(data_dir: Path, tmp_path: Path) -> None:
    cfg, out = make_cfg(), tmp_path / "out"
    first = run_retrieve(cfg, out, clock=CLOCK)

    class Boom:
        index_version = md.INDEX_VERSION

        def search(self, *a: Any, **k: Any) -> Any:
            raise AssertionError("the retriever was queried on a cache hit")

    second = run_retrieve(cfg, out, retriever=Boom(), clock=CLOCK)  # type: ignore[arg-type]
    assert second.cached and second.key == first.key
    assert second.convs == first.convs and second.chunks == first.chunks
    assert second.report.as_dict() == first.report.as_dict()
    # a different k is a miss; a bad chunk store is a miss too
    assert not run_retrieve(make_cfg(top_k=2), out, clock=CLOCK).cached
    (out / ".stages" / g.CHUNKS_FILE).write_text("")
    assert not run_retrieve(make_cfg(top_k=2), out, clock=CLOCK).cached
    assert run_retrieve(make_cfg(top_k=2), out, clock=CLOCK).cached
    assert not run_retrieve(cfg, out, stage_cache=False, clock=CLOCK).cached


def test_recall_by_domain_and_split() -> None:
    rep = RetrieveReport()
    rep.turns.update({("ssa", "train"): 4, ("dmv", "eval"): 2})
    rep.turns_with_gold.update({("ssa", "train"): 4, ("dmv", "eval"): 2})
    rep.hits.update({("ssa", "train"): 3, ("dmv", "eval"): 0})
    rep.gold_total.update({("ssa", "train"): 8, ("dmv", "eval"): 2})
    rep.gold_found.update({("ssa", "train"): 4, ("dmv", "eval"): 0})
    assert rep.hit() == 0.5
    assert rep.hit(domain="ssa") == 0.75 and rep.hit(split="eval") == 0.0
    assert RetrieveReport().hit() is None and RetrieveReport().recall() is None
    assert rep.recall() == 0.4 and rep.recall(domain="ssa") == 0.5  # per gold section
    d = rep.as_dict()
    assert d["hit_by_domain"] == {"dmv": 0.0, "ssa": 0.75}
    assert d["recall_by_domain"] == {"dmv": 0.0, "ssa": 0.5}
    assert d["turns_by_split"] == {"eval": 2, "train": 4}


def test_gold_sections_without_an_indexed_chunk_are_dropped(data_dir: Path, tmp_path: Path) -> None:
    convs = list(md.load(src_cfg()))
    convs[0].meta["grounding"]["1"]["gold_sections"].append("No Such Doc#9")  # type: ignore[index]
    res = run_retrieve(make_cfg(), tmp_path / "out", convs=convs, clock=CLOCK)
    assert res.report.gold_missing == 1
    c = next(x for x in res.convs if x.conversation_id == "multidoc2dial:d1")
    assert c.meta["retrieval"]["1"]["gold_sections"] == ["Retirement Benefits#1_0#1"]  # type: ignore[index]
    assert res.report.as_metrics()["retrieve.gold_missing"] == 1.0


def test_stage_key_covers_the_split_code(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cx_voice.data import format as format_mod
    from cx_voice.data import splits as splits_mod

    files = g._code()["files"]
    assert splits_mod.__name__ in files
    assert format_mod.__name__ not in files  # an unrelated format.py edit must not re-run retrieve


def test_report_roundtrips_through_the_stage_cache_json() -> None:
    from cx_voice.data import stage_cache as sc

    rep = RetrieveReport(top_k=3)
    rep.turns[("ssa", "train")] += 2
    rep.drops["deny_tag"] += 1
    back = sc.report_from_json(RetrieveReport, sc.report_to_json(rep))
    assert back.turns == rep.turns and back.drops == Counter({"deny_tag": 1})


def test_lineage_never_holds_the_oscar_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    key = "k-secret-9876"
    monkeypatch.setenv("OSCAR_RAG_API_KEY", key)
    raw = json.loads(make_cfg().model_dump_json())
    raw["grounded"]["retriever"] = {
        "backend": "oscar_rag",
        "url": "https://h.example/api/v1/rag/search/mop",
    }
    cfg = DataConfig.model_validate(raw)
    from cx_voice.data.retrieve import OscarRagRetriever

    def transport(url: str, headers: Any, body: bytes, t: float) -> bytes:
        payload = {
            "results": [
                {"title": "T", "url": "", "content": "text"},
                {"title": "H", "content": "hr", "tags": ["hr-private"]},
            ]
        }
        return json.dumps(payload).encode()

    r = OscarRagRetriever(cfg.grounded.retriever, transport=transport)  # type: ignore[union-attr]
    convs = list(md.load(src_cfg()))
    res = run_retrieve(cfg, tmp_path / "out", retriever=r, convs=convs, clock=CLOCK)
    stages = tmp_path / "out" / ".stages"
    blob = b"".join(p.read_bytes() for p in stages.iterdir())
    assert key.encode() not in blob
    rec = res.convs[0].meta["retrieval"]["1"]["record"]  # type: ignore[index]
    assert rec["dropped"] == {"deny_tag": 1}
    assert rec["access_mode"] == "mop_public_only" and rec["filled_fields"] == [
        "title",
        "content",
        "tags",
    ]


def test_build_runs_retrieve_after_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    patch_loaders(monkeypatch)
    seen: list[str] = []
    res = build_dataset(
        make_cfg(),
        tmp_path / "out",
        eval_version=1,
        scorer=StubJudge(),
        analyzer=no_pii,
        persona_path=PERSONA,
        on_stage=seen.append,
    )
    assert seen.index("retrieve") == seen.index("format") + 1
    assert res.grounded is not None and len(res.grounded.convs) == 3
    gm = res.manifest["build"]["grounded"]
    assert gm["turns"] == 4 and gm["hit_at_k"] == 1.0 and gm["top_k"] == 3
    assert res.metrics["retrieve.turns"] == 4.0
    assert res.stage_info["retrieve"]["cached"] is False
    assert not any(c.source == "multidoc2dial" for c in res.dataset.sft_train)
    again = build_dataset(
        make_cfg(),
        tmp_path / "out",
        eval_version=1,
        scorer=StubJudge(),
        analyzer=no_pii,
        persona_path=PERSONA,
    )
    assert again.stage_info["retrieve"]["cached"] is True
    assert isinstance(res.grounded.convs[0], Conversation)

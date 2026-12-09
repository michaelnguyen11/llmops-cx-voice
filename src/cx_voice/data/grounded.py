"""Retrieve stage of ``cxv data build`` (task G.2, ADR-018): chunks for every grounded agent turn.

Runs after the split, only when ``data.grounded`` is set. It reads the ``grounded``-role source
(MultiDoc2Dial) through its loader, assigns each conversation its split with the same
:func:`~cx_voice.data.format.split_of` the plain build uses (``meta.assigned_split``), and for each
agent turn that has a customer message before it queries the retriever once:

``meta["retrieval"]["<turn index>"] = {"query", "chunk_ids", "gold_sections", "record"}``

where ``record`` is a :class:`~cx_voice.common.schemas.RetrievalRecord` (backend, index, query, k,
call time, filters, access mode, filled fields). Each distinct chunk is stored once in
``.stages/retrieve.chunks.jsonl``; rows are rebuilt from there, so nothing is queried again, at
build or at training time. The stage output (``.stages/retrieve.jsonl`` + meta, keyed on the input,
the retriever and split config and the code) is reused by identical re-runs.

Metrics: turns retrieved and recall@k of the gold sections (share of turns with gold whose top-k
holds at least one), by domain and split; the backend's access-filter drops by reason.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cx_voice.common import schemas as schemas_mod
from cx_voice.common.config import DataConfig
from cx_voice.common.judge import JudgeError, Scorer
from cx_voice.common.schemas import Conversation, RagChunk, RetrievalRecord
from cx_voice.data import cite as cite_mod
from cx_voice.data import format as format_mod
from cx_voice.data import label as label_mod
from cx_voice.data import retrieve as retrieve_mod
from cx_voice.data import stage_cache as sc
from cx_voice.data import variants as variants_mod
from cx_voice.data.format import split_of
from cx_voice.data.label import LabelReport
from cx_voice.data.loaders import load_source
from cx_voice.data.loaders import multidoc2dial as md2d
from cx_voice.data.retrieve import (
    OSCAR_KNOWLEDGE_DOMAINS,
    Retriever,
    build_query,
    make_retriever,
    product_hint,
)
from cx_voice.data.score import custom_id_for
from cx_voice.data.stage_cache import StageCache

STAGE = "retrieve"
CHUNKS_FILE = f"{STAGE}.chunks.jsonl"


@dataclass
class RetrieveReport:
    """Counts of the retrieve stage (also the cached report)."""

    conversations: Counter[str] = field(default_factory=Counter)
    """By assigned split."""
    turns: Counter[tuple[str, str]] = field(default_factory=Counter)
    """Agent turns retrieved, by ``(domain, split)``."""
    turns_with_gold: Counter[tuple[str, str]] = field(default_factory=Counter)
    hits: Counter[tuple[str, str]] = field(default_factory=Counter)
    """Turns whose top-k holds at least one gold section (hit@k)."""
    gold_total: Counter[tuple[str, str]] = field(default_factory=Counter)
    """Gold sections (indexed ones), by ``(domain, split)``."""
    gold_found: Counter[tuple[str, str]] = field(default_factory=Counter)
    """Gold sections that are in the top-k."""
    gold_missing: int = 0
    """Gold section ids dropped because the index holds no such chunk."""
    skipped_no_query: int = 0
    empty_results: int = 0
    drops: Counter[str] = field(default_factory=Counter)
    """Chunks the backend's access filter dropped, by reason."""
    top_k: int = 0
    n_chunks: int = 0
    chunks_sha256: str = ""

    @staticmethod
    def _sum(c: Counter[tuple[str, str]], domain: str | None, split: str | None) -> int:
        return sum(
            n
            for (d, s), n in c.items()
            if (domain is None or d == domain) and (split is None or s == split)
        )

    def hit(self, domain: str | None = None, split: str | None = None) -> float | None:
        """Hit@top_k: share of turns with gold whose top-k holds at least one gold section."""
        denom = self._sum(self.turns_with_gold, domain, split)
        return self._sum(self.hits, domain, split) / denom if denom else None

    def recall(self, domain: str | None = None, split: str | None = None) -> float | None:
        """Recall@top_k per gold section: gold sections in the top-k over all gold sections."""
        denom = self._sum(self.gold_total, domain, split)
        return self._sum(self.gold_found, domain, split) / denom if denom else None

    def as_dict(self) -> dict[str, Any]:
        domains = sorted({d for d, _ in self.turns})
        splits = sorted({s for _, s in self.turns})
        return {
            "top_k": self.top_k,
            "conversations": dict(sorted(self.conversations.items())),
            "turns": sum(self.turns.values()),
            "turns_by_split": {s: self.turns_for(split=s) for s in splits},
            "turns_by_domain": {d: self.turns_for(domain=d) for d in domains},
            "hit_at_k": self.hit(),
            "hit_by_domain": {d: self.hit(domain=d) for d in domains},
            "hit_by_split": {s: self.hit(split=s) for s in splits},
            "recall_at_k": self.recall(),
            "recall_by_domain": {d: self.recall(domain=d) for d in domains},
            "recall_by_split": {s: self.recall(split=s) for s in splits},
            "gold_missing": self.gold_missing,
            "skipped_no_query": self.skipped_no_query,
            "empty_results": self.empty_results,
            "drops": dict(sorted(self.drops.items())),
            "chunks": self.n_chunks,
        }

    def turns_for(self, domain: str | None = None, split: str | None = None) -> int:
        return sum(
            n
            for (d, s), n in self.turns.items()
            if (domain is None or d == domain) and (split is None or s == split)
        )

    def as_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {
            "retrieve.turns": float(sum(self.turns.values())),
            "retrieve.chunks": float(self.n_chunks),
            "retrieve.top_k": float(self.top_k),
            "retrieve.empty_results": float(self.empty_results),
        }
        for name, fn in (("hit_at_k", self.hit), ("recall_at_k", self.recall)):
            overall = fn()
            if overall is not None:
                out[f"retrieve.{name}"] = overall
            for d in sorted({d for d, _ in self.turns}):
                v = fn(domain=d)
                if v is not None:
                    out[f"retrieve.{name}.domain.{d}"] = v
            for sp in sorted({sp for _, sp in self.turns}):
                v = fn(split=sp)
                if v is not None:
                    out[f"retrieve.{name}.split.{sp}"] = v
        for sp in sorted({sp for _, sp in self.turns}):
            out[f"retrieve.turns.split.{sp}"] = float(self.turns_for(split=sp))
        out["retrieve.gold_missing"] = float(self.gold_missing)
        out.update({f"retrieve.drop.{k}": float(v) for k, v in sorted(self.drops.items())})
        return out


@dataclass
class GroundedResult:
    """Output of the retrieve stage."""

    convs: list[Conversation]
    chunks: dict[str, RagChunk]
    report: RetrieveReport
    key: str
    cached: bool
    label: LabelReport | None = None
    """Label stage report (G.3); ``convs`` then carry ``meta.grounding_labels``."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _filters(cfg: DataConfig, conv: Conversation) -> dict[str, Any] | None:
    """The ``knowledgeDomain`` filter of ``oscar_rag`` from the product hint (config map)."""
    assert cfg.grounded is not None
    if cfg.grounded.retriever.backend != "oscar_rag":
        return None
    hint = product_hint(conv)
    domain = OSCAR_KNOWLEDGE_DOMAINS.get(hint) if hint else None
    return {"knowledgeDomain": domain} if domain else None


def _record(
    r: Retriever,
    query: str,
    k: int,
    filters: dict[str, Any] | None,
    called_at: str,
    ids: list[str],
    dropped: dict[str, int],
) -> dict[str, Any]:
    rec = RetrievalRecord(
        backend=r.backend,
        index_name=r.index_name,
        index_version=r.index_version,
        query=query,
        top_k=k,
        called_at=called_at,
        filters=filters,
        access_mode=r.access_mode,
        filled_fields=list(r.filled_fields),
        retrieved_ids=ids,
        dropped=dropped or None,
    )
    return rec.model_dump(mode="json", exclude_none=True)


def retrieve_conversation(
    conv: Conversation,
    cfg: DataConfig,
    retriever: Retriever,
    chunks: dict[str, RagChunk],
    report: RetrieveReport,
    *,
    clock: Callable[[], str] = _now,
) -> Conversation:
    """``conv`` with ``meta.assigned_split`` and ``meta.retrieval`` (chunks go into ``chunks``)."""
    assert cfg.grounded is not None
    k = cfg.grounded.retriever.top_k
    meta = dict(conv.meta or {})
    split = split_of(conv, cfg.split)
    domain = str(meta.get("domain") or conv.intent or "unknown")
    grounding = meta.get("grounding") or {}
    retrieval: dict[str, Any] = {}
    filters = _filters(cfg, conv)
    known: Collection[str] | None = getattr(retriever, "chunk_ids", None)
    for i, turn in enumerate(conv.turns):
        if turn.role != "agent":
            continue
        query = build_query(conv, i, product_hint(conv))
        if query is None:
            report.skipped_no_query += 1
            continue
        before = Counter(retriever.drops)
        found = retriever.search(query, top_k=k, filters=filters)
        dropped = {r: n for r, n in (Counter(retriever.drops) - before).items()}
        gold = list((grounding.get(str(i)) or {}).get("gold_sections") or [])
        if known is not None:  # a gold section without an indexed chunk cannot be retrieved
            report.gold_missing += sum(g not in known for g in gold)
            gold = [g for g in gold if g in known]
        ids = [c.id for c in found]
        for c in found:
            chunks.setdefault(c.id, c)
        retrieval[str(i)] = {
            "query": query,
            "chunk_ids": ids,
            "gold_sections": gold,
            "record": _record(retriever, query, k, filters, clock(), ids, dropped),
        }
        key = (domain, split)
        report.turns[key] += 1
        report.empty_results += not ids
        if gold:
            report.turns_with_gold[key] += 1
            report.hits[key] += bool(set(gold) & set(ids))
            report.gold_total[key] += len(gold)
            report.gold_found[key] += len(set(gold) & set(ids))
    report.conversations[split] += 1
    meta["assigned_split"] = split
    meta["retrieval"] = retrieval
    return conv.model_copy(update={"meta": meta})


def retrieve_all(
    convs: Sequence[Conversation],
    cfg: DataConfig,
    retriever: Retriever,
    *,
    clock: Callable[[], str] = _now,
) -> tuple[list[Conversation], dict[str, RagChunk], RetrieveReport]:
    report = RetrieveReport(top_k=cfg.grounded.retriever.top_k if cfg.grounded else 0)
    chunks: dict[str, RagChunk] = {}
    out = [retrieve_conversation(c, cfg, retriever, chunks, report, clock=clock) for c in convs]
    report.drops = Counter(retriever.drops)
    report.n_chunks = len(chunks)
    return out, chunks, report


def chunks_bytes(chunks: dict[str, RagChunk]) -> bytes:
    lines = (chunks[k].model_dump_json(exclude_none=True) for k in sorted(chunks))
    return "".join(f"{ln}\n" for ln in lines).encode("utf-8")


def load_chunks(path: Path) -> dict[str, RagChunk]:
    out: dict[str, RagChunk] = {}
    for line in path.read_bytes().splitlines():
        if line:
            c = RagChunk.model_validate_json(line)
            out[c.id] = c
    return out


def _stage_config(cfg: DataConfig, index_version: str | None) -> dict[str, Any]:
    assert cfg.grounded is not None
    return {
        "retriever": cfg.grounded.retriever.model_dump(mode="json"),
        "split": cfg.split.model_dump(mode="json"),
        "index_version": index_version,
        "knowledge_domains": OSCAR_KNOWLEDGE_DOMAINS,
    }


def _code() -> dict[str, Any]:
    return sc.code_version([retrieve_mod, md2d, format_mod, schemas_mod, sc, sys.modules[__name__]])


def load_grounded(cfg: DataConfig, limit: int | None) -> list[Conversation]:
    """Conversations of the ``grounded`` source (``limit`` of them), unretrieved."""
    assert cfg.grounded is not None
    src = cfg.sources[cfg.grounded.docs_source]
    return list(load_source(cfg.grounded.docs_source, src, limit=limit))


def _default_retriever(cfg: DataConfig) -> Retriever:
    assert cfg.grounded is not None
    rcfg = cfg.grounded.retriever
    if rcfg.backend == "multidoc2dial":
        docs, _ = md2d.load_docs()
        return make_retriever(rcfg, docs, index_version=md2d.INDEX_VERSION)
    return make_retriever(rcfg, None, index_version="unknown")


def _write_atomic(path: Path, blob: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        tmp.write_bytes(blob)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run_retrieve(
    cfg: DataConfig,
    out_dir: Path,
    *,
    limit: int | None = None,
    retriever: Retriever | None = None,
    convs: Sequence[Conversation] | None = None,
    stage_cache: bool = True,
    note: Callable[[str], None] | None = None,
    clock: Callable[[], str] = _now,
) -> GroundedResult:
    """Load, split and retrieve for the grounded source, or reuse the identical earlier output.

    ``retriever`` / ``convs`` are injection points (tests, scratch runs); by default the backend
    named in the config and the grounded source loader are used. A cache hit builds no retriever.
    """
    say = note or (lambda _m: None)
    cache = StageCache(out_dir, reuse=stage_cache)
    loaded = list(convs) if convs is not None else load_grounded(cfg, limit)
    index_version = (
        retriever.index_version
        if retriever
        else (
            md2d.INDEX_VERSION
            if cfg.grounded and cfg.grounded.retriever.backend == "multidoc2dial"
            else None
        )
    )
    key = sc.stage_key(
        sc.sha256_hex(sc.jsonl_bytes(loaded)), _stage_config(cfg, index_version), _code()
    )
    hit = cache.load(STAGE, key)
    chunk_path = cache.dir / CHUNKS_FILE
    if hit is not None:
        rep = sc.report_from_json(RetrieveReport, hit.report)
        try:
            ok = hashlib.sha256(chunk_path.read_bytes()).hexdigest() == rep.chunks_sha256
        except OSError:
            ok = False
        if ok:
            say("retrieve (cached)")
            return GroundedResult(hit.convs, load_chunks(chunk_path), rep, key, True)
    say("retrieve")
    out, chunks, rep = retrieve_all(loaded, cfg, retriever or _default_retriever(cfg), clock=clock)
    blob = chunks_bytes(chunks)
    rep.chunks_sha256 = sc.sha256_hex(blob)
    if cache.enabled:
        cache.dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(chunk_path, blob)  # the meta, written last by save(), commits it
    cache.save(STAGE, key, sc.jsonl_bytes(out), len(out), sc.report_to_json(rep))
    return GroundedResult(out, chunks, rep, key, False)


def sent_turns(
    convs: Sequence[Conversation], label: LabelReport, seed: int
) -> set[tuple[str, int]]:
    """``(conversation_id, turn)`` the label stage sent to the judge (its stratified prefix)."""
    pool = label_mod.ordered_pool(label_mod.eligible_targets(convs, label.splits), seed)
    sent = pool if label.label_limit is None else pool[: label.label_limit]
    return {(convs[t.conv].conversation_id, t.turn) for t in sent}


def _cite_id(row_id: str) -> str:
    """Judge cache id of a row ``<conversation_id>#<turn>`` (the label stage's id scheme)."""
    conv_id, turn = row_id.rsplit("#", 1)
    return custom_id_for(conv_id, int(turn))


class CiteStage:
    """G.5 citation stage as the variants :class:`~cx_voice.data.variants.CiteHook`.

    Calls :func:`cx_voice.data.cite.run_cite_stage` once on the selected grounded train/dev rows,
    in their final chunk order, with labels keyed by chunk id. ``limit`` cites a seeded sample of
    N rows (the rest are dropped, ``not_sent``: a pilot); without it ``cite_all`` must be set (the
    full cite run is a Claude run and an owner decision). Failures are dropped and counted by
    reason. :meth:`verify` runs :func:`cx_voice.data.cite.assert_matches` on every written row.
    """

    def __init__(
        self,
        cfg: DataConfig,
        judge: Scorer,
        *,
        limit: int | None = None,
        cite_all: bool = False,
        note: Callable[[str], None] | None = None,
    ) -> None:
        if limit is None and not cite_all:
            raise JudgeError("the full cite run needs cite_all=True (--cite-all)")
        self.cfg, self.judge, self.limit, self.cite_all = cfg, judge, limit, cite_all
        self.note = note
        self.results: dict[str, cite_mod.CiteResult] = {}
        self.report: cite_mod.CiteReport | None = None
        self.not_sent = 0

    def __call__(self, items: Sequence[variants_mod.CiteRequest]) -> dict[str, str | None]:
        seed = self.cfg.split.seed
        ordered = sorted(
            items, key=lambda it: hashlib.sha256(f"{seed}:cite:{it.key}".encode()).hexdigest()
        )
        sent = ordered if self.limit is None else ordered[: self.limit]
        self.not_sent = len(items) - len(sent)
        ids = {it.key: _cite_id(it.key) for it in sent}  # judge ids: [a-zA-Z0-9_-]{1,64}
        cite_items = [
            cite_mod.CiteItem(ids[it.key], it.reply, list(it.chunks), dict(it.labels), it.context)
            for it in sent
        ]
        results, self.report = cite_mod.run_cite_stage(
            cite_items, self.cfg.score, self.judge, on_plan=self.note
        )
        by_id = {r.key: r for r in results}
        self.results = {key: by_id[cid] for key, cid in ids.items()}
        return {
            it.key: (self.results[it.key].cited if it.key in self.results else None) for it in items
        }

    def verify(self, key: str, rag_context: Sequence[RagChunk]) -> None:
        cite_mod.assert_matches(self.results[key], rag_context)

    def summary(self) -> dict[str, Any] | None:
        if self.report is None:
            return {"limit": self.limit, "cite_all": self.cite_all, "items": 0}
        return {
            **self.report.as_dict(),
            "limit": self.limit,
            "cite_all": self.cite_all,
            "not_sent": self.not_sent,
        }


def run_variants(
    cfg: DataConfig,
    out_dir: Path,
    grounded: GroundedResult,
    filler_convs: Sequence[Conversation],
    *,
    persona: str,
    eval_version: int,
    pilot: bool,
    retriever: Retriever | None = None,
    cite: variants_mod.CiteHook | None = None,
    cite_judge: Scorer | None = None,
    cite_limit: int | None = None,
    cite_all: bool = False,
    note: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Variants stage (G.4): build and write the grounded files; returns their manifest.

    ``filler_convs`` are the plain build's conversations after clean / redact / de-macro / score
    (only ``filler_source`` ones are read). Grounded train/dev targets are cited by
    :class:`CiteStage` when ``cite_judge`` is given (``cite_limit`` / ``cite_all``), else they
    stay plain (``cite`` overrides the hook, for tests); the manifest records
    ``cite.mode`` = ``none`` / ``limit`` / ``all``. Uncited output is a pilot (the caller sets
    ``pilot``). Refuses a full build under ``min_grounded_share`` (:class:`GroundedShareError`,
    measured on supply over the labelled train/dev splits); a pilot build only warns.
    """
    assert cfg.grounded is not None
    say = note or (lambda _m: None)
    say("variants")
    mode = (
        "none"
        if cite_judge is None and (cite is None or cite is variants_mod.no_citations)
        else "limit"
        if cite_limit is not None
        else "all"
        if cite_all
        else "hook"
    )
    if cite is None:
        cite = (
            CiteStage(cfg, cite_judge, limit=cite_limit, cite_all=cite_all, note=say)
            if cite_judge is not None
            else variants_mod.no_citations
        )
    chunks = label_mod.with_gold_chunks(grounded.chunks, grounded.convs)
    sent = (
        sent_turns(grounded.convs, grounded.label, cfg.split.seed)
        if grounded.label is not None
        else None
    )
    splits = grounded.label.splits if grounded.label is not None else [label_mod.TRAIN_SPLIT]
    res = variants_mod.build_variants(
        grounded.convs,
        filler_convs,
        chunks,
        cfg,
        persona=persona,
        retriever=retriever or _default_retriever(cfg),
        sent=sent,
        cite=cite,
        label_splits=splits,
    )
    rep = res.report
    rep.cite = {"mode": mode, **(rep.cite or {})}
    if not rep.share_ok:
        projected = "n/a" if rep.projected_share is None else f"{rep.projected_share:.3f}"
        msg = (
            f"grounded candidates are {rep.grounded_supply}/{rep.eligible_turns} = "
            f"{rep.share:.3f} of the eligible {cfg.grounded.docs_source} agent turns "
            f"({' + '.join(rep.share_splits)}), under min_grounded_share "
            f"{cfg.grounded.min_grounded_share} (projected for a full label run: {projected}); "
            "label more turns (--label-all) or check the label / variant drop counts"
        )
        if not pilot:
            raise variants_mod.GroundedShareError(msg)
        say(f"WARNING: {msg}")
    return variants_mod.write_variants(res, out_dir, eval_version, pilot=pilot, note=say)


__all__ = ["CiteStage", "GroundedResult", "RetrieveReport", "run_retrieve", "run_variants"]

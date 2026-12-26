"""Loader unit tests: offline, against tiny fixtures (the fetch layer is monkeypatched)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import SourceConfig
from cx_voice.data.loaders import (
    LOADERS,
    LoaderError,
    base,
    bitext,
    load_source,
    xlam,
)
from cx_voice.data.loaders.base import drop_counts, lineage_meta, reset_drops


@pytest.fixture(autouse=True)
def _reset_drop_counters() -> None:
    reset_drops()


FIXTURES = Path(__file__).parent / "fixtures"


def jsonl(name: str) -> list[dict[str, Any]]:
    lines = (FIXTURES / name).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def patch(monkeypatch: pytest.MonkeyPatch, module: Any, rows: list[dict[str, Any]]) -> None:
    def fake(cfg: SourceConfig, revision: str | None = None) -> Iterator[dict[str, Any]]:
        yield from rows

    monkeypatch.setattr(module, "fetch_rows", fake)
    if hasattr(module, "hf_revision"):  # no network: the pinned revision is resolved once
        monkeypatch.setattr(module, "hf_revision", lambda _id: "rev0")


def cfg(role: str = "voice", **kw: Any) -> SourceConfig:
    kw.setdefault("hf_id", "org/name")
    return SourceConfig(role=role, **kw)  # type: ignore[arg-type]


# --- per-source parsing -----------------------------------------------------------------------


def test_xlam(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, xlam, jsonl("xlam.jsonl"))
    convs = list(load_source("xlam", cfg("base", license="CC-BY-4.0")))
    assert [c.conversation_id for c in convs] == ["xlam:0", "xlam:2"]  # id 1 has bad JSON
    first = convs[0]
    assert [(t.role, t.text) for t in first.turns] == [
        ("customer", "Where can I find live giveaways for beta access?")
    ]
    assert first.meta is not None
    assert first.meta["tools"][0]["name"] == "live_giveaways_by_type"
    assert first.meta["answers"] == [
        {"name": "live_giveaways_by_type", "arguments": {"type": "beta"}}
    ]
    assert first.meta["source_role"] == "base"


def test_bitext(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, bitext, jsonl("bitext.jsonl"))
    convs = list(load_source("bitext", cfg("negative", license="CDLA-Sharing-1.0")))
    assert [c.conversation_id for c in convs] == ["bitext:0", "bitext:1"]
    first = convs[0]
    assert [t.role for t in first.turns] == ["customer", "agent"]
    assert first.intent == "cancel_order"
    assert first.meta is not None
    assert first.meta["source_role"] == "negative"
    assert first.meta["category"] == "ORDER"


# --- registry ---------------------------------------------------------------------------------


def test_registry_names_match_sources() -> None:
    assert set(LOADERS) == {"xlam", "bitext", "multidoc2dial", "jira", "opswat_docs"}


def test_unknown_source() -> None:
    with pytest.raises(LoaderError, match="unknown source"):
        load_source("nope", cfg())


def test_limit_is_lazy_and_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    pulled = 0

    def endless(c: SourceConfig) -> Iterator[dict[str, Any]]:
        nonlocal pulled
        while True:
            pulled += 1
            yield {"instruction": "q", "response": "a", "intent": "i"}

    monkeypatch.setattr(bitext, "fetch_rows", endless)
    assert len(list(load_source("bitext", cfg("negative"), limit=3))) == 3
    assert pulled == 3
    assert list(load_source("bitext", cfg("negative"), limit=0)) == []


def test_negative_limit_rejected() -> None:
    with pytest.raises(LoaderError):
        load_source("bitext", cfg("negative"), limit=-1)


def test_missing_location_is_loader_error() -> None:
    with pytest.raises(LoaderError):
        bitext.fetch_rows(SourceConfig(role="negative", url="https://example.com/x"))


# --- drop counters, lineage, download, fetch errors ---------------------------------------------


def test_drop_counts_xlam_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, xlam, jsonl("xlam.jsonl"))
    list(load_source("xlam", cfg("base")))
    patch(monkeypatch, bitext, jsonl("bitext.jsonl"))
    list(load_source("bitext", cfg("negative")))
    assert drop_counts() == {"xlam.bad_json": 1, "bitext.empty": 1}


def test_lineage_meta_from_hf_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{**r, "_hf_id": "org/name", "_hf_revision": "abc123"} for r in jsonl("bitext.jsonl")]
    patch(monkeypatch, bitext, rows)
    conv = next(load_source("bitext", cfg("negative")))
    assert conv.meta is not None
    assert (conv.meta["hf_id"], conv.meta["hf_revision"]) == ("org/name", "abc123")
    assert lineage_meta({}) == {}


def test_hf_rows_wraps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = pytest.importorskip("datasets")

    def boom(*a: Any, **k: Any) -> Any:
        raise OSError("connection reset")

    monkeypatch.setattr(datasets, "load_dataset", boom)
    with pytest.raises(LoaderError, match="connection reset"):
        next(base.hf_rows("org/name"))


# --- configured revision reaches hf_rows and load_dataset (task G.5) -------------------------

_PIN = "878553003db208b7cb8797b26a43a461896db940"


@pytest.mark.parametrize("module", [bitext, xlam])
def test_configured_revision_reaches_hf_rows(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    seen: list[str | None] = []

    def fake_hf_rows(
        hf_id: str, split: str = "train", revision: str | None = None
    ) -> Iterator[dict[str, Any]]:
        seen.append(revision)
        return iter([])

    monkeypatch.setattr(module, "hf_rows", fake_hf_rows)
    list(module.load(SourceConfig(role="voice", hf_id="org/name", revision=_PIN)))
    assert seen == [_PIN]


def test_pinned_revision_reaches_load_dataset_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = pytest.importorskip("datasets")
    calls: list[dict[str, Any]] = []

    def fake_load(hf_id: str, **kw: Any) -> Iterator[dict[str, Any]]:
        calls.append({"hf_id": hf_id, **kw})
        return iter([{"conversation_id": "1"}])

    def no_network(_id: str) -> str:
        raise AssertionError("a pinned read must not ask the Hub for the head")

    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    monkeypatch.setattr(base, "hf_revision", no_network)
    src = SourceConfig(role="voice", hf_id="org/name", revision=_PIN)
    rows = list(bitext.fetch_rows(src))
    assert calls == [{"hf_id": "org/name", "split": "train", "streaming": True, "revision": _PIN}]
    assert rows[0]["_hf_revision"] == _PIN  # lineage records the pin

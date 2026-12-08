"""Loader unit tests: offline, against tiny fixtures (the fetch layer is monkeypatched)."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import SourceConfig
from cx_voice.data.loaders import (
    LOADERS,
    LoaderError,
    abcd,
    bitext,
    load_source,
    twitter,
    ubuntu,
    xlam,
)

FIXTURES = Path(__file__).parent / "fixtures"


def jsonl(name: str) -> list[dict[str, Any]]:
    lines = (FIXTURES / name).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def abcd_rows() -> list[dict[str, Any]]:
    data = json.loads((FIXTURES / "abcd.json").read_text())
    return [{**d, "split": s} for s in ("train", "dev", "test") for d in data[s]]


def patch(monkeypatch: pytest.MonkeyPatch, module: Any, rows: list[dict[str, Any]]) -> None:
    def fake(cfg: SourceConfig) -> Iterator[dict[str, Any]]:
        yield from rows

    monkeypatch.setattr(module, "fetch_rows", fake)


def cfg(role: str = "voice", **kw: Any) -> SourceConfig:
    kw.setdefault("hf_id", "org/name")
    return SourceConfig(role=role, **kw)  # type: ignore[arg-type]


# --- per-source parsing -----------------------------------------------------------------------


def test_abcd(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, abcd, abcd_rows())
    convs = list(
        load_source("abcd", SourceConfig(role="voice", url="https://github.com/asappresearch/abcd"))
    )
    assert [c.conversation_id for c in convs] == ["abcd:3592", "abcd:77", "abcd:5"]
    first = convs[0]
    assert [t.role for t in first.turns] == ["agent", "customer", "tool", "agent"]
    assert first.turns[2].action == {"name": "pull-up-account", "values": ["crystal minh"]}
    assert first.turns[0].action is None
    assert first.intent == "product_defect/return_size"
    assert first.meta is not None
    assert first.meta["split"] == "train"
    assert convs[2].meta is not None and convs[2].meta["split"] == "dev"
    assert "scenario" not in first.meta
    assert first.license == "unknown"
    assert first.language == "en"
    # No delexed alignment: the action turn is still a tool turn, without action details.
    assert convs[1].turns[0].role == "customer"


def test_abcd_action_without_alignment() -> None:
    row = {"convo_id": 1, "original": [["customer", "hi"], ["action", "did x"]], "delexed": []}
    conv = abcd.to_conversation(row, cfg(url=None, hf_id="x"))
    assert conv is not None
    assert conv.turns[1].role == "tool"
    assert conv.turns[1].action is None


def test_abcd_download_and_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gz = tmp_path / "abcd.json.gz"
    gz.write_bytes(gzip.compress((FIXTURES / "abcd.json").read_bytes()))
    seen: list[str] = []

    def fake_download(url: str, dest: Path) -> Path:
        seen.append(url)
        return gz

    monkeypatch.setattr(abcd, "download", fake_download)
    source = SourceConfig(role="voice", url="https://github.com/asappresearch/abcd")
    rows = list(abcd.fetch_rows(source))
    assert [r["split"] for r in rows] == ["train", "train", "dev"]
    assert seen == [
        "https://raw.githubusercontent.com/asappresearch/abcd/"
        f"{abcd.PINNED_COMMIT}/data/abcd_v1.1.json.gz"
    ]


def test_abcd_cache_path_uses_hf_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert abcd.cache_path().is_relative_to(tmp_path)


def test_abcd_requires_url() -> None:
    with pytest.raises(LoaderError):
        abcd.raw_url(cfg())


def test_twitter(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, twitter, jsonl("twitter.jsonl"))
    convs = list(load_source("twitter", cfg(license="CC-BY-NC-SA-4.0")))
    assert [c.conversation_id for c in convs] == ["twitter:87ec474d", "twitter:d3e05396"]
    first = convs[0]
    assert [t.role for t in first.turns] == ["customer", "customer", "agent"]
    assert first.turns[2].text.endswith("\nSecond line of the same reply ^CC")
    assert first.license == "CC-BY-NC-SA-4.0"
    assert first.meta is not None and first.meta["company"] == "Ask_WellsFargo"
    assert "summary" not in first.meta
    assert convs[1].meta is not None and convs[1].meta["summary"] == "Lunch hours"


def test_ubuntu_roles_and_label(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, ubuntu, jsonl("ubuntu.jsonl"))
    convs = list(load_source("ubuntu", cfg()))
    assert [c.conversation_id for c in convs] == ["ubuntu:train-0", "ubuntu:train-2"]
    first = convs[0]
    assert [t.role for t in first.turns] == ["customer", "agent", "customer", "agent"]
    assert first.turns[-1].text == "then sudo mount /dev/sdb1 /mnt\nshould work"
    assert [t.role for t in convs[1].turns] == ["customer", "agent"]
    assert first.license == "unknown"


def test_ubuntu_maps_script_id_to_mirror() -> None:
    assert ubuntu.resolve_hf_id(cfg(hf_id="ubuntu_dialogs_corpus")) == ubuntu.MIRROR_ID
    assert ubuntu.resolve_hf_id(cfg(hf_id="someone/else")) == "someone/else"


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
    assert set(LOADERS) == {"abcd", "twitter", "ubuntu", "xlam", "bitext"}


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
        twitter.fetch_rows(SourceConfig(role="voice", url="https://example.com/x"))

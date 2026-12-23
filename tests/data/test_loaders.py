"""Loader unit tests: offline, against tiny fixtures (the fetch layer is monkeypatched)."""

from __future__ import annotations

import gzip
import hashlib
import io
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
    base,
    bitext,
    load_source,
    twitter,
    ubuntu,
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


def abcd_rows() -> list[dict[str, Any]]:
    data = json.loads((FIXTURES / "abcd.json").read_text())
    return [{**d, "split": s} for s in ("train", "dev", "test") for d in data[s]]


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
    # rows 4 and 5 are shorter/longer windows of rows 0 and 2: the longest of each is kept
    assert [c.conversation_id for c in convs] == [
        "ubuntu:train-0",
        "ubuntu:train-3",
        "ubuntu:train-5",
    ]
    first, three_turn, wifi = convs
    assert [t.role for t in first.turns] == ["customer", "agent", "customer", "agent"]
    assert first.turns[-1].text == "then sudo mount /dev/sdb1 /mnt\nshould work"
    # a 3-turn dialogue: the opener is the customer, not the agent
    assert [t.role for t in three_turn.turns] == ["customer", "agent", "customer"]
    assert [t.role for t in wifi.turns] == ["customer", "agent", "customer"]
    assert wifi.turns[-1].text == "iwlwifi"
    assert first.license == "unknown"


def test_ubuntu_dialogue_key_and_drop_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = jsonl("ubuntu.jsonl")
    patch(monkeypatch, ubuntu, rows)
    convs = list(load_source("ubuntu", cfg()))
    keys = [c.meta["dialogue_key"] for c in convs if c.meta]
    assert len(set(keys)) == 3
    assert keys[0] == ubuntu.dialogue_key(
        rows[4]["Context"], rows[4]["Utterance"]
    )  # shared by all windows
    assert drop_counts() == {"ubuntu.label_0": 1, "ubuntu.collapsed_window": 2}


def test_ubuntu_reads_the_configured_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str]] = []

    def fake_hf_rows(
        hf_id: str, split: str = "train", revision: str | None = None
    ) -> Iterator[dict[str, Any]]:
        seen.append((hf_id, split))
        return iter([])

    monkeypatch.setattr(ubuntu, "hf_rows", fake_hf_rows)
    list(ubuntu.fetch_rows(cfg(hf_id="someone/else")))
    assert seen == [("someone/else", "train")]


def test_ubuntu_passes_share_one_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    revisions: list[str | None] = []

    def fake_hf_rows(
        hf_id: str, split: str = "train", revision: str | None = None
    ) -> Iterator[dict[str, Any]]:
        revisions.append(revision)
        return iter([])

    monkeypatch.setattr(ubuntu, "hf_rows", fake_hf_rows)
    monkeypatch.setattr(ubuntu, "hf_revision", lambda _id: "pinned123")
    assert list(ubuntu.load(cfg())) == []
    assert revisions == ["pinned123", "pinned123"]


def test_ubuntu_key_uses_first_two_turns() -> None:
    a = ubuntu.dialogue_key("hi __eou__ __eot__ ", "how do i mount ? __eou__")
    b = ubuntu.dialogue_key("hi __eou__ __eot__ how do i mount ? __eou__ __eot__ ", "sdb1")
    c = ubuntu.dialogue_key("hi __eou__ __eot__ ", "wifi dies __eou__")
    assert a == b and a != c  # same opener, different dialogue
    assert ubuntu.dialogue_key("", "") is None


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
    assert set(LOADERS) == {"abcd", "twitter", "ubuntu", "xlam", "bitext", "multidoc2dial", "jira"}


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


# --- drop counters, lineage, download, fetch errors ---------------------------------------------


def test_drop_counts_xlam_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, xlam, jsonl("xlam.jsonl"))
    list(load_source("xlam", cfg("base")))
    patch(monkeypatch, bitext, jsonl("bitext.jsonl"))
    list(load_source("bitext", cfg("negative")))
    patch(monkeypatch, twitter, jsonl("twitter.jsonl"))
    list(load_source("twitter", cfg()))
    assert drop_counts() == {"xlam.bad_json": 1, "bitext.empty": 1, "twitter.empty": 1}


def test_lineage_meta_from_hf_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{**r, "_hf_id": "org/name", "_hf_revision": "abc123"} for r in jsonl("bitext.jsonl")]
    patch(monkeypatch, bitext, rows)
    conv = next(load_source("bitext", cfg("negative")))
    assert conv.meta is not None
    assert (conv.meta["hf_id"], conv.meta["hf_revision"]) == ("org/name", "abc123")
    assert lineage_meta({}) == {}


def test_download_checks_sha_and_cleans_up(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    payload = b"abcd-bytes"
    monkeypatch.setattr(abcd.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(payload))
    dest = tmp_path / "x" / "abcd.json.gz"
    with pytest.raises(LoaderError, match="sha256"):
        abcd.download("https://example.com/f", dest, sha256="0" * 64)
    assert list(dest.parent.iterdir()) == []  # no .part left behind
    good = hashlib.sha256(payload).hexdigest()
    assert abcd.download("https://example.com/f", dest, sha256=good) == dest
    assert dest.read_bytes() == payload


def test_download_failure_is_loader_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def boom(url: str, timeout: int) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(abcd.urllib.request, "urlopen", boom)
    with pytest.raises(LoaderError, match="cannot download"):
        abcd.download("https://example.com/f", tmp_path / "a.gz")
    assert list(tmp_path.iterdir()) == []


def test_hf_rows_wraps_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = pytest.importorskip("datasets")

    def boom(*a: Any, **k: Any) -> Any:
        raise OSError("connection reset")

    monkeypatch.setattr(datasets, "load_dataset", boom)
    with pytest.raises(LoaderError, match="connection reset"):
        next(base.hf_rows("org/name"))


# --- configured revision reaches hf_rows and load_dataset (task G.5) -------------------------

_PIN = "878553003db208b7cb8797b26a43a461896db940"


@pytest.mark.parametrize("module", [twitter, bitext, xlam, ubuntu])
def test_configured_revision_reaches_hf_rows(monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
    seen: list[str | None] = []

    def fake_hf_rows(
        hf_id: str, split: str = "train", revision: str | None = None
    ) -> Iterator[dict[str, Any]]:
        seen.append(revision)
        return iter([])

    monkeypatch.setattr(module, "hf_rows", fake_hf_rows)
    monkeypatch.setattr(ubuntu, "hf_revision", lambda _id: "head-not-the-pin")
    list(module.load(SourceConfig(role="voice", hf_id="org/name", revision=_PIN)))
    assert seen and set(seen) == {_PIN}  # ubuntu: both passes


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
    rows = list(twitter.fetch_rows(src))
    assert calls == [{"hf_id": "org/name", "split": "train", "streaming": True, "revision": _PIN}]
    assert rows[0]["_hf_revision"] == _PIN  # lineage records the pin

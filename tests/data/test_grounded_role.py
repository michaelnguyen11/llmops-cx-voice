"""A ``grounded``-role source never enters the plain build (spec 3.4, ADR-018) [G.1]."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from cx_voice.common.config import DataConfig, DemacroConfig, SourceConfig
from cx_voice.common.schemas import Conversation
from cx_voice.data import build as build_mod
from cx_voice.data.demacro import demacro_all
from cx_voice.data.format import FormatReport, format_dataset
from cx_voice.data.publish import _source_rows

PERSONA = "persona"


def _cfg() -> DataConfig:
    return DataConfig.model_validate(
        {
            "output_repo": "org/data",
            "sources": {
                "abcd": {"role": "voice", "url": "https://example.com/abcd", "license": "MIT"},
                "multidoc2dial": {
                    "role": "grounded",
                    "url": "https://example.com/md2d",
                    "license": "Apache-2.0",
                },
            },
            "score": {"judge": {"backend": "anthropic", "model": "m"}},
            "mix": {"opd_prompts": {"voice": 1.0}},
            "split": {"test": 0.0, "eval": 0.0},
            "grounded": {
                "docs_source": "multidoc2dial",
                "retriever": {"backend": "multidoc2dial"},
                "filler_source": "abcd",
            },
        }
    )


def _conv(source: str, cid: str) -> Conversation:
    return Conversation.model_validate(
        {
            "conversation_id": f"{source}:{cid}",
            "source": source,
            "license": "MIT",
            "language": "en",
            "turns": [
                {"role": "customer", "text": "How do I renew my licence?"},
                {"role": "agent", "text": "You can renew it online."},
                {"role": "customer", "text": "Thanks, and the fee?"},
                {"role": "agent", "text": "It is 25 dollars."},
            ],
        }
    )


def test_load_all_skips_grounded_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []

    def fake_load(name: str, src: SourceConfig, limit: int | None = None) -> list[Any]:
        called.append(name)
        return [_conv(name, "1")]

    monkeypatch.setattr(build_mod, "load_source", fake_load)
    out = build_mod.load_all(_cfg(), None)
    assert called == ["abcd"]
    assert [c.source for c in out] == ["abcd"]


def test_format_excludes_grounded_conversations() -> None:
    rep = FormatReport()
    ds = format_dataset(
        [_conv("abcd", "1"), _conv("multidoc2dial", "1")],
        _cfg(),
        eval_version=1,
        persona=PERSONA,
        report=rep,
    )
    assert rep.excluded["grounded_source"] == 1
    assert all(r.source == "abcd" for r in ds.sft_train)
    assert not [i for i in ds.eval_items if i.source == "multidoc2dial"]


def test_demacro_passes_grounded_through() -> None:
    conv = _conv("multidoc2dial", "1")
    out = demacro_all([conv], DemacroConfig(), roles={"multidoc2dial": "grounded"})
    assert out == [conv]


def test_plain_card_does_not_list_grounded_sources() -> None:
    result = SimpleNamespace(manifest={"licenses": {"abcd": ["MIT"]}}, source_revisions={})
    rows = _source_rows(_cfg(), result)  # type: ignore[arg-type]
    assert any(r.startswith("| abcd |") for r in rows)
    assert not any("multidoc2dial" in r for r in rows)

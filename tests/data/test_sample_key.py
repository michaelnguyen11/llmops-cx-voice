"""The sample stage hashes the split code it uses, and its output did not move (task G.11).

``sample.split_key`` lives in ``cx_voice.data.splits`` (``format`` re-exports it). The pins below
were computed on main (bc55d8a) BEFORE the import and the stage key changed: sample output is
byte-identical. The budgeted sources are declared here: no repository config samples any more.
Offline, CPU only, no build.
"""

from __future__ import annotations

import hashlib
import json
import random
import string
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import DataConfig, SourceConfig, load_data_config
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data import build as build_mod
from cx_voice.data import format as format_mod
from cx_voice.data import sample as sample_mod
from cx_voice.data import splits as splits_mod
from cx_voice.data import stage_cache as sc
from cx_voice.data.sample import SampleReport, sample_for_scoring

ROOT = Path(__file__).resolve().parents[2]
ENV = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-judge"}
BUDGET = 1500  # below the synthetic voice turns, above abcd kept whole: the budget bites
# one whole and two sampled voice sources (labels of the source contract only)
SOURCES = {
    name: SourceConfig(role="voice", hf_id="org/name", weight=weight, sample=sample)
    for name, weight, sample in (
        ("abcd", 1.0, False),
        ("twitter", 0.5, True),
        ("ubuntu", 0.2, True),
    )
}

# sha256 over the stage output (jsonl_bytes of the kept conversations, in order) and its report,
# computed on main bc55d8a with this same test body.
PIN = "c72b11903a1567c1d5e495e8d92bc0466505a502b60e0fcda27ece0f2e06f575"


def _words(rng: random.Random) -> str:
    return " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(5))


def _conv(source: str, i: int, agent_turns: int, dialogue: str | None) -> Conversation:
    rng = random.Random(f"{source}:{i}")
    turns: list[Turn] = []
    for _ in range(agent_turns):
        turns.append(Turn(role="customer", text=_words(rng).capitalize() + "?"))
        turns.append(Turn(role="agent", text=_words(rng).capitalize() + "."))
    return Conversation(
        conversation_id=f"{source}:{i}",
        source=source,  # type: ignore[arg-type]
        license="MIT",
        turns=turns,
        language="en",
        meta={"dialogue_key": dialogue} if dialogue is not None else None,
    )


def _convs(cfg: DataConfig) -> list[Conversation]:
    out: list[Conversation] = []
    for name, src in sorted(cfg.sources.items()):
        if src.role != "voice":
            continue
        for i in range(250):
            # every third twitter/ubuntu conversation joins a 4-conversation dialogue group
            dialogue = f"{name}-d{i // 4}" if name != "abcd" and i % 3 == 0 else None
            out.append(_conv(name, i, 1 + (i * 7) % 5, dialogue))
    random.Random(7).shuffle(out)  # input order is arbitrary; output keeps it
    return out


def _digest() -> tuple[str, SampleReport]:
    cfg = load_data_config(ROOT / "configs/data/b2b-support.yaml", env=ENV)
    score = cfg.score.model_copy(update={"max_turns": BUDGET})
    cfg = cfg.model_copy(update={"score": score, "sources": SOURCES})
    rep = SampleReport()
    out = sample_for_scoring(_convs(cfg), cfg, rep)
    report = json.dumps(rep.as_dict(), sort_keys=True, default=str).encode()
    h = hashlib.sha256()
    h.update(sc.jsonl_bytes(out))
    h.update(report)
    return h.hexdigest(), rep


def test_sample_output_is_byte_identical() -> None:
    digest, rep = _digest()
    assert rep.turns_to_score <= BUDGET
    cut = [s for s in rep.by_source.values() if s.conversations_sampled < s.conversations_available]
    assert cut  # the budget really cut something
    assert digest == PIN


def test_split_key_is_one_function() -> None:
    assert sample_mod.split_key is splits_mod.split_key
    assert format_mod.split_key is splits_mod.split_key


def test_sample_key_hashes_the_splits_module(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_data_config(ROOT / "configs/data/b2b-support.yaml", env=ENV)
    before = build_mod._sample_key("a" * 64, cfg)
    assert before == build_mod._sample_key("a" * 64, cfg)
    real = sc.code_version

    def fake(modules: Any, libraries: Any = ()) -> dict[str, Any]:
        return real([m for m in modules if m is not splits_mod], libraries)

    monkeypatch.setattr(sc, "code_version", fake)
    assert build_mod._sample_key("a" * 64, cfg) != before

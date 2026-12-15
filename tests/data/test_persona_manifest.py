"""Persona versioning in the build (task 3.6): recorded in the manifest, nothing else moves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from build_helpers import StubJudge, make_cfg, no_pii, patch_loaders

from cx_voice.common.config import load_data_config
from cx_voice.common.prompts import load_prompt, persona_record
from cx_voice.data import publish
from cx_voice.data.build import BuildResult, build_dataset
from cx_voice.data.cli_ops import score_run_name
from cx_voice.data.format import data_config_hash

REPO = Path(__file__).resolve().parents[2]
PERSONA = REPO / "resources" / "persona.md"  # p4 from v3d
P3 = REPO / "resources" / "personas" / "p3-strict.md"


@pytest.fixture(autouse=True)
def _fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


def build(out: Path, persona: Path) -> BuildResult:
    return build_dataset(
        make_cfg(), out, eval_version=1, scorer=StubJudge(), analyzer=no_pii, persona_path=persona
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_manifest_records_persona_and_only_teacher_prompts_change(tmp_path: Path) -> None:
    a = build(tmp_path / "a", PERSONA)
    b = build(tmp_path / "b", P3)
    assert (
        a.manifest["persona"]
        == persona_record(PERSONA)
        == {"version": "p4", "sha256": a.manifest["persona"]["sha256"]}
    )
    assert b.manifest["persona"]["version"] == "p3-strict"
    assert a.manifest["persona"]["sha256"] != b.manifest["persona"]["sha256"]
    on_disk = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert on_disk["persona"] == a.manifest["persona"]
    # the persona enters the teacher prompts only: config hash and every other file are unchanged
    assert a.manifest["config_hash"] == b.manifest["config_hash"]
    for name, entry in a.manifest["files"].items():
        same = entry["sha256"] == b.manifest["files"][name]["sha256"]
        assert same == (name != "opsd/voice.jsonl"), name
    voice = _rows(tmp_path / "a" / "opsd" / "voice.jsonl")
    assert voice and all(load_prompt(PERSONA) in r["teacher_prompt"] for r in voice)
    assert all(
        load_prompt(P3) in r["teacher_prompt"] for r in _rows(tmp_path / "b/opsd/voice.jsonl")
    )


def test_card_and_params_show_persona() -> None:
    rec = {"version": "p1", "sha256": "ab" * 32}
    assert publish._persona_lines(rec) == [f"- Teacher persona: `p1` (sha256 `{'ab' * 32}`)"]
    assert publish._persona_params(rec) == {"persona_version": "p1", "persona_sha256": "ab" * 32}
    assert publish._persona_lines(None) == [] and publish._persona_params(None) == {}


def test_plain_config_hash_and_judge_store_are_pinned() -> None:
    """The persona is not part of the data config: the v1 config hash (for this org stand-in)
    and the v1 judge store name stay as they were before task 3.6."""
    env = {"HF_ORG": "example-org", "CXV_JUDGE_MODEL": "claude-opus-5-5"}
    cfg = load_data_config(REPO / "configs" / "data" / "phase-minus-1.yaml", env=env)
    assert data_config_hash(cfg) == "3da375e14954"
    assert score_run_name(cfg) == "judge-b6aac62a598b7319"

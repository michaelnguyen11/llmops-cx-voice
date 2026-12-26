"""Shared helpers for the 1.7 tests: a small config, fixture conversations, a stub judge."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from cx_voice.common.config import DataConfig, SourceConfig
from cx_voice.common.judge import JudgeItem, Usage, Verdict
from cx_voice.common.schemas import Conversation
from cx_voice.data import build as build_mod
from cx_voice.data.build import BuildResult, build_dataset
from cx_voice.data.redact import Span
from cx_voice.data.review import FIRST_QUESTIONS, SOURCE_QUESTIONS, Reviewer

FIXTURES = Path(__file__).parent / "fixtures"
PERSONA = Path(__file__).resolve().parents[2] / "resources" / "persona.md"

DATA: dict[str, Any] = {
    "output_repo": "acme/cx-voice-data",
    "sources": {
        "jira": {"role": "voice", "url": "https://example.com/jira", "license": "MIT"},
        "written": {"role": "voice", "hf_id": "x/written", "license": "CC-BY-NC-SA-4.0"},
        "multidoc2dial": {"role": "voice", "hf_id": "x/multidoc2dial", "license": "unknown"},
        "xlam": {"role": "base", "hf_id": "x/xlam", "license": "CC-BY-4.0"},
        "bitext": {"role": "negative", "hf_id": "x/bitext", "license": "CDLA-Sharing-1.0"},
    },
    "score": {"judge": {"backend": "anthropic", "model": "claude-test"}},
    "split": {"test": 0.3, "eval": 0.3, "seed": 42},
}


def make_cfg() -> DataConfig:
    return DataConfig.model_validate(DATA)


def write_config(tmp_path: Path) -> Path:
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump({"data": DATA}), encoding="utf-8")
    return path


def fixture_convs() -> list[Conversation]:
    lines = (FIXTURES / "format_input.jsonl").read_text().splitlines()
    convs = [Conversation.model_validate_json(ln) for ln in lines]
    for c in convs:  # the fixture carries score meta; a build starts from unscored data
        for key in ("turn_scores", "hard_flag_turns"):
            (c.meta or {}).pop(key, None)
    return convs


def no_pii(text: str) -> list[Span]:
    return []


class StubJudge:
    """Duck-typed Judge: every item scores 0.9."""

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        payload = {"score": 0.9, "reasons": "ok", "flags": []}
        return {it.custom_id: Verdict(it.custom_id, payload, None, Usage(), True) for it in items}


class ReviewJudge:
    """Answers yes to every review question, except ``no[custom_id]`` (a question)."""

    def __init__(self, no: dict[str, str] | None = None) -> None:
        self.no = no or {}
        self.items: list[JudgeItem] = []

    def run(self, items: Sequence[JudgeItem], *, mode: str = "batch") -> dict[str, Verdict]:
        self.items += items
        return {
            it.custom_id: Verdict(
                it.custom_id,
                {q: self.no.get(it.custom_id) != q for q in (*FIRST_QUESTIONS, *SOURCE_QUESTIONS)}
                | {"note": "ok"},
            )
            for it in items
        }


def pass_all_reviewer() -> Reviewer:
    return Reviewer(ReviewJudge(), ReviewJudge(), ReviewJudge())


def patch_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    convs = fixture_convs()

    def fake_load(name: str, src: SourceConfig, limit: int | None = None) -> list[Conversation]:
        rows = [c for c in convs if c.source == name]
        return rows if limit is None else rows[:limit]

    monkeypatch.setattr(build_mod, "load_source", fake_load)


def build_result(out_dir: Path, scorer: Any, **kw: Any) -> BuildResult:
    """Run the pipeline on the fixture (loaders are patched by the caller or autouse). As in
    ``run_build``, a scored build is reviewed; ``reviewer=None`` leaves the review out."""
    kw.setdefault("reviewer", pass_all_reviewer() if scorer is not None else None)
    return build_dataset(
        make_cfg(),
        out_dir,
        eval_version=1,
        scorer=scorer,
        analyzer=no_pii,
        persona_path=PERSONA,
        **kw,
    )

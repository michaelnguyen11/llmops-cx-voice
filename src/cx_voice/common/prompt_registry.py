"""Prompts the code uses, mirrored into the MLflow Prompt Registry (task 1.7).

The registry is for visibility and lineage only. The code stays the source of truth: it reads
``resources/*.md`` and never loads prompt text from MLflow at runtime. ``sync_prompts``
registers a new version only when the text's sha256 differs from the latest version's, tags it
(``sha256``, ``git_sha``) and moves the ``production`` alias to the version in use.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cx_voice.common.prompts import (
    RESOURCES_DIR,
    load_prompt,
    prompt_sha256,
    student_system,
)
from cx_voice.common.tracking import PromptSync, Tracker

STUDENT_SYSTEM = "cx-voice-student-system"
JUDGE_TURN_SCORE = "cx-voice-judge-turn-score"
JUDGE_PAIRWISE = "cx-voice-judge-pairwise"
TEACHER_PERSONA = "cx-voice-teacher-persona"
TAG_PREFIX = "cxv.prompt."


@dataclass(frozen=True)
class PromptDef:
    name: str
    text: str

    @property
    def sha256(self) -> str:
        return prompt_sha256(self.text)


def code_prompts() -> list[PromptDef]:
    """The exact texts the code uses (comments stripped as each consumer strips them)."""
    from cx_voice.data.score import load_rubric  # data scoring reads its rubric through this

    return [
        PromptDef(STUDENT_SYSTEM, student_system()),
        PromptDef(JUDGE_TURN_SCORE, load_rubric()),
        PromptDef(JUDGE_PAIRWISE, load_prompt(RESOURCES_DIR / "judge_rubric.md")),
        PromptDef(TEACHER_PERSONA, load_prompt(RESOURCES_DIR / "persona.md")),
    ]


def sync_prompts(
    tracker: Tracker, git_sha: str, defs: Sequence[PromptDef] | None = None
) -> dict[str, PromptSync]:
    """Register changed prompts; returns ``name -> PromptSync``. Raises ``TrackingError``."""
    return {
        d.name: tracker.sync_prompt(d.name, d.text, d.sha256, git_sha)
        for d in (defs if defs is not None else code_prompts())
    }


def prompt_tags(synced: Mapping[str, PromptSync]) -> dict[str, str]:
    """``cxv.prompt.<name> = <version>`` run tags."""
    return {f"{TAG_PREFIX}{n}": str(s.version) for n, s in synced.items()}

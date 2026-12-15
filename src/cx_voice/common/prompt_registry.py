"""Prompts the code uses, mirrored into the MLflow Prompt Registry (task 1.7).

The registry is for visibility and lineage only. The code stays the source of truth: it reads
``resources/*.md`` and never loads prompt text from MLflow at runtime. ``sync_prompts``
registers a new version only when the text's sha256 differs from the latest version's, tags it
(``sha256``, ``git_sha``) and moves the ``in-use`` alias (published, clean-tree builds only).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cx_voice.common.prompts import (
    RESOURCES_DIR,
    brand_template,
    load_prompt,
    prompt_sha256,
    serving_system,
    student_system,
)
from cx_voice.common.tracking import PromptSync, Tracker

STUDENT_SYSTEM = "cx-voice-student-system"
STUDENT_SYSTEM_BRAND = "cx-voice-student-system-brand"
SERVING_SYSTEM = "cx-voice-serving-system"
JUDGE_TURN_SCORE = "cx-voice-judge-turn-score"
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
    """The exact texts the code uses (comments stripped as each consumer strips them).

    The L2 pairwise rubric (``resources/judge_rubric.md``) joins when task 4.2 loads it.
    """
    from cx_voice.data.score import load_rubric  # data scoring reads its rubric through this

    return [
        PromptDef(STUDENT_SYSTEM, student_system()),
        PromptDef(STUDENT_SYSTEM_BRAND, brand_template()),
        PromptDef(SERVING_SYSTEM, serving_system()),
        PromptDef(JUDGE_TURN_SCORE, load_rubric()),
        PromptDef(TEACHER_PERSONA, load_prompt(RESOURCES_DIR / "persona.md")),
    ]


def sync_prompts(
    tracker: Tracker,
    git: tuple[str, bool],
    defs: Sequence[PromptDef] | None = None,
    *,
    create: bool = True,
    move_alias: bool = True,
) -> dict[str, PromptSync]:
    """Register changed prompts; returns ``name -> PromptSync``. Raises ``TrackingError``.

    ``git`` is ``(commit, dirty)``. The caller decides ``create`` (False: dirty ``--no-publish``
    build) and ``move_alias`` (True only for a clean tree, see :func:`alias_allowed`).
    """
    return {
        d.name: tracker.sync_prompt(
            d.name, d.text, d.sha256, git[0], git[1], create=create, move_alias=move_alias
        )
        for d in (defs if defs is not None else code_prompts())
    }


def alias_allowed(git: tuple[str, bool], *, publish: bool) -> bool:
    """``in-use`` moves only for a published build from a clean tree."""
    return publish and not git[1]


def prompt_tags(synced: Mapping[str, PromptSync]) -> dict[str, str]:
    """``cxv.prompt.<name> = <version>`` run tags (``unregistered`` when none was created)."""
    return {
        f"{TAG_PREFIX}{n}": "unregistered" if s.version is None else str(s.version)
        for n, s in synced.items()
    }

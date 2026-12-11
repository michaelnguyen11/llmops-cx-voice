"""Shared prompt resources (spec 2.6): the student system prompt and its content hash.

Training formatting (``cx_voice.data.format``), eval and serving all take the student system
message from here, so the model sees the same text everywhere. Each consumer records
:func:`student_system_sha256` (the format manifest does; eval and serve log it with their run), and
:func:`check_student_system` refuses a prompt whose hash differs from the one a dataset or model
was built with. Standard library only: no ``swift``, ``vllm``, ``trl`` or ``anthropic``.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

RESOURCES_DIR = Path(__file__).resolve().parents[3] / "resources"
STUDENT_SYSTEM_PATH = RESOURCES_DIR / "student_system.md"
PERSONA_PATH = RESOURCES_DIR / "persona.md"


class PromptMismatchError(ValueError):
    """A prompt's hash differs from the one recorded where it was built (dataset, model)."""


_COMMENT_LINES = re.compile(
    r"^[ \t]*<!--(?:(?!-->).)*-->[ \t]*(?:\r?\n|\Z)", re.MULTILINE | re.DOTALL
)
"""A comment that fills whole lines (one or several): removed with its line break.

The body never crosses a ``-->``, so a match cannot run on to a later comment and eat text.
"""
_COMMENT = re.compile(r"<!--(?:(?!-->).)*-->", re.DOTALL)
"""Any remaining (inline) comment."""


def load_prompt(path: Path) -> str:
    """Prompt text of a ``resources/*.md`` file: HTML comments removed, then stripped.

    A leading UTF-8 BOM is dropped. Comments may span lines; a comment filling whole lines is
    removed with its line break, so it leaves no blank line. An unterminated ``<!--`` or a stray
    ``-->`` is an error rather than prompt text.
    """
    raw = path.read_text(encoding="utf-8-sig")
    text = _COMMENT.sub("", _COMMENT_LINES.sub("", raw))
    if "<!--" in text or "-->" in text:
        raise ValueError(f"{path}: unbalanced HTML comment ('<!--' without '-->' or vice versa)")
    text = text.strip()
    if not text:
        raise ValueError(f"{path} holds no prompt text")
    return text


def prompt_sha256(text: str) -> str:
    """Hex SHA-256 of a prompt's UTF-8 text (what the model sees, not the file bytes)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def student_system(path: Path = STUDENT_SYSTEM_PATH) -> str:
    """The student system message (``resources/student_system.md``). Never the persona."""
    return load_prompt(path)


def student_system_sha256(path: Path = STUDENT_SYSTEM_PATH) -> str:
    """Content hash of :func:`student_system`; recorded as ``student_system_sha256``."""
    return prompt_sha256(student_system(path))


_PERSONA_VERSION = re.compile(
    r"\A\ufeff?\s*<!--(?:(?!-->).)*?\bpersona_version:\s*([A-Za-z0-9][A-Za-z0-9._-]*)", re.DOTALL
)
"""``persona_version: <id>`` inside the persona file's leading HTML comment.

The comment is not prompt text (:func:`load_prompt` drops it), so a version id changes neither
the teacher prompts nor :func:`persona_record`'s ``sha256``.
"""


def persona_version(path: Path = PERSONA_PATH) -> str:
    """The version id of a persona file (roadmap step 1, task 3.6). Missing: ``ValueError``."""
    found = _PERSONA_VERSION.match(path.read_text(encoding="utf-8"))
    if not found:
        raise ValueError(f"{path}: no 'persona_version: <id>' in the leading HTML comment")
    return found.group(1).rstrip(".-")  # "p1." or "p1-->": the id is "p1"


def persona_record(path: Path = PERSONA_PATH) -> dict[str, str]:
    """``{"version", "sha256"}`` of the teacher persona the OPSD teacher prompts are built with.

    ``sha256`` is :func:`prompt_sha256` of :func:`load_prompt` (the text in ``teacher_prompt``),
    not of the file bytes. Recorded in the dataset manifest (``persona``) and on OPSD runs.
    """
    return {"version": persona_version(path), "sha256": prompt_sha256(load_prompt(path))}


def check_student_system(expected_sha256: str, text: str | None = None) -> None:
    """Raise :class:`PromptMismatchError` if ``text`` (default: the repo prompt) has another hash.

    Eval and serve call this with the ``student_system_sha256`` of the dataset manifest (or the
    model's lineage) before generating, so a model is never scored or served under a system
    prompt it was not trained with.
    """
    actual = prompt_sha256(student_system() if text is None else text)
    if actual != expected_sha256:
        raise PromptMismatchError(
            f"student system prompt sha256 {actual} != expected {expected_sha256}"
        )

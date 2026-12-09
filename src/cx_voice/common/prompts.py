"""Shared prompt resources (spec 2.6): the student system prompt and its content hash.

Training formatting (``cx_voice.data.format``), eval and serving all take the student system
message from here, so the model sees the same text everywhere. Each consumer records
:func:`student_system_sha256` (the format manifest does; eval and serve log it with their run), and
:func:`check_student_system` refuses a prompt whose hash differs from the one a dataset or model
was built with. Standard library only: no ``swift``, ``vllm``, ``trl`` or ``anthropic``.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

RESOURCES_DIR = Path(__file__).resolve().parents[3] / "resources"
STUDENT_SYSTEM_PATH = RESOURCES_DIR / "student_system.md"


class PromptMismatchError(ValueError):
    """A prompt's hash differs from the one recorded where it was built (dataset, model)."""


def load_prompt(path: Path) -> str:
    """Prompt text of a ``resources/*.md`` file: ``<!--`` comment lines dropped, stripped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(ln for ln in lines if not ln.lstrip().startswith("<!--")).strip()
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

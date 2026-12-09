"""Shared student system prompt and its hash (spec 2.6) [1.6]."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from cx_voice.common.prompts import (
    STUDENT_SYSTEM_PATH,
    PromptMismatchError,
    check_student_system,
    load_prompt,
    prompt_sha256,
    student_system,
    student_system_sha256,
)

# The text format.py used as STUDENT_SYSTEM before it moved to resources/ (unchanged by the move).
FORMER_STUDENT_SYSTEM = "You are a customer support agent chatting with a customer."
REPO = Path(__file__).resolve().parents[2]


def test_resource_lives_in_repo_resources() -> None:
    assert STUDENT_SYSTEM_PATH == REPO / "resources" / "student_system.md"
    assert STUDENT_SYSTEM_PATH.is_file()


def test_text_is_unchanged_by_the_move() -> None:
    assert student_system() == FORMER_STUDENT_SYSTEM


def test_hash_is_sha256_of_the_prompt_text() -> None:
    expected = hashlib.sha256(FORMER_STUDENT_SYSTEM.encode()).hexdigest()
    assert student_system_sha256() == prompt_sha256(student_system()) == expected
    assert len(expected) == 64


def test_student_prompt_is_not_the_persona() -> None:
    persona = load_prompt(REPO / "resources" / "persona.md")
    assert student_system() not in persona and persona not in student_system()


def test_comment_lines_do_not_change_the_hash(tmp_path: Path) -> None:
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("<!-- one note -->\nBe brief.\n")
    b.write_text("<!-- another note -->\n\nBe brief.")
    assert student_system(a) == student_system(b) == "Be brief."
    assert student_system_sha256(a) == student_system_sha256(b)
    c = tmp_path / "c.md"
    c.write_text("Be brief!\n")
    assert student_system_sha256(c) != student_system_sha256(a)


def test_empty_prompt_is_an_error(tmp_path: Path) -> None:
    p = tmp_path / "empty.md"
    p.write_text("<!-- only a comment -->\n\n")
    with pytest.raises(ValueError, match="no prompt text"):
        load_prompt(p)


def test_check_student_system() -> None:
    check_student_system(student_system_sha256())
    check_student_system(prompt_sha256("x"), "x")
    with pytest.raises(PromptMismatchError, match="sha256"):
        check_student_system(student_system_sha256(), "You are a helpful assistant.")
    with pytest.raises(PromptMismatchError):
        check_student_system("0" * 64)


def test_loader_imports_no_gpu_or_judge_stack() -> None:
    code = (
        "import sys, cx_voice.common.prompts\n"
        "bad = {'swift', 'vllm', 'trl', 'unsloth', 'anthropic', 'torch'} & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

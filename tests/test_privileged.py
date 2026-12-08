"""Privileged teacher prompt: student and teacher views (spec 2.3)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from cx_voice.common.schemas import OPSDRow
from cx_voice.train.privileged import build_teacher_prompt, teacher_messages

PERSONA = (Path(__file__).resolve().parents[1] / "resources" / "persona.md").read_text()

MESSAGES = [
    {"role": "system", "content": "You are Ozzy."},
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "Hey, what's up?"},
    {"role": "user", "content": "My scan keeps failing with error 42."},
]


def test_teacher_prompt_has_persona_and_customer_turn_last() -> None:
    prompt = build_teacher_prompt(MESSAGES, PERSONA)
    assert "Never claim to be human" in prompt
    assert prompt.endswith("My scan keeps failing with error 42.")


def test_exemplars_included_before_customer_turn() -> None:
    prompt = build_teacher_prompt(MESSAGES, PERSONA, ["Which version are you on?"])
    assert prompt.index("Which version are you on?") < prompt.index("error 42")


def test_empty_persona_and_bad_tail_rejected() -> None:
    with pytest.raises(ValueError):
        build_teacher_prompt(MESSAGES, "  ")
    with pytest.raises(ValueError):
        build_teacher_prompt(MESSAGES[:3], PERSONA)


def test_student_unchanged_and_teacher_differs_only_in_last_user() -> None:
    student = copy.deepcopy(MESSAGES)
    tp = build_teacher_prompt(MESSAGES, PERSONA)
    teacher = teacher_messages(MESSAGES, tp)
    assert student == MESSAGES
    assert teacher[:-1] == student[:-1]
    assert teacher[-1] == {"role": "user", "content": tp}
    assert teacher[-1] != student[-1]


def test_replaces_last_user_not_trailing_non_user() -> None:
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    out = teacher_messages(msgs, "T")
    assert out == [{"role": "user", "content": "T"}, {"role": "assistant", "content": "b"}]


def test_works_with_opsd_row() -> None:
    raw = [{"role": m["role"], "content": m["content"]} for m in MESSAGES]
    tp = build_teacher_prompt(raw, PERSONA)
    row = OPSDRow(
        id="r1",
        source="cx",
        license="internal",
        messages=raw,  # type: ignore[arg-type]
        teacher_prompt=tp,
        teacher_id="voice",
    )
    assert row.teacher_prompt is not None
    msgs = [m.model_dump() for m in row.messages]
    teacher = teacher_messages(msgs, row.teacher_prompt)
    assert teacher[-1]["content"] == tp
    assert row.messages[-1].content in teacher[-1]["content"]
    assert [m["content"] for m in msgs][:-1] == [m["content"] for m in teacher][:-1]


def test_teacher_messages_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError):
        teacher_messages(MESSAGES, "")

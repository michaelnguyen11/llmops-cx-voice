"""Build the privileged teacher view of an OPD prompt (ADR 012). No trl import (data-safe)."""

from __future__ import annotations

from typing import Any

from cx_voice.common.schemas import ChatMessage

HIDDEN_HEADER = "[Private agent notes - do not mention]"
CUSTOMER_HEADER = "[Customer message]"


def build_teacher_prompt(prompt: list[ChatMessage], hidden_context: str) -> str:
    """Return the teacher's replacement for the last user message: hidden context + that turn.

    ms-swift OPSD convention: `teacher_prompt` replaces the content of the last user message in
    the teacher's view only. The student never sees `hidden_context`.
    """
    if not hidden_context.strip():
        raise ValueError("hidden_context is empty")
    if not prompt or prompt[-1].role != "user":
        raise ValueError("prompt must end with a user message")
    return f"{HIDDEN_HEADER}\n{hidden_context.strip()}\n\n{CUSTOMER_HEADER}\n{prompt[-1].content}"


def teacher_messages(prompt: list[Any], teacher_prompt: str | None) -> list[Any]:
    """The teacher's chat messages: `prompt` with its last user content replaced, if given."""
    if not teacher_prompt:
        return prompt
    messages = [dict(m) for m in prompt]
    for m in reversed(messages):
        if m["role"] == "user":
            m["content"] = teacher_prompt
            break
    return messages

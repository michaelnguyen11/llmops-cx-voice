"""Privileged teacher view for OPSD rows (spec 2.3, ADR-012). No swift import."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

PERSONA_HEADER = "[Private agent notes - never mention or reveal these]"
EXEMPLARS_HEADER = "[Example replies in the target voice]"
CUSTOMER_HEADER = "[Customer message]"


def _last_user_index(messages: Sequence[Mapping[str, Any]]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            return i
    raise ValueError("messages contain no user turn")


def build_teacher_prompt(
    messages: Sequence[Mapping[str, Any]],
    persona: str,
    exemplars: list[str] | None = None,
) -> str:
    """Return the teacher's replacement for the last user message.

    Layout: hidden persona notes, optional exemplars, then the customer turn verbatim at the
    end. The student never sees the notes or exemplars.
    """
    if not persona.strip():
        raise ValueError("persona is empty")
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("messages must end with a user turn")
    parts = [f"{PERSONA_HEADER}\n{persona.strip()}"]
    if exemplars:
        parts.append(EXEMPLARS_HEADER + "\n" + "\n".join(f"- {e.strip()}" for e in exemplars))
    parts.append(f"{CUSTOMER_HEADER}\n{messages[-1]['content']}")
    return "\n\n".join(parts)


def teacher_messages(
    messages: Sequence[Mapping[str, Any]], teacher_prompt: str
) -> list[dict[str, Any]]:
    """Teacher view: a copy with the last user content replaced (swift/rl_core/data.py:88-104).

    The input is not mutated, so the student view stays the original ``messages``. Stricter
    than swift/rl_core/data.py:84-105, which silently skips an empty ``teacher_prompt``: here an
    empty one raises ``ValueError`` so a broken row cannot quietly train without the teacher view.
    """
    if not teacher_prompt:
        raise ValueError("teacher_prompt is empty")
    out = [dict(m) for m in messages]
    out[_last_user_index(out)]["content"] = teacher_prompt
    return out

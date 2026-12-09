"""Row contracts shared by every workstream (docs/specs/specification.md section 2).

Contract module: change it only in a ``contract:`` PR that also updates the specification.
Every row model forbids unknown keys and checks its shape, so a malformed row fails before
it is published. Training rows (:class:`SFTRow`, :class:`OPSDRow`) are in ms-swift's dataset
format (``messages`` plus extra columns) and are written to JSONL with
``row.model_dump(mode="json", exclude_none=True)``.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Source = Literal["abcd", "twitter", "ubuntu", "xlam", "bitext", "feedback", "cx"]
"""Data sources (spec 2.1). ``cx`` is real CX data, added after Phase -1."""

TurnRole = Literal["customer", "agent", "tool"]
MessageRole = Literal["system", "user", "assistant", "tool"]

TeacherId = Literal["voice", "base"]
"""OPSD row routing (spec 2.3); also the ``mix.opd_prompts`` keys in the data config."""

EvalKind = Literal["voice", "tool", "policy", "slop_negative"]
FeedbackMode = Literal["blind_review", "draft_edit"]
FeedbackDecision = Literal["prefer_model", "prefer_human", "tie", "send", "edit", "reject"]

DECISIONS_BY_MODE: dict[str, frozenset[str]] = {
    "blind_review": frozenset({"prefer_model", "prefer_human", "tie"}),
    "draft_edit": frozenset({"send", "edit", "reject"}),
}

_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")


class RowModel(BaseModel):
    """Base for all rows: unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")


# --- 2.1 Conversation (loader output, internal) --------------------------------------------


class Turn(RowModel):
    role: TurnRole
    text: str
    ts: str | None = None
    action: dict[str, Any] | None = None


class Conversation(RowModel):
    """Output of every loader (spec 2.1)."""

    conversation_id: str = Field(pattern=r"^[a-z_]+:.+$")
    """``<source>:<original id>``."""
    source: Source
    license: str = Field(min_length=1)
    """SPDX-style id or ``unknown``."""
    turns: list[Turn] = Field(min_length=1)
    intent: str | None = None
    meta: dict[str, Any] | None = None
    language: str = Field(pattern=r"^[a-z]{2}$")
    """ISO 639-1."""

    @model_validator(mode="after")
    def _id_prefix_matches_source(self) -> Conversation:
        prefix = self.conversation_id.split(":", 1)[0]
        if prefix != self.source:
            raise ValueError(
                f"conversation_id must start with '{self.source}:', got '{self.conversation_id}'"
            )
        return self


# --- ms-swift chat messages ------------------------------------------------------------------


class Message(RowModel):
    """One chat message in ms-swift's ``messages`` format."""

    role: MessageRole
    content: str


def _check_messages(messages: list[Message], *, last: MessageRole, what: str) -> None:
    """Shared shape rules: system only first, at least one user turn, given last role."""
    for i, m in enumerate(messages):
        if m.role == "system" and i != 0:
            raise ValueError(f"{what}: a system message may only be the first message")
    if not any(m.role == "user" for m in messages):
        raise ValueError(f"{what}: needs at least one user message")
    if messages[-1].role != last:
        raise ValueError(f"{what}: must end with a '{last}' message, got '{messages[-1].role}'")
    if not messages[-1].content.strip():
        raise ValueError(f"{what}: the last message must not be empty")


class LineageRow(RowModel):
    """Lineage columns carried by every published row: training rows and eval items (FR-D9, NFR-7).

    ``source`` uses the names of ``Conversation.source`` and the data config's ``sources`` keys;
    ``license`` is that source's licence string (SPDX-style id or ``unknown``).
    """

    id: str = Field(min_length=1)
    source: Source
    license: str = Field(min_length=1)


# --- 2.2 SFT row ----------------------------------------------------------------------------


class SFTRow(LineageRow):
    """``sft/{train,dev}.jsonl`` (spec 2.2). The last message is the target agent turn.

    The SFT config trains on that turn only (``loss_scale: last_round``).
    """

    messages: list[Message] = Field(min_length=2)
    score: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _shape(self) -> SFTRow:
        _check_messages(self.messages, last="assistant", what="SFT row messages")
        return self


# --- 2.3 OPSD prompt row --------------------------------------------------------------------


class OPSDRow(LineageRow):
    """``opsd/voice.jsonl`` and ``opsd/base.jsonl`` (spec 2.3).

    ``messages`` end with the customer (``user``) turn; the student generates the reply.
    ``teacher_prompt`` replaces the last user message for the teacher only (ms-swift
    ``swift/rl_core/data.py``). Voice rows must carry it and it must contain the customer
    turn; base rows (tools, policy) have none. ``tools`` belongs to base rows only.
    """

    messages: list[Message] = Field(min_length=1)
    teacher_prompt: str | None = Field(default=None, min_length=1)
    teacher_id: TeacherId
    tools: list[dict[str, Any]] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> OPSDRow:
        _check_messages(self.messages, last="user", what="OPSD row messages")
        if self.teacher_id == "voice":
            if self.teacher_prompt is None:
                raise ValueError("voice rows need a teacher_prompt (privileged OPSD view)")
            if self.messages[-1].content not in self.teacher_prompt:
                raise ValueError("teacher_prompt must contain the customer turn it replaces")
            if self.tools is not None:
                raise ValueError("tools belong to base rows only")
        elif self.teacher_prompt is not None:
            raise ValueError("teacher_prompt is for voice rows only")
        return self


# --- 2.4 Eval item --------------------------------------------------------------------------


def _check_tool_specs(tools: list[dict[str, Any]]) -> None:
    """Each tool is an OpenAI function spec: ``{"type": "function", "function": {"name": ...}}``."""
    for i, t in enumerate(tools):
        fn = t.get("function")
        if t.get("type") != "function" or not isinstance(fn, dict):
            raise ValueError(f"tools[{i}] must be {{'type': 'function', 'function': {{...}}}}")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"tools[{i}].function.name must be a non-empty string")


def _check_expected_tool_call(expected: dict[str, Any], tool_names: set[str]) -> None:
    """``{"calls": [{"name": str, "arguments": dict}, ...]}``, every call to an offered tool."""
    if set(expected) != {"calls"}:
        raise ValueError(
            f"expected_tool_call must have exactly the key 'calls', got {sorted(expected)}"
        )
    calls = expected["calls"]
    if not isinstance(calls, list) or not calls:
        raise ValueError("expected_tool_call.calls must be a non-empty list")
    for i, c in enumerate(calls):
        if not isinstance(c, dict) or set(c) != {"name", "arguments"}:
            raise ValueError(f"expected_tool_call.calls[{i}] must be {{'name', 'arguments'}}")
        if not isinstance(c["name"], str) or not c["name"]:
            raise ValueError(f"expected_tool_call.calls[{i}].name must be a non-empty string")
        if not isinstance(c["arguments"], dict):
            raise ValueError(f"expected_tool_call.calls[{i}].arguments must be an object")
        if c["name"] not in tool_names:
            raise ValueError(f"expected_tool_call.calls[{i}] calls '{c['name']}', not in tools")


class EvalItem(LineageRow):
    """``eval/eval-vE.jsonl`` (spec 2.4), frozen per eval version.

    ``context`` is the conversation up to an agent turn; ``reference`` is the real agent
    reply. ``source`` and ``license`` are the lineage columns of the conversation the item came
    from (``id`` starts with ``<source>:``), so a frozen set can be filtered by source or licence.
    ``tools`` is the list of OpenAI function specs available in that context (ms-swift's ``tools``
    column), required for ``tool`` items and absent otherwise, like ``expected_tool_call``, which
    is ``{"calls": [{"name", "arguments"}, ...]}`` and may only call tools listed in ``tools``.
    """

    context: list[Message] = Field(min_length=1)
    reference: str = Field(min_length=1)
    kind: EvalKind
    expected_tool_call: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> EvalItem:
        if self.context[-1].role == "assistant":
            raise ValueError("eval context must end before the agent turn (not with 'assistant')")
        if not self.id.startswith(f"{self.source}:"):
            raise ValueError(f"eval id must start with '{self.source}:', got '{self.id}'")
        is_tool = self.kind == "tool"
        if is_tool != (self.expected_tool_call is not None):
            raise ValueError("expected_tool_call is required for tool items and only for them")
        if is_tool != (self.tools is not None):
            raise ValueError("tools is required for tool items and only for them")
        if self.tools is not None and self.expected_tool_call is not None:
            _check_tool_specs(self.tools)
            names = {t["function"]["name"] for t in self.tools}
            _check_expected_tool_call(self.expected_tool_call, names)
        return self


# --- 2.5 Feedback record --------------------------------------------------------------------


class FeedbackRecord(RowModel):
    """UAT review (spec 2.5). ``reviewer`` is a pseudonymous ID, never an email address."""

    trace_id: str = Field(min_length=1)
    model_version: str = Field(pattern=r"^v\d+$")
    mode: FeedbackMode
    decision: FeedbackDecision
    draft: str | None = None
    final_text: str | None = None
    reason: str | None = None
    flags: list[str] = Field(default_factory=list)
    reviewer: str = Field(min_length=1)

    @field_validator("reviewer")
    @classmethod
    def _pseudonymous(cls, v: str) -> str:
        if "@" in v or _EMAIL.search(v):
            raise ValueError("reviewer must be a pseudonymous ID, not an email address")
        return v

    @model_validator(mode="after")
    def _decision_fits_mode(self) -> FeedbackRecord:
        if self.decision not in DECISIONS_BY_MODE[self.mode]:
            allowed = sorted(DECISIONS_BY_MODE[self.mode])
            raise ValueError(f"decision '{self.decision}' is not valid for {self.mode}: {allowed}")
        return self

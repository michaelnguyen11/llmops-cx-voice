"""Data contracts shared by every package (docs/specs/specification.md, section 2).

These models are the interface between workstreams. Change them only through a reviewed PR
that also updates the specification.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class Source(StrEnum):
    ABCD = "abcd"
    TWITTER = "twitter"
    UBUNTU = "ubuntu"
    XLAM = "xlam"
    BITEXT = "bitext"
    FEEDBACK = "feedback"
    CX = "cx"  # real CX data, added after Phase -1


class Role(StrEnum):
    CUSTOMER = "customer"
    AGENT = "agent"
    TOOL = "tool"


class TeacherId(StrEnum):
    VOICE = "voice"
    BASE = "base"


class EvalKind(StrEnum):
    VOICE = "voice"
    TOOL = "tool"
    POLICY = "policy"
    SLOP_NEGATIVE = "slop_negative"


class FeedbackMode(StrEnum):
    BLIND_REVIEW = "blind_review"
    DRAFT_EDIT = "draft_edit"


class FeedbackDecision(StrEnum):
    PREFER_MODEL = "prefer_model"
    PREFER_HUMAN = "prefer_human"
    TIE = "tie"
    SEND = "send"
    EDIT = "edit"
    REJECT = "reject"


class Turn(BaseModel):
    role: Role
    text: str
    ts: str | None = None
    action: dict[str, Any] | None = None


class Conversation(BaseModel):
    """Output of every loader (spec 2.1)."""

    conversation_id: str = Field(pattern=r"^[a-z_]+:.+$")
    source: Source
    license: str
    turns: list[Turn] = Field(min_length=1)
    intent: str | None = None
    language: str = Field(min_length=2, max_length=2)
    meta: dict[str, Any] = Field(default_factory=dict)

    def agent_turn_count(self) -> int:
        return sum(1 for t in self.turns if t.role is Role.AGENT)


class ChatMessage(BaseModel):
    role: str  # "system" | "user" | "assistant" | "tool", in the model's chat format
    content: str


class SFTRecord(BaseModel):
    """Spec 2.2. Loss is computed on messages[target_turn] only."""

    id: str
    messages: list[ChatMessage] = Field(min_length=2)
    target_turn: int
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    source: Source
    license: str

    @model_validator(mode="after")
    def _target_is_assistant(self) -> SFTRecord:
        if not 0 <= self.target_turn < len(self.messages):
            raise ValueError("target_turn out of range")
        if self.messages[self.target_turn].role != "assistant":
            raise ValueError("target_turn must point at an assistant message")
        return self


class OPDPrompt(BaseModel):
    """Spec 2.3. The prompt ends with a customer (user) turn.

    ``teacher_prompt`` is the privileged OPSD view (ADR 012), in the ms-swift convention: it
    replaces the content of the last user message for the teacher only (persona + the customer
    turn). ``None`` means the teacher reads ``prompt`` unchanged.
    """

    id: str
    prompt: list[ChatMessage] = Field(min_length=1)
    teacher_prompt: str | None = Field(default=None, min_length=1)
    teacher_id: TeacherId
    tools: list[dict[str, Any]] | None = None
    source: Source
    license: str

    @model_validator(mode="after")
    def _ends_with_user(self) -> OPDPrompt:
        if self.prompt[-1].role != "user":
            raise ValueError("OPD prompt must end with a user message")
        if self.teacher_prompt is not None and self.prompt[-1].content not in self.teacher_prompt:
            raise ValueError("teacher_prompt must contain the customer turn it replaces")
        return self


class EvalItem(BaseModel):
    """Spec 2.4. Frozen per eval version."""

    id: str
    context: list[ChatMessage] = Field(min_length=1)
    reference: str
    kind: EvalKind
    expected_tool_call: dict[str, Any] | None = None


class FeedbackRecord(BaseModel):
    """Spec 2.5."""

    trace_id: str  # MLflow trace ID
    model_version: str = Field(pattern=r"^v\d+$")
    mode: FeedbackMode
    decision: FeedbackDecision
    draft: str | None = None
    final_text: str | None = None
    reason: str | None = None
    flags: list[str] = Field(default_factory=list)
    reviewer: str

"""Row contracts of spec section 2 [R.4]."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from cx_voice.common.schemas import (
    Conversation,
    EvalItem,
    FeedbackRecord,
    OPSDRow,
    SafetyPrompt,
    SFTRow,
)

LINEAGE = {"id": "jira:1#3", "source": "jira", "license": "MIT"}
USER = {"role": "user", "content": "my order never arrived"}
AGENT = {"role": "assistant", "content": "Sorry about that, let me check."}


def _sft(**kw: Any) -> dict[str, Any]:
    return {**LINEAGE, "messages": [USER, AGENT], **kw}


def _opsd(**kw: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        **LINEAGE,
        "messages": [{"role": "system", "content": "sys"}, USER],
        "teacher_id": "voice",
        "teacher_prompt": "Persona notes...\n\nmy order never arrived",
    }
    row.update(kw)
    return row


# --- Conversation ---------------------------------------------------------------------------


def test_conversation_ok() -> None:
    c = Conversation.model_validate(
        {
            "conversation_id": "jira:42",
            "source": "jira",
            "license": "MIT",
            "language": "en",
            "turns": [{"role": "customer", "text": "hi"}, {"role": "agent", "text": "hey"}],
        }
    )
    assert c.turns[1].role == "agent"


def test_jira_is_a_source() -> None:
    row = {
        "conversation_id": "jira:SERVER-42",
        "source": "jira",
        "license": "CC-BY-4.0",
        "language": "en",
        "turns": [{"role": "customer", "text": "mongod exits"}, {"role": "agent", "text": "logs?"}],
    }
    assert Conversation.model_validate(row).source == "jira"
    assert SFTRow.model_validate(_sft(id="jira:SERVER-42#1", source="jira")).source == "jira"
    with pytest.raises(ValidationError):
        Conversation.model_validate({**row, "conversation_id": "written:42"})  # prefix != source


def test_written_is_a_source() -> None:
    """Text written for the project and approved by the owner: labelled as such, never as human."""
    assert (
        SFTRow.model_validate(_sft(id="written:greeting-1", source="written")).source == "written"
    )


def test_opswat_docs_is_a_source() -> None:
    """Replies Claude wrote from OPSWAT's public pages (ADR-023): never under a human source."""
    row = {
        "conversation_id": "opswat_docs:q01.1",
        "source": "opswat_docs",
        "license": "LicenseRef-opswat-docs-ai-written",
        "language": "en",
        "turns": [{"role": "customer", "text": "It loops"}, {"role": "agent", "text": "Relay."}],
    }
    assert Conversation.model_validate(row).source == "opswat_docs"
    assert SFTRow.model_validate(_sft(id="opswat_docs:q01.1#1", source="opswat_docs"))
    with pytest.raises(ValidationError):
        Conversation.model_validate({**row, "source": "jira"})  # prefix != source


@pytest.mark.parametrize(
    "patch",
    [
        {"conversation_id": "written:42"},  # prefix != source
        {"conversation_id": "42"},
        {"source": "reddit"},
        {"language": "eng"},
        {"turns": []},
        {"turns": [{"role": "user", "text": "hi"}]},  # customer/agent/tool only
        {"extra": 1},
    ],
)
def test_conversation_rejects(patch: dict[str, Any]) -> None:
    base = {
        "conversation_id": "jira:42",
        "source": "jira",
        "license": "MIT",
        "language": "en",
        "turns": [{"role": "customer", "text": "hi"}],
    }
    with pytest.raises(ValidationError):
        Conversation.model_validate({**base, **patch})


# --- SFT ------------------------------------------------------------------------------------


def test_sft_ok_and_jsonl_shape() -> None:
    row = SFTRow.model_validate(_sft(score=0.8))
    dumped = row.model_dump(mode="json", exclude_none=True)
    assert set(dumped) == {"id", "source", "license", "messages", "score"}


@pytest.mark.parametrize(
    "patch",
    [
        {"messages": [AGENT, USER]},  # must end with assistant
        {"messages": [AGENT]},
        {"messages": [{"role": "system", "content": "s"}, AGENT]},  # no user turn
        {"messages": [USER, {"role": "system", "content": "s"}, AGENT]},  # system not first
        {"messages": [USER, {"role": "assistant", "content": "  "}]},  # empty target
        {"messages": [USER, {"role": "agent", "content": "x"}]},  # spec roles only
        {"score": 1.5},
        {"license": ""},
        {"source": "nope"},
        {"target_turn": 1},  # unknown key
    ],
)
def test_sft_rejects(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SFTRow.model_validate(_sft(**patch))


def test_sft_requires_lineage() -> None:
    with pytest.raises(ValidationError):
        SFTRow.model_validate({"messages": [USER, AGENT]})


# --- SFT tool rows (task 3.2) ------------------------------------------------------------------

SYS = {"role": "system", "content": "You are a customer support agent chatting with a customer."}
TOOLS = [{"type": "function", "function": {"name": "get_order", "parameters": {"type": "object"}}}]


def _call(name: str = "get_order", **args: Any) -> dict[str, str]:
    return {"role": "tool_call", "content": json.dumps({"name": name, "arguments": args})}


def _tool_row(**kw: Any) -> dict[str, Any]:
    row = {**LINEAGE, "messages": [SYS, USER, _call(order_id="A1"), _call(order_id="B2")]}
    return {**row, "tools": TOOLS, **kw}


def test_sft_tool_row_ok() -> None:
    row = SFTRow.model_validate(_tool_row())
    dumped = row.model_dump(mode="json", exclude_none=True)
    assert set(dumped) == {"id", "source", "license", "messages", "tools"}
    assert [m["role"] for m in dumped["messages"]][-2:] == ["tool_call", "tool_call"]


@pytest.mark.parametrize(
    "patch",
    [
        {"messages": [SYS, USER, AGENT]},  # tools set but no tool_call target
        {"messages": [SYS, USER, _call(order_id="A1"), AGENT]},  # calls must be last
        {"messages": [SYS, _call(order_id="A1")]},  # no user turn before the call
        {"messages": [SYS, USER, AGENT, _call(order_id="A1")]},  # calls follow a user turn
        {"messages": [SYS, USER, _call("cancel_order")]},  # tool not offered
        {"messages": [SYS, USER, {"role": "tool_call", "content": "get_order(A1)"}]},  # not JSON
        {"messages": [SYS, USER, {"role": "tool_call", "content": '{"name": "get_order"}'}]},
        {"tools": [{"type": "function", "function": {}}]},  # tool without a name
        {"tools": []},
        {"score": 0.9},
        {"variant": "grounded"},
        {"rag_context": [{"id": "c1", "title": "t", "content": "c"}]},
        {"retrieval": {"backend": "x"}},
        {  # arguments as a JSON string: ms-swift would take it, the contract wants an object
            "messages": [
                SYS,
                USER,
                {"role": "tool_call", "content": '{"name": "get_order", "arguments": "{}"}'},
            ]
        },
        {  # an extra key in the call
            "messages": [
                SYS,
                USER,
                {"role": "tool_call", "content": '{"name": "get_order", "arguments": {}, "id": 1}'},
            ]
        },
    ],
)
def test_sft_tool_row_rejects(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SFTRow.model_validate(_tool_row(**patch))


RESULT = {"role": "tool", "content": "Order found."}


def _voice_shapes(history: list[dict[str, Any]]) -> None:
    """Validate ``history`` as the history of every voice row type."""
    SFTRow.model_validate(_sft(messages=[*history, AGENT]))
    OPSDRow.model_validate(_opsd(messages=[*history, USER]))
    EvalItem.model_validate({**LINEAGE, "context": history, "reference": "ok", "kind": "voice"})


@pytest.mark.parametrize(
    "tail",
    [
        [_call(order_id="A1"), RESULT],
        [_call(order_id="A1"), RESULT, _call(), RESULT],
        [_call(order_id="A1"), _call(), RESULT, RESULT],
        [AGENT, _call(order_id="A1"), RESULT],
        [AGENT, RESULT],  # a bare result after an agent turn (datasets up to v3k)
    ],
)
def test_answered_tool_calls_are_allowed_in_voice_histories(tail: list[dict[str, Any]]) -> None:
    _voice_shapes([SYS, USER, *tail])


@pytest.mark.parametrize(
    ("history", "match"),
    [
        ([USER, _call(order_id="A1"), USER], "not answered"),
        ([USER, _call(order_id="A1")], "not answered"),
        ([USER, _call(), _call(), RESULT], "not answered"),
        ([USER, _call(), RESULT, RESULT], "not answered"),
        ([SYS, _call(order_id="A1"), RESULT, USER], "after a user message"),
        ([USER, {"role": "tool_call", "content": "lookup"}, RESULT], "not JSON"),
        ([USER, {"role": "tool_call", "content": '{"name": "x"}'}, RESULT], "must be"),
        ([USER, {"role": "tool_call", "content": '{"name": "", "arguments": {}}'}, RESULT], "name"),
        (
            [USER, {"role": "tool_call", "content": '{"name": "x", "arguments": []}'}, RESULT],
            "arguments",
        ),
    ],
)
def test_malformed_history_tool_calls_are_rejected(
    history: list[dict[str, Any]], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        SFTRow.model_validate(_sft(messages=[*history, AGENT]))
    with pytest.raises(ValidationError, match=match):
        OPSDRow.model_validate(_opsd(messages=[*history, USER]))
    with pytest.raises(ValidationError, match=match):
        EvalItem.model_validate({**LINEAGE, "context": history, "reference": "ok", "kind": "voice"})


def test_a_tool_call_is_never_a_voice_target() -> None:
    with pytest.raises(ValidationError):
        SFTRow.model_validate(_sft(messages=[USER, _call(order_id="A1")]))


# --- OPSD -----------------------------------------------------------------------------------


def test_opsd_voice_ok() -> None:
    row = OPSDRow.model_validate(_opsd())
    assert row.teacher_id == "voice"


def test_opsd_base_with_tools_ok() -> None:
    tool = {"type": "function", "function": {"name": "track", "parameters": {}}}
    row = OPSDRow.model_validate(
        _opsd(source="xlam", teacher_id="base", teacher_prompt=None, tools=[tool])
    )
    assert row.teacher_prompt is None
    assert row.model_dump(mode="json", exclude_none=True)["tools"] == [tool]


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"messages": [USER, AGENT]}, "end with a 'user'"),
        ({"teacher_prompt": None}, "need a teacher_prompt"),
        ({"teacher_prompt": "persona only"}, "contain the customer turn"),
        ({"teacher_prompt": ""}, "at least 1 character"),
        ({"teacher_id": "base"}, "voice rows only"),
        ({"teacher_id": "judge"}, "teacher_id"),
        ({"tools": [{"name": "x"}]}, "base rows only"),
        ({"teacher_tag": "voice"}, "Extra inputs"),
    ],
)
def test_opsd_rejects(patch: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        OPSDRow.model_validate(_opsd(**patch))


# --- Eval -----------------------------------------------------------------------------------


EVAL = {**LINEAGE, "context": [USER], "reference": "ok", "kind": "voice"}
TOOL = {"type": "function", "function": {"name": "track", "parameters": {"type": "object"}}}
TOOL_ITEM = {
    "id": "xlam:q1",
    "source": "xlam",
    "license": "CC-BY-4.0",
    "context": [USER],
    "reference": "[]",
    "kind": "tool",
    "expected_tool_call": {"calls": [{"name": "track", "arguments": {}}]},
    "tools": [TOOL],
}


def test_safety_prompt_ends_on_the_customer() -> None:
    row = {k: EVAL[k] for k in ("id", "source", "license")}
    user, agent = {"role": "user", "content": "Why?"}, {"role": "assistant", "content": "So."}
    assert SafetyPrompt.model_validate({**row, "messages": [user, agent, user]}).messages
    for bad in ({"messages": [user, agent]}, {"messages": []}, {"messages": [user], "id": "x:1"}):
        with pytest.raises(ValidationError):
            SafetyPrompt.model_validate({**row, **bad})


def test_eval_items() -> None:
    item = EvalItem.model_validate(EVAL)
    assert (item.source, item.license, item.tools) == ("jira", "MIT", None)
    tool = EvalItem.model_validate(TOOL_ITEM)
    assert tool.tools == [TOOL]
    dumped = tool.model_dump(mode="json", exclude_none=True)
    assert list(dumped)[:3] == ["id", "source", "license"] and "tools" in dumped
    assert "tools" not in EvalItem.model_validate(EVAL).model_dump(exclude_none=True)
    two = [{"name": "track", "arguments": {"id": 1}}, {"name": "track", "arguments": {}}]
    EvalItem.model_validate({**TOOL_ITEM, "expected_tool_call": {"calls": two}})


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"kind": "tool"}, "expected_tool_call is required"),
        ({"expected_tool_call": {"name": "x"}}, "expected_tool_call is required"),
        ({"context": [USER, AGENT]}, "before the agent turn"),
        ({"context": []}, "at least 1 item"),
        ({"kind": "style"}, "kind"),
        ({"reference": ""}, "at least 1 character"),
        ({"source": None}, "source"),
        ({"source": "reddit"}, "source"),
        ({"license": ""}, "at least 1 character"),
        ({"source": "written"}, "must start with 'written:'"),
        ({"tools": [TOOL]}, "tools is required for tool items"),  # voice item with tools
        ({"turn_scores": {}}, "Extra inputs"),
    ],
)
def test_eval_rejects(patch: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        EvalItem.model_validate({**EVAL, **patch})


@pytest.mark.parametrize("key", ["source", "license", "id"])
def test_eval_lineage_is_required(key: str) -> None:
    row = {k: v for k, v in EVAL.items() if k != key}
    with pytest.raises(ValidationError, match="Field required"):
        EvalItem.model_validate(row)


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"tools": None}, "tools is required for tool items"),
        ({"tools": []}, "at least 1 item"),
        ({"tools": [{"name": "track"}]}, r"tools\[0\] must be"),
        ({"tools": [{"type": "function", "function": {}}]}, "name must be a non-empty"),
        ({"tools": [TOOL, {"type": "function", "function": {"name": ""}}]}, r"tools\[1\]"),
        ({"expected_tool_call": {}}, "exactly the key 'calls'"),
        ({"expected_tool_call": {"calls": [], "tools": [TOOL]}}, "exactly the key 'calls'"),
        (  # the pre-review shape, with the tools inside
            {
                "expected_tool_call": {
                    "calls": [{"name": "track", "arguments": {}}],
                    "tools": [TOOL],
                }
            },
            "exactly the key 'calls'",
        ),
        ({"expected_tool_call": {"calls": []}}, "non-empty list"),
        ({"expected_tool_call": {"calls": {"name": "track"}}}, "non-empty list"),
        ({"expected_tool_call": {"calls": ["track"]}}, r"calls\[0\] must be"),
        ({"expected_tool_call": {"calls": [{"name": "track"}]}}, r"calls\[0\] must be"),
        (
            {"expected_tool_call": {"calls": [{"name": "track", "arguments": {}, "id": "1"}]}},
            r"calls\[0\] must be",
        ),
        ({"expected_tool_call": {"calls": [{"name": "", "arguments": {}}]}}, "non-empty string"),
        ({"expected_tool_call": {"calls": [{"name": "track", "arguments": "{}"}]}}, "an object"),
        ({"expected_tool_call": {"calls": [{"name": "refund", "arguments": {}}]}}, "not in tools"),
    ],
)
def test_tool_eval_rejects(patch: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        EvalItem.model_validate({**TOOL_ITEM, **patch})


# --- Feedback -------------------------------------------------------------------------------

FEEDBACK = {
    "trace_id": "tr-1",
    "model_version": "v2",
    "mode": "blind_review",
    "decision": "prefer_model",
    "reviewer": "rev-9f2c",
}


def test_feedback_ok() -> None:
    FeedbackRecord.model_validate(FEEDBACK)
    FeedbackRecord.model_validate(
        {**FEEDBACK, "mode": "draft_edit", "decision": "edit", "final_text": "x", "flags": ["slop"]}
    )


@pytest.mark.parametrize("reviewer", ["jane@opswat.com", "jane.doe@example.org", "a@b"])
def test_feedback_rejects_email_reviewer(reviewer: str) -> None:
    with pytest.raises(ValidationError, match="pseudonymous"):
        FeedbackRecord.model_validate({**FEEDBACK, "reviewer": reviewer})


@pytest.mark.parametrize(
    "patch",
    [
        {"decision": "send"},  # draft_edit decision in blind_review
        {"mode": "draft_edit"},  # prefer_model in draft_edit
        {"model_version": "latest"},
        {"reviewer": ""},
        {"score": 1},
    ],
)
def test_feedback_rejects(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        FeedbackRecord.model_validate({**FEEDBACK, **patch})

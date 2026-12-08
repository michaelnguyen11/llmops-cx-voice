import pytest
from pydantic import ValidationError

from cx_voice.common.schemas import (
    ChatMessage,
    Conversation,
    OPDPrompt,
    Role,
    SFTRecord,
    Source,
    TeacherId,
    Turn,
)


def test_conversation_counts_agent_turns() -> None:
    conv = Conversation(
        conversation_id="abcd:1",
        source=Source.ABCD,
        license="unknown",
        language="en",
        turns=[Turn(role=Role.CUSTOMER, text="hi"), Turn(role=Role.AGENT, text="hey, what's up?")],
    )
    assert conv.agent_turn_count() == 1


def test_sft_target_must_be_assistant() -> None:
    msgs = [ChatMessage(role="user", content="hi"), ChatMessage(role="assistant", content="hey")]
    SFTRecord(id="a#1", messages=msgs, target_turn=1, source=Source.ABCD, license="unknown")
    with pytest.raises(ValidationError):
        SFTRecord(id="a#0", messages=msgs, target_turn=0, source=Source.ABCD, license="unknown")


def test_opd_prompt_must_end_with_user() -> None:
    with pytest.raises(ValidationError):
        OPDPrompt(
            id="p1",
            prompt=[ChatMessage(role="assistant", content="hey")],
            teacher_id=TeacherId.VOICE,
            source=Source.ABCD,
            license="unknown",
        )


def test_opd_teacher_prompt_contains_customer_turn() -> None:
    from cx_voice.train.privileged import build_teacher_prompt

    prompt = [ChatMessage(role="user", content="where is my order")]
    teacher_prompt = build_teacher_prompt(prompt, "You are Linh, a CX agent. Short, warm replies.")
    row = OPDPrompt(
        id="p1",
        prompt=prompt,
        teacher_prompt=teacher_prompt,
        teacher_id=TeacherId.VOICE,
        source=Source.ABCD,
        license="unknown",
    )
    assert row.teacher_prompt is not None and "Linh" in row.teacher_prompt
    assert row.prompt == prompt  # the student view is unchanged
    with pytest.raises(ValidationError):
        OPDPrompt(
            id="p2",
            prompt=prompt,
            teacher_prompt="persona only, customer turn missing",
            teacher_id=TeacherId.VOICE,
            source=Source.ABCD,
            license="unknown",
        )


def test_teacher_messages_replace_last_user_turn() -> None:
    from cx_voice.train.privileged import build_teacher_prompt, teacher_messages

    prompt = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hey"},
        {"role": "user", "content": "refund?"},
    ]
    tp = build_teacher_prompt([ChatMessage(**m) for m in prompt], "persona")
    out = teacher_messages(prompt, tp)
    assert out[:3] == prompt[:3] and out[3]["content"] == tp and prompt[3]["content"] == "refund?"
    assert teacher_messages(prompt, None) is prompt
    with pytest.raises(ValueError):
        build_teacher_prompt([ChatMessage(**m) for m in prompt], "  ")

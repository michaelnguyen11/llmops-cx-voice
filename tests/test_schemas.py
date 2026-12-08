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

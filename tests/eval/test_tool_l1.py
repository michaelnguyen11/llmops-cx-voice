"""L1 tool-call checks used by the drift report [3.7]."""

from __future__ import annotations

import json

import pytest

from cx_voice.eval.tool_l1 import Call, call_valid, check_tool_item, parse_calls

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "coords": {"type": "Tuple[float, float]"},
                },
                "required": ["city"],
            },
        },
    }
]
SCHEMAS = {"get_weather": TOOLS[0]["function"]["parameters"]}


def _item(calls: list[dict[str, object]]) -> dict[str, object]:
    return {"id": "xlam:1", "kind": "tool", "tools": TOOLS, "expected_tool_call": {"calls": calls}}


def _xml(name: str, **params: str) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def test_qwen_xml_values_follow_the_schema() -> None:
    reply = _xml("get_weather", city="2", days="3", metric="true", coords="[1.5, 2]")
    assert parse_calls(reply, TOOLS) == [
        Call("get_weather", {"city": "2", "days": 3, "metric": True, "coords": [1.5, 2]})
    ]


def test_null_and_untyped_text() -> None:
    (call,) = parse_calls(_xml("get_weather", city="Paris", days="null", coords="north"), TOOLS)
    assert call.arguments == {"city": "Paris", "days": None, "coords": "north"}


@pytest.mark.parametrize(
    "reply",
    [
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
        '{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}',
        '[{"name": "get_weather", "parameters": {"city": "Paris"}}]',
    ],
)
def test_json_forms(reply: str) -> None:
    assert parse_calls(reply, TOOLS) == [Call("get_weather", {"city": "Paris"})]


@pytest.mark.parametrize(
    "reply", ["", "Sure, let me check.", "{not json", "<tool_call>?</tool_call>"]
)
def test_no_calls(reply: str) -> None:
    assert parse_calls(reply, TOOLS) == []


@pytest.mark.parametrize(
    ("args", "ok"),
    [
        ({"city": "Paris"}, True),
        ({"city": "Paris", "days": 2.0}, True),  # integral float passes integer
        ({"days": 2}, False),  # required city missing
        ({"city": "Paris", "unit": "C"}, False),  # unknown parameter
        ({"city": "Paris", "days": "two"}, False),
        ({"city": "Paris", "days": True}, False),  # bool is not an integer
        ({"city": "Paris", "coords": "anything"}, True),  # non-JSON type: unchecked
    ],
)
def test_call_valid(args: dict[str, object], ok: bool) -> None:
    assert call_valid(Call("get_weather", args), SCHEMAS) is ok


def test_unknown_tool_and_non_object_args_are_invalid() -> None:
    assert not call_valid(Call("nope", {}), SCHEMAS)
    assert not call_valid(Call("get_weather", "city=Paris"), SCHEMAS)


def test_exact_match_ignores_order_and_number_spelling() -> None:
    expected = [
        {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}},
        {"name": "get_weather", "arguments": {"city": "Rome", "days": "3"}},
    ]
    reply = _xml("get_weather", city="Rome", days="3.0") + _xml(
        "get_weather", city="Paris", days="2"
    )
    check = check_tool_item(_item(expected), reply)
    assert (check.parsed, check.schema_valid, check.name_match, check.exact_match) == (
        True, True, True, True,
    )  # fmt: skip
    assert check.n_calls == 2


def test_wrong_argument_and_missing_call() -> None:
    expected = [
        {"name": "get_weather", "arguments": {"city": "Paris"}},
        {"name": "get_weather", "arguments": {"city": "Rome"}},
    ]
    check = check_tool_item(_item(expected), _xml("get_weather", city="Paris"))
    assert check.parsed and check.schema_valid
    assert not check.name_match and not check.exact_match
    wrong = check_tool_item(
        _item(expected[:1]), json.dumps({"name": "get_weather", "arguments": {"city": "Lyon"}})
    )
    assert wrong.name_match and not wrong.exact_match


def test_prose_reply_fails_everything() -> None:
    check = check_tool_item(_item([{"name": "get_weather", "arguments": {"city": "Paris"}}]), "Hi!")
    assert not any((check.parsed, check.schema_valid, check.name_match, check.exact_match))

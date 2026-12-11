"""L1 tool-call validity (spec 5, "JSON-schema + argument match on xLAM held-out"; task 3.7).

A reply to a ``kind: tool`` eval item is checked against the item's ``tools`` and
``expected_tool_call``. Reply formats read, in this order:

1. Qwen3.5 / Qwen3-Coder XML, what ms-swift's ``qwen3_5`` agent template renders and parses
   (``swift/agent_template/qwen3_coder.py:36-75`` at 93e0f54)::

       <tool_call>
       <function=name>
       <parameter=key>
       value
       </parameter>
       </function>
       </tool_call>

   Values are text; as in vLLM's ``qwen3_coder`` parser they are converted by the tool's
   parameter schema: ``string`` stays text; otherwise ``null`` is None; ``integer``, ``number``,
   ``boolean``, ``array`` and ``object`` parse as JSON; an untyped parameter or one with a type
   outside JSON Schema (xLAM's ``Tuple[float, float]``, ``set``) parses as JSON only when it
   starts with ``[`` or ``{``. A value that does not convert stays text and then fails the type
   check.
2. Hermes JSON: ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``.
3. A bare JSON object or list of ``{"name", "arguments"}`` (xLAM's own answer format).

A leading ``<think>...</think>`` block is dropped first: with thinking off, ms-swift's decoded
``response`` starts with the empty ``<think>\n\n</think>\n\n`` prefix
(``swift/template/base.py:861-867``, ``_get_response_prefix`` at ``:206-220``; Qwen3.5's
``non_thinking_prefix`` at ``swift/template/templates/qwen.py:760-769``). A ``<tool_call>``
block that is neither form is skipped (as ms-swift's ``get_toolcall`` does); ``exact_match``
still fails on the call count.

Per item (all booleans, so rates and paired deltas are plain means):

- ``parsed``: at least one call was read;
- ``schema_valid``: parsed, and every call names an offered tool, has object arguments, sets
  every ``required`` parameter, sets no parameter the schema does not list, and every value has
  its schema's JSON type (types outside JSON Schema, such as xLAM's ``Tuple[float, float]``,
  are not type-checked);
- ``name_match``: the multiset of called names equals the expected one;
- ``exact_match``: the multiset of ``(name, arguments)`` equals the expected one (numbers compare
  by value, so ``1 == 1.0``; for a parameter typed ``integer`` or ``number`` a numeric string
  equals its number, so ``"2" == 2``; for a parameter typed only ``string`` a number compares as
  its text, so gold ``7890`` equals ``"7890"`` (how the XML renders it) while ``"02134"`` stays
  apart from ``2134``; the order of calls is ignored). A gold ``null`` on a ``string``
  parameter renders as the text ``null``, which reads back as the string ``"null"`` (as in
  ms-swift): three eval-v1 gold answers miss ``exact_match`` for that reason.

About 4% of xLAM gold answers break their own schemas (a ``required`` parameter left out, a
float for an ``integer`` parameter), so gold replies score below 100% ``schema_valid``: compare
models with each other (the drift deltas), not with 100%.

Standard library only (host code).
"""

from __future__ import annotations

import contextlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION = re.compile(r"^<function=([^>]+)>(.*)</function>$", re.DOTALL)
_PARAM = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_THINK = re.compile(r"\A\s*<think>.*?</think>\s*", re.DOTALL)

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


@dataclass(frozen=True)
class Call:
    name: str
    arguments: Any  # a dict when well formed


def _schemas(tools: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        fn = tool.get("function", tool)
        if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
            params = fn.get("parameters")
            out[fn["name"]] = params if isinstance(params, Mapping) else {}
    return out


def _kinds(schema: Any) -> list[str]:
    """The JSON Schema types of a parameter (``type`` may be a string or a list)."""
    kind = schema.get("type") if isinstance(schema, Mapping) else None
    kinds = kind if isinstance(kind, list) else [kind]
    return [k for k in kinds if isinstance(k, str) and k in _JSON_TYPES]


def _coerce(text: str, schema: Mapping[str, Any] | None) -> Any:
    kinds = _kinds(schema)
    if kinds and set(kinds) <= {"string"}:
        return text
    if text.lower() == "null":
        return None
    if not [k for k in kinds if k not in ("string", "null")]:
        # untyped, only string/null, or not JSON Schema (xLAM "Tuple[float, float]", ...)
        if not text.startswith(("[", "{")):
            return text
        with contextlib.suppress(ValueError):
            return json.loads(text)
        return text
    try:
        return json.loads(text)
    except ValueError:
        if "boolean" in kinds and text.lower() in ("true", "false"):
            return text.lower() == "true"
        return text


def _xml_call(body: str, schemas: Mapping[str, Mapping[str, Any]]) -> Call | None:
    found = _FUNCTION.match(body.strip())
    if not found:
        return None
    name = found.group(1).strip()
    props = schemas.get(name, {}).get("properties", {})
    props = props if isinstance(props, Mapping) else {}
    args = {k.strip(): _coerce(v, props.get(k.strip())) for k, v in _PARAM.findall(found.group(2))}
    return Call(name, args)


def _json_calls(value: Any) -> list[Call] | None:
    items = value if isinstance(value, list) else [value]
    calls: list[Call] = []
    for item in items:
        if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
            return None
        args = item.get("arguments", item.get("parameters", {}))
        if isinstance(args, str):
            with contextlib.suppress(ValueError):
                args = json.loads(args)
        calls.append(Call(item["name"], args))
    return calls or None


def parse_calls(reply: str, tools: Sequence[Mapping[str, Any]] = ()) -> list[Call]:
    """The tool calls in a reply (empty when none can be read)."""
    schemas = _schemas(tools)
    reply = _THINK.sub("", reply, count=1)
    blocks = _TOOL_CALL.findall(reply)
    if blocks:
        calls: list[Call] = []
        for block in blocks:
            xml = _xml_call(block, schemas)
            if xml is not None:
                calls.append(xml)
                continue
            try:
                parsed = _json_calls(json.loads(block.strip()))
            except ValueError:
                parsed = None
            if parsed:
                calls.extend(parsed)
        return calls
    text = reply.strip()
    if text.startswith(("{", "[")):
        try:
            return _json_calls(json.loads(text)) or []
        except ValueError:
            return []
    return []


def _type_ok(value: Any, schema: Any) -> bool:
    known = _kinds(schema)
    if not known:
        return True  # not a JSON Schema type (xLAM "Tuple[...]", "set", ...): not checked
    for k in known:
        if k in ("integer", "number") and isinstance(value, bool):
            continue
        if k == "integer" and isinstance(value, float) and value.is_integer():
            return True
        if isinstance(value, _JSON_TYPES[k]):
            return True
    return False


def call_valid(call: Call, schemas: Mapping[str, Mapping[str, Any]]) -> bool:
    if call.name not in schemas or not isinstance(call.arguments, dict):
        return False
    params = schemas[call.name]
    props = params.get("properties", {})
    props = props if isinstance(props, Mapping) else {}
    required = params.get("required", [])
    if isinstance(required, list) and any(r not in call.arguments for r in required):
        return False
    if props and any(k not in props for k in call.arguments):
        return False
    return all(_type_ok(v, props.get(k)) for k, v in call.arguments.items())


def _canon(value: Any, numeric: bool = False, text: bool = False) -> Any:
    """Comparable form of an argument.

    ``numeric``: the parameter is typed integer/number, so ``"2"`` is the number 2. ``text``: it
    is typed only ``string``, so a number is compared as ``str(value)``, the way ms-swift renders
    it in the XML (``qwen3_coder.py:146-151``) and it reads back: gold ``7890`` equals ``"7890"``.
    """
    if isinstance(value, bool) or value is None:
        return value
    if text and isinstance(value, int | float):
        return str(value)
    if isinstance(value, str):
        if not numeric:
            return value
        try:  # "2" and 2 are the same number argument
            number = float(value)
        except ValueError:
            return value
        return number if value.strip() == value and number == number else value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, Mapping):
        return {str(k): _canon(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_canon(v) for v in value]
    return str(value)


def _key(name: str, arguments: Any, schemas: Mapping[str, Mapping[str, Any]]) -> str:
    props = schemas.get(name, {}).get("properties", {})
    props = props if isinstance(props, Mapping) else {}
    if isinstance(arguments, Mapping):
        canon: Any = {}
        for k, v in arguments.items():
            kinds = set(_kinds(props.get(k)))
            canon[str(k)] = _canon(
                v, numeric=bool({"integer", "number"} & kinds), text=kinds == {"string"}
            )
    else:
        canon = _canon(arguments)
    return json.dumps([name, canon], sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class ToolCheck:
    id: str
    parsed: bool
    schema_valid: bool
    name_match: bool
    exact_match: bool
    n_calls: int


METRICS = ("parsed", "schema_valid", "name_match", "exact_match")


def check_tool_item(item: Mapping[str, Any], reply: str) -> ToolCheck:
    """L1 tool checks of one ``kind: tool`` eval item (spec 2.4 shape)."""
    tools = item.get("tools") or []
    expected = item["expected_tool_call"]["calls"]
    calls = parse_calls(reply, tools)
    schemas = _schemas(tools)
    parsed = bool(calls)
    return ToolCheck(
        id=str(item["id"]),
        parsed=parsed,
        schema_valid=parsed and all(call_valid(c, schemas) for c in calls),
        name_match=Counter(c.name for c in calls) == Counter(e["name"] for e in expected),
        exact_match=Counter(_key(c.name, c.arguments, schemas) for c in calls)
        == Counter(_key(e["name"], e["arguments"], schemas) for e in expected),
        n_calls=len(calls),
    )


__all__ = [
    "METRICS",
    "Call",
    "ToolCheck",
    "call_valid",
    "check_tool_item",
    "parse_calls",
]

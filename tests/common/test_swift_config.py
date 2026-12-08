"""check_swift_config: required, fixed and injected ms-swift keys (spec 3.2-3.3) [R.4]."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.swift_config import (
    INJECTED_SWIFT_KEYS,
    REQUIRED_SWIFT_KEYS,
    check_swift_config,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "cx_voice"

OK: dict[str, Any] = {
    "model": "Qwen/Qwen3.5-4B",
    "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "use_hf": True,
    "torch_dtype": "bfloat16",
    "attn_impl": "sdpa",
    "tuner_type": "lora",
    "seed": 42,
    "report_to": ["mlflow"],
    "enable_thinking": False,
}


def test_ok() -> None:
    assert check_swift_config(OK) == []
    assert check_swift_config({**OK, "report_to": "mlflow"}) == []


@pytest.mark.parametrize("key", REQUIRED_SWIFT_KEYS)
def test_missing_required(key: str) -> None:
    cfg = {k: v for k, v in OK.items() if k != key}
    assert check_swift_config(cfg) == [f"missing required key '{key}'"]


@pytest.mark.parametrize(
    ("patch", "fragment"),
    [
        ({"use_hf": False}, "use_hf"),
        ({"use_hf": "true"}, "use_hf"),
        ({"report_to": ["tensorboard"]}, "report_to"),
        ({"report_to": "all"}, "report_to"),
        ({"enable_thinking": True}, "enable_thinking"),
        ({"enable_thinking": None}, "enable_thinking"),
        ({"add_non_thinking_prefix": False}, "add_non_thinking_prefix"),
        ({"model_revision": "main"}, "model_revision"),
        ({"model_revision": ""}, "model_revision"),
        ({"teacher_tag_key": "teacher_id"}, "remove_unused_columns"),
    ],
)
def test_wrong_values(patch: dict[str, Any], fragment: str) -> None:
    errors = check_swift_config({**OK, **patch})
    assert len(errors) == 1 and fragment in errors[0], errors


def test_teacher_tag_key_with_columns_kept() -> None:
    cfg = {**OK, "teacher_tag_key": "teacher_id", "remove_unused_columns": False}
    assert check_swift_config(cfg) == []


@pytest.mark.parametrize("key", INJECTED_SWIFT_KEYS)
def test_injected_key_refused(key: str) -> None:
    assert check_swift_config({**OK, key: "x"}) == [
        f"key '{key}' is injected by cxv train run and must not be set"
    ]


def test_reports_all_errors() -> None:
    assert len(check_swift_config({"dataset": "x"})) == len(REQUIRED_SWIFT_KEYS) + 1


def test_host_code_never_imports_swift() -> None:
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(n == "swift" or n.startswith("swift.") for n in names), path

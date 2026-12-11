"""check_swift_config: required, fixed and injected ms-swift keys (spec 3.2-3.3) [R.4]."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.swift_config import (
    INJECTED_SWIFT_KEYS,
    REFUSED_SWIFT_KEYS,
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
    assert check_swift_config({**OK, "report_to": ["mlflow", "tensorboard"]}) == []
    assert check_swift_config({**OK, "learning_rate": 1.0e-4}) == []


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
        ({"report_to": "mlflow"}, "report_to"),  # must be a list
        ({"report_to": ["mlflow", 1]}, "report_to"),
        ({"learning_rate": "1e-4"}, "1.0e-4"),  # PyYAML reads 1e-4 as a string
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


@pytest.mark.parametrize("key", REFUSED_SWIFT_KEYS)
def test_refused_key(key: str) -> None:
    assert check_swift_config({**OK, key: "x"}) == [
        f"key '{key}' is refused (secret or lineage bypass)"
    ]


def test_refused_keys_cover_review_list() -> None:
    assert set(REFUSED_SWIFT_KEYS) >= {
        "hub_token",
        "cached_dataset",
        "cached_val_dataset",
        "push_to_hub",
        "resume_from_checkpoint",
    }
    assert "add_version" in INJECTED_SWIFT_KEYS


def test_revision_may_look_numeric() -> None:
    assert check_swift_config({**OK, "model_revision": "1234e5"}) == []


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


MODEL_KEYS = ["model", "teacher_model", "ref_model", "reward_model", "prm_model", "orm_model"]


@pytest.mark.parametrize("key", MODEL_KEYS)
@pytest.mark.parametrize("value", ["acme/cx-voice-qwen35-4b", ["Qwen/x", "acme/cx-voice-other"]])
def test_own_model_repo_refused(key: str, value: Any) -> None:
    errors = check_swift_config({**OK, key: value})
    assert any(f"key '{key}' names a CX Voice model repo" in e for e in errors)


@pytest.mark.parametrize("key", MODEL_KEYS)
@pytest.mark.parametrize(
    "value", ["/runs/sft-x/output/checkpoint-10", "./ckpt", "~/m", ["Qwen/x", "../m"]]
)
def test_local_path_model_refused(key: str, value: Any) -> None:
    errors = check_swift_config({**OK, key: value})
    assert any(f"key '{key}' is a local path" in e for e in errors)


@pytest.mark.parametrize(
    "key", ["teacher_adapters", "ref_adapters", "reward_adapters", "ref_adapter"]
)
def test_trained_adapter_keys_refused(key: str) -> None:
    errors = check_swift_config({**OK, key: ["/some/adapter"]})
    assert any(f"key '{key}' is refused" in e for e in errors)


def test_checked_in_swift_configs_pass() -> None:
    from cx_voice.common.config import load_yaml

    root = Path(__file__).resolve().parents[2] / "configs" / "swift"
    for path in sorted(root.rglob("*.yaml")):
        cfg = load_yaml(path, env={"HF_ORG": "acme"})
        own = [e for e in check_swift_config(cfg) if "CX Voice model repo" in e or "adapter" in e]
        assert own == [], f"{path}: {own}"

"""Every checked-in ms-swift config obeys spec 3.2-3.4 (host-side check, no swift import)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from cx_voice.common.swift_config import (
    INJECTED_SWIFT_KEYS,
    REQUIRED_SWIFT_KEYS,
    check_swift_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "swift"
FILES = sorted(CONFIG_DIR.glob("*.yaml"))
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _load(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text())
    assert isinstance(cfg, dict)
    return cfg


def _is_placeholder(path: Path) -> bool:
    return path.read_text().startswith("# PLACEHOLDER")


def test_expected_files_exist() -> None:
    names = {p.name for p in FILES}
    assert {
        "sft-qwen35-4b.yaml",
        "opsd-qwen35-4b.yaml",
        "sft-qwen4-35b.yaml",
        "opsd-qwen4-35b.yaml",
    } <= names


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_config_is_valid(path: Path) -> None:
    cfg = _load(path)
    assert check_swift_config(cfg) == []
    assert all(k in cfg for k in REQUIRED_SWIFT_KEYS)
    assert not any(k in cfg for k in INJECTED_SWIFT_KEYS)
    assert cfg["use_hf"] is True
    assert cfg["enable_thinking"] is False
    assert "mlflow" in cfg["report_to"]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_model_revision_is_sha(path: Path) -> None:
    rev = _load(path)["model_revision"]
    if _is_placeholder(path) and not SHA_RE.match(str(rev)):
        return  # placeholder files may carry a marked, unresolved revision
    assert SHA_RE.match(str(rev)), rev


@pytest.mark.parametrize("path", [p for p in FILES if p.name.startswith("opsd-")], ids=str)
def test_opsd_files(path: Path) -> None:
    cfg = _load(path)
    assert cfg["rlhf_type"] == "gkd"
    assert cfg["remove_unused_columns"] is False


@pytest.mark.parametrize("path", [p for p in FILES if p.name.startswith("sft-")], ids=str)
def test_sft_files_have_no_rlhf_keys(path: Path) -> None:
    assert "rlhf_type" not in _load(path)


def test_placeholder_files_are_the_35b_ones() -> None:
    assert {p.name for p in FILES if _is_placeholder(p)} == {
        "sft-qwen4-35b.yaml",
        "opsd-qwen4-35b.yaml",
    }

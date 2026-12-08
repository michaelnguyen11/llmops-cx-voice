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
RUNNABLE = sorted(CONFIG_DIR.glob("*.yaml"))  # the glob cxv and the Makefile use
PLACEHOLDERS = sorted((CONFIG_DIR / "placeholders").glob("*.yaml"))
FILES = RUNNABLE + PLACEHOLDERS
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _load(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text())
    assert isinstance(cfg, dict)
    return cfg


def _is_placeholder(path: Path) -> bool:
    return path.read_text().startswith("# PLACEHOLDER")


def test_expected_files_exist() -> None:
    assert {p.name for p in RUNNABLE} == {"sft-qwen35-4b.yaml", "opsd-qwen35-4b.yaml"}
    assert {p.name for p in PLACEHOLDERS} == {"sft-qwen4-35b.yaml", "opsd-qwen4-35b.yaml"}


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


def test_placeholders_are_not_runnable_by_glob() -> None:
    runnable = {p.resolve() for p in CONFIG_DIR.glob("*.yaml")}
    assert PLACEHOLDERS
    assert not runnable & {p.resolve() for p in PLACEHOLDERS}


@pytest.mark.parametrize("path", PLACEHOLDERS, ids=str)
def test_placeholder_files_are_marked(path: Path) -> None:
    assert _is_placeholder(path)
    assert check_swift_config(_load(path)) == []


@pytest.mark.parametrize("path", RUNNABLE, ids=str)
def test_runnable_files_are_not_placeholders(path: Path) -> None:
    assert not _is_placeholder(path)


ALL_YAMLS = sorted(CONFIG_DIR.rglob("*.yaml"))
PLUGIN = "plugins/gb10_conv3d_no_cudnn.py"


@pytest.mark.parametrize("path", ALL_YAMLS, ids=lambda p: str(p.relative_to(CONFIG_DIR)))
def test_gb10_plugin_convention(path: Path) -> None:
    """Repository convention (spec 3.2): every config loads the GB10 Conv3d plugin."""
    plugins = _load(path)["external_plugins"]
    assert PLUGIN in plugins
    for entry in plugins:
        assert entry.startswith("plugins/"), entry
        assert (CONFIG_DIR.parents[1] / entry).is_file(), entry

"""Contract checks for the pinned container stack (task 0.2); no GPU, no Docker."""

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from cx_voice.common.config import ModelConfig, load_section

ROOT = Path(__file__).resolve().parents[1]
SHA1 = re.compile(r"^[0-9a-f]{40}$")
NGC_FROM = re.compile(r"^FROM nvcr\.io/nvidia/pytorch:\S+@sha256:[0-9a-f]{64}$", re.M)


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


@pytest.mark.parametrize("name", ["gemma4-e4b", "qwen35-4b"])
def test_model_revisions_are_pinned(name: str) -> None:
    model = load_section(ROOT / f"configs/models/{name}.yaml", "model", ModelConfig)
    assert model.revision is not None and SHA1.match(model.revision)


def test_base_image_pinned_by_digest() -> None:
    text = (ROOT / "docker/base.Dockerfile").read_text()
    assert NGC_FROM.search(text)
    assert "UV_CONSTRAINT=/etc/pip/constraint.txt" in text
    assert "CXV_CONTAINER_DIGEST=" in text
    assert "flash-linear-attention==0.6.1" in text
    assert "flash-linear-attention[" not in text  # no [cuda] extra: it pulls PyPI torch


@pytest.mark.parametrize("extra", ["sft", "opd"])
def test_training_extras_are_exact_pins(extra: str) -> None:
    deps = _pyproject()["project"]["optional-dependencies"][extra]
    assert deps and all("==" in dep for dep in deps), deps


def test_sft_and_opd_are_mutually_exclusive() -> None:
    project = _pyproject()
    extras = project["project"]["optional-dependencies"]
    assert not any(dep.startswith("unsloth") for dep in extras["opd"])
    assert [{"extra": "sft"}, {"extra": "opd"}] in project["tool"]["uv"]["conflicts"]


def test_opd_image_rejects_unsloth() -> None:
    text = (ROOT / "docker/opd.Dockerfile").read_text()
    assert "find_spec(m)" in text and "'unsloth'" in text

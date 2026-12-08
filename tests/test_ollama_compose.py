"""Static checks on deploy/ollama/compose.yaml (task 0.5). No Docker needed."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA: dict[str, Any] = yaml.safe_load((ROOT / "deploy/ollama/compose.yaml").read_text())


def test_project_and_single_service() -> None:
    assert DATA["name"] == "cx-voice-ollama"
    assert set(DATA["services"]) == {"ollama"}


def test_image_pinned_by_digest() -> None:
    assert re.fullmatch(
        r"ollama/ollama:[\d.]+@sha256:[0-9a-f]{64}", DATA["services"]["ollama"]["image"]
    )


def test_localhost_only_gpu_and_restart() -> None:
    svc = DATA["services"]["ollama"]
    assert svc["ports"] == ["127.0.0.1:11434:11434"]
    dev = svc["deploy"]["resources"]["reservations"]["devices"][0]
    assert dev == {"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}
    assert svc["restart"] == "unless-stopped"
    assert svc["volumes"][0].endswith(":/root/.ollama")


def test_no_polkit_left() -> None:
    assert not (ROOT / "deploy/polkit").exists()

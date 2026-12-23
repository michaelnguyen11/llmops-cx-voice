"""Pin the retrieve stage key's code hashes (task G.11).

``grounded._code()`` hashes the raw bytes of these modules into the retrieve key. Any byte change
(even a docstring) moves the key, forces a retrieve re-run and re-stamps ``called_at`` in the
grounded rows. Pins computed on origin/main bc55d8a; schemas and KEY moved on purpose in 1.6
(tool calls in voice histories) and 1.1 (the ``jira`` source).
Offline, no build, no stage-cache read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from cx_voice.common.config import load_data_config
from cx_voice.data import grounded
from cx_voice.data import stage_cache as sc
from cx_voice.data.loaders import multidoc2dial as md2d

ROOT = Path(__file__).resolve().parents[2]
ENV = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-judge"}
WARN = (
    "this moves the retrieve key: re-stamps called_at in grounded rows; "
    "update the pin only on purpose"
)

FILES = {
    "cx_voice.data.retrieve": "288d637f7780a8385e1de64309abca020792ce72bd6f1396d3fb396562ac4802",
    "cx_voice.data.resplit": "e446db04381edfd70aa5ef2539e1a9c9665ffac96698327cd32223da991a5573",
    "cx_voice.data.loaders.multidoc2dial": (
        "2d752a33c73b9bf9cbef51abc732f800e9e401a2b1978df85debf7305276527f"
    ),
    "cx_voice.data.splits": "a455ba9c82fcc352ea6d65fe75d7f6c9fc2a0015d01c12e832996eefc5686614",
    "cx_voice.common.schemas": "3b922e57bc3f811eb72ffa56e883bc881a65f2849d75f78ed5369ac1eaaf4523",
    "cx_voice.data.stage_cache": "c867b0f951f791ba76bc0c51104351add6613d52155e802d1acdf3a90d099cdb",
    "cx_voice.data.grounded": "2d85474df5cbec9b4e2d07bfd4ab7dc0299d6d7d11160e7e95c9a3100212b923",
}
KEY = "a7c45418c69a0e021f4a8be9cf19d8f5c86afce49c6e6517623071abbe5bee86"


def test_retrieve_code_hashes_are_pinned() -> None:
    files = grounded._code()["files"]
    assert files == FILES, WARN


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="key hashes the python minor version")
def test_retrieve_key_is_pinned() -> None:
    cfg = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    key = sc.stage_key(
        sc.sha256_hex(b"fixed-input"),
        grounded._stage_config(cfg, md2d.INDEX_VERSION),
        grounded._code(),
    )
    assert key == KEY, WARN

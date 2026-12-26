"""Pin the retrieve stage key's code hashes (task G.11).

``grounded._code()`` hashes the raw bytes of these modules into the retrieve key. Any byte change
(even a docstring) moves the key, forces a retrieve re-run and re-stamps ``called_at`` in the
grounded rows. Pins computed on origin/main bc55d8a; schemas and KEY moved on purpose in 1.6
(tool calls in voice histories; the ``written`` source) 1.1 (the ``jira`` source) and
4.4 (the retail sources removed; the safety prompts added). KEY moved again in 1.6 (``split.eval``
0.05 -> 0.15 -> 0.25).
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
    "cx_voice.common.schemas": "1681154fdff3df749fa7575ff972a5b8fb57318b61a2687fbd4eb6d37e385f0e",
    "cx_voice.data.stage_cache": "c867b0f951f791ba76bc0c51104351add6613d52155e802d1acdf3a90d099cdb",
    "cx_voice.data.grounded": "bb1f72bb7d9c83a8f211f124259514065793181e9e5229d2285d746010c2320e",
}
KEY = "fbd5e0039dbb5f3c76927f44b80983f7d7a04722a6690504a4d8c123b005c3d5"


def test_retrieve_code_hashes_are_pinned() -> None:
    files = grounded._code()["files"]
    assert files == FILES, WARN


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="key hashes the python minor version")
def test_retrieve_key_is_pinned() -> None:
    cfg = load_data_config(ROOT / "configs/data/b2b-grounded.yaml", env=ENV)
    key = sc.stage_key(
        sc.sha256_hex(b"fixed-input"),
        grounded._stage_config(cfg, md2d.INDEX_VERSION),
        grounded._code(),
    )
    assert key == KEY, WARN

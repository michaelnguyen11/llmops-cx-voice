"""Real-download checks, one per source. Skipped unless ``CXV_NETWORK_TESTS=1``.

Sources come from ``configs/data/phase-minus-1.yaml``. Run:
``CXV_NETWORK_TESTS=1 uv run --extra data pytest tests/data -m network``
(HF_TOKEN comes from the environment; xLAM is gated and needs its terms accepted on the Hub).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cx_voice.common.config import load_data_config
from cx_voice.data.loaders import LoaderError, load_source

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("CXV_NETWORK_TESTS") != "1", reason="set CXV_NETWORK_TESTS=1 to run"
    ),
]

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "data" / "phase-minus-1.yaml"
# The YAML interpolates these; the loaders do not use them.
SOURCES = load_data_config(
    CONFIG, env={**os.environ, "HF_ORG": "unused", "CXV_JUDGE_MODEL": "unused"}
).sources


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_load_five_rows(name: str) -> None:
    pytest.importorskip("datasets")
    try:
        convs = list(load_source(name, SOURCES[name], limit=5))
    except LoaderError as e:
        if "gated" in str(e):
            pytest.skip(f"accept the dataset terms on the Hub with the HF_TOKEN account: {name}")
        pytest.fail(str(e))
    assert len(convs) == 5
    assert all(c.source == name and c.turns for c in convs)
    if name == "twitter":
        roles = {t.role for c in convs for t in c.turns}
        assert {"customer", "agent"} <= roles

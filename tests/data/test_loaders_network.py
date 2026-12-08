"""Real-download checks, one per source. Skipped unless ``CXV_NETWORK_TESTS=1``.

Run: ``CXV_NETWORK_TESTS=1 uv run --extra data pytest tests/data -m network``
(HF_TOKEN comes from the environment; xLAM is gated and needs its terms accepted on the Hub).
"""

from __future__ import annotations

import os

import pytest

from cx_voice.common.config import SourceConfig
from cx_voice.data.loaders import LoaderError, load_source

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("CXV_NETWORK_TESTS") != "1", reason="set CXV_NETWORK_TESTS=1 to run"
    ),
]

SOURCES: dict[str, SourceConfig] = {
    "abcd": SourceConfig(role="voice", url="https://github.com/asappresearch/abcd"),
    "twitter": SourceConfig(role="voice", hf_id="TNE-AI/customer-support-on-twitter-conversation"),
    "ubuntu": SourceConfig(role="voice", hf_id="ubuntu_dialogs_corpus"),
    "xlam": SourceConfig(role="base", hf_id="Salesforce/xlam-function-calling-60k"),
    "bitext": SourceConfig(
        role="negative", hf_id="bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    ),
}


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

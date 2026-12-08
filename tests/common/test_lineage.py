from __future__ import annotations

from cx_voice.common.config import config_hash
from cx_voice.common.lineage import LineageRecord


def test_config_hash_is_order_independent_and_sensitive() -> None:
    assert config_hash({"a": 1, "b": {"c": 2}}) == config_hash({"b": {"c": 2}, "a": 1})
    assert len(config_hash({"a": 1})) == 12
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_params_and_markdown(lineage: LineageRecord) -> None:
    p = lineage.to_params()
    assert p["lineage.seed"] == "42"
    assert p["lineage.dataset_repo"] == "acme/cx-voice-data"
    md = lineage.to_markdown()
    for needle in ("acme/cx-voice-data", "Qwen/Qwen3.5-4B", "abc123", "sha256:1", "ms-swift"):
        assert needle in md
    assert "(dirty)" not in md
    assert "(dirty)" in lineage.model_copy(update={"git_dirty": True}).to_markdown()

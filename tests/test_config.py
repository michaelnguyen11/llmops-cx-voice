from pathlib import Path

from cx_voice.common.config import ModelConfig, OPDConfig, SFTConfig, config_hash, load_section

ROOT = Path(__file__).resolve().parents[1]


def test_repo_configs_load() -> None:
    model = load_section(ROOT / "configs/models/gemma4-e4b.yaml", "model", ModelConfig)
    sft = load_section(ROOT / "configs/train/sft.yaml", "sft", SFTConfig)
    opd = load_section(ROOT / "configs/train/opd.yaml", "opd", OPDConfig)
    assert model.thinking is False
    assert opd.beta == 1.0
    assert len(config_hash(model, sft, opd)) == 12

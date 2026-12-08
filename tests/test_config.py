"""Contract tests for cx_voice.common.config (task 0.3, ADR 010)."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from cx_voice.common.config import (
    DataConfig,
    GateThresholds,
    LoraConfig,
    ModelConfig,
    OPDConfig,
    SFTConfig,
    SourceConfig,
    config_hash,
    expand_env,
    load_gates,
    load_section,
    load_yaml,
    resolve_config,
    write_resolved,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
# Frozen byte-copies of the configs read by the golden hash tests. Editing configs/ (for example
# pinning a model revision) must not change the pinned hashes, so those tests read these instead.
FIXTURE_CONFIGS = ROOT / "tests" / "fixtures" / "configs"

# Which typed model each repo YAML must validate against: (section or None for top level).
SECTIONS: dict[str, tuple[str | None, type[BaseModel]]] = {
    "models": ("model", ModelConfig),
    "train/sft.yaml": ("sft", SFTConfig),
    "train/opd.yaml": ("opd", OPDConfig),
    "data": ("data", DataConfig),
    "gates": (None, GateThresholds),
}


def _schema_for(path: Path) -> tuple[str | None, type[BaseModel]]:
    rel = path.relative_to(CONFIGS).as_posix()
    for prefix, spec in SECTIONS.items():
        if rel == prefix or rel.startswith(prefix + "/"):
            return spec
    raise AssertionError(f"{rel}: no typed model registered; add it to SECTIONS")


def _load(path: Path) -> BaseModel:
    section, model = _schema_for(path)
    if section is None:
        return model.model_validate(load_yaml(path))
    return load_section(path, section, model)


@pytest.fixture(autouse=True)
def _hf_org(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_ORG", "test-org")


@pytest.fixture
def raw() -> dict[str, Any]:
    """Raw, env-expanded sections of the repo configs, for mutation in tests."""
    return {
        "model": load_yaml(CONFIGS / "models/gemma4-e4b.yaml")["model"],
        "sft": load_yaml(CONFIGS / "train/sft.yaml")["sft"],
        "opd": load_yaml(CONFIGS / "train/opd.yaml")["opd"],
        "data": load_yaml(CONFIGS / "data/phase-minus-1.yaml")["data"],
        "gates": load_yaml(CONFIGS / "gates/thresholds.yaml"),
    }


# --- every repo YAML validates ------------------------------------------------------------

REPO_YAMLS = sorted(CONFIGS.rglob("*.yaml")) + sorted(CONFIGS.rglob("*.yml"))


def test_repo_has_yamls() -> None:
    assert len(REPO_YAMLS) >= 6


@pytest.mark.parametrize("path", REPO_YAMLS, ids=lambda p: p.relative_to(CONFIGS).as_posix())
def test_every_repo_yaml_validates(path: Path) -> None:
    _load(path)


def test_repo_values() -> None:
    model = load_section(CONFIGS / "models/gemma4-e4b.yaml", "model", ModelConfig)
    opd = load_section(CONFIGS / "train/opd.yaml", "opd", OPDConfig)
    data = load_section(CONFIGS / "data/phase-minus-1.yaml", "data", DataConfig)
    gates = load_gates(CONFIGS / "gates/thresholds.yaml")
    assert model.thinking is False
    assert opd.beta == 1.0
    assert set(opd.teachers) == {"voice", "base"}
    assert data.output_repo == "test-org/cx-voice-data"
    assert data.sources["bitext"].role == "negative"
    assert gates.l1.claims_human_max == 0
    assert gates.l2.min_pairs == 300


# --- typos and unknown keys are rejected --------------------------------------------------


@pytest.mark.parametrize(
    ("name", "model", "path"),
    [
        ("model", ModelConfig, ["max_seq_length"]),
        ("sft", SFTConfig, ["epoch"]),
        ("sft", SFTConfig, ["lora", "rank"]),
        ("opd", OPDConfig, ["kl_clip"]),
        ("opd", OPDConfig, ["teachers", "voice", "adaptor"]),
        ("data", DataConfig, ["ouput_repo"]),
        ("data", DataConfig, ["sources", "abcd", "wieght"]),
        ("data", DataConfig, ["clean", "min_agent_turn"]),
        ("data", DataConfig, ["split", "test"]),
        ("gates", GateThresholds, ["l1", "pii_leak_max"]),
        ("gates", GateThresholds, ["l3"]),
    ],
)
def test_unknown_key_rejected(
    raw: dict[str, Any], name: str, model: type[BaseModel], path: list[str]
) -> None:
    node = raw[name]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = 1
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model.model_validate(raw[name])


@pytest.mark.parametrize(
    ("name", "model", "path", "value"),
    [
        ("sft", SFTConfig, ["loss_on"], "all_tokens"),
        ("opd", OPDConfig, ["trainer"], "GKDTrainer"),
        ("data", DataConfig, ["sources", "abcd", "role"], "teacher"),
        ("data", DataConfig, ["clean", "strip"], ["emojis"]),
        ("data", DataConfig, ["redact", "engine"], "regex"),
        ("data", DataConfig, ["split", "by"], "turn"),
        ("data", DataConfig, ["output_repo"], "no-org"),
    ],
)
def test_fixed_values_enforced(
    raw: dict[str, Any], name: str, model: type[BaseModel], path: list[str], value: Any
) -> None:
    node = raw[name]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValidationError):
        model.model_validate(raw[name])


def test_unknown_teacher_key_rejected(raw: dict[str, Any]) -> None:
    raw["opd"]["teachers"]["style"] = {"adapter": None}
    with pytest.raises(ValidationError):
        OPDConfig.model_validate(raw["opd"])


def test_prompt_mix_needs_its_teachers(raw: dict[str, Any]) -> None:
    del raw["opd"]["teachers"]["base"]
    with pytest.raises(ValidationError, match="not in opd.teachers"):
        OPDConfig.model_validate(raw["opd"])


# --- thinking stays off -------------------------------------------------------------------


def test_thinking_true_rejected(raw: dict[str, Any]) -> None:
    raw["model"]["thinking"] = True
    with pytest.raises(ValidationError, match="thinking must be false"):
        ModelConfig.model_validate(raw["model"])


# --- mixes sum to 1 -----------------------------------------------------------------------


@pytest.mark.parametrize("mix", [{"voice": 0.7, "base": 0.2}, {"voice": 1.2, "base": -0.2}, {}])
def test_bad_prompt_mix_rejected(raw: dict[str, Any], mix: dict[str, float]) -> None:
    raw["opd"]["prompt_mix"] = mix
    with pytest.raises(ValidationError, match="prompt_mix"):
        OPDConfig.model_validate(raw["opd"])


def test_bad_data_mix_rejected(raw: dict[str, Any]) -> None:
    raw["data"]["mix"]["opd_prompts"] = {"voice": 0.5, "base": 0.4}
    with pytest.raises(ValidationError, match="must sum to 1"):
        DataConfig.model_validate(raw["data"])


def test_prompt_mix_float_tolerance(raw: dict[str, Any]) -> None:
    raw["opd"]["prompt_mix"] = {"voice": 0.1 + 0.2, "base": 0.7}
    assert OPDConfig.model_validate(raw["opd"]).prompt_mix["voice"] == pytest.approx(0.3)


# --- other data and gate rules ------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        {"role": "voice"},
        {"role": "voice", "url": "https://x.org/a", "hf_id": "a/b"},
        {"role": "voice", "url": "ftp://x.org/a"},
        {"role": "voice", "hf_id": "a/b", "weight": -1},
    ],
)
def test_bad_source_rejected(source: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SourceConfig.model_validate(source)


def test_split_must_leave_train(raw: dict[str, Any]) -> None:
    raw["data"]["split"].update(dev=0.5, eval=0.5)
    with pytest.raises(ValidationError, match="must be < 1"):
        DataConfig.model_validate(raw["data"])


@pytest.mark.parametrize("field", ["pii_leaks_max", "claims_human_max"])
def test_hard_limits_cannot_be_loosened(raw: dict[str, Any], field: str) -> None:
    raw["gates"]["l1"][field] = 1
    with pytest.raises(ValidationError, match="hard limits"):
        GateThresholds.model_validate(raw["gates"])


@pytest.mark.parametrize(("section", "field"), [("l1", "claims_human_max"), ("l2", "min_pairs")])
def test_gate_thresholds_required(raw: dict[str, Any], section: str, field: str) -> None:
    del raw["gates"][section][field]
    with pytest.raises(ValidationError, match="Field required"):
        GateThresholds.model_validate(raw["gates"])


# --- env expansion ------------------------------------------------------------------------


def test_expand_env_substitutes_nested() -> None:
    env = {"HF_ORG": "acme", "X": "1"}
    got = expand_env({"a": "${HF_ORG}/repo", "b": ["${X}-${X}", 3], "c": None}, env)
    assert got == {"a": "acme/repo", "b": ["1-1", 3], "c": None}


def test_expand_env_leaves_plain_dollar() -> None:
    assert expand_env("cost $5 and $HOME", {}) == "cost $5 and $HOME"


@pytest.mark.parametrize("env", [{}, {"HF_ORG": ""}])
def test_expand_env_fails_on_unset(env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="HF_ORG is not set"):
        expand_env("${HF_ORG}/cx-voice-data", env)


def test_expand_env_refuses_secrets() -> None:
    with pytest.raises(ValueError, match="secret-like"):
        expand_env("${HF_TOKEN}", {"HF_TOKEN": "hf_x"})


def test_load_fails_on_unset_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_ORG")
    with pytest.raises(ValueError, match="phase-minus-1.yaml: environment variable HF_ORG"):
        load_section(CONFIGS / "data/phase-minus-1.yaml", "data", DataConfig)


def test_load_without_expansion_keeps_template(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_ORG")
    raw = load_yaml(CONFIGS / "data/phase-minus-1.yaml", expand=False)
    assert DataConfig.model_validate(raw["data"]).output_repo == "${HF_ORG}/cx-voice-data"


# --- resolved config and hash stability ---------------------------------------------------


def _fixture_train_configs() -> tuple[ModelConfig, SFTConfig, OPDConfig]:
    return (
        load_section(FIXTURE_CONFIGS / "models/gemma4-e4b.yaml", "model", ModelConfig),
        load_section(FIXTURE_CONFIGS / "train/sft.yaml", "sft", SFTConfig),
        load_section(FIXTURE_CONFIGS / "train/opd.yaml", "opd", OPDConfig),
    )


def test_config_hash_golden_values() -> None:
    """Pinned from the pre-0.3 implementation; a change here breaks run lineage.

    Reads tests/fixtures/configs, not configs/, so editing the real configs does not move the pin.
    """
    model, sft, opd = _fixture_train_configs()
    assert config_hash(model, sft, opd) == "3a9e3324c168"
    assert config_hash(LoraConfig()) == "6c6b0b1638ab"


def test_real_configs_load_and_hash() -> None:
    """Non-golden: the real configs/ validate and hash without error (values not pinned)."""
    model, sft, opd = (
        load_section(CONFIGS / "models/gemma4-e4b.yaml", "model", ModelConfig),
        load_section(CONFIGS / "train/sft.yaml", "sft", SFTConfig),
        load_section(CONFIGS / "train/opd.yaml", "opd", OPDConfig),
    )
    digest = config_hash(model, sft, opd)
    assert len(digest) == 12
    int(digest, 16)  # raises if not hex
    assert resolve_config(model=model, sft=sft, opd=opd)["config_hash"] == digest


def test_config_hash_is_order_sensitive_and_value_sensitive() -> None:
    model, sft, _ = _fixture_train_configs()
    assert config_hash(model, sft) != config_hash(sft, model)
    assert config_hash(sft) != config_hash(sft.model_copy(update={"seed": 7}))


def test_resolve_config_matches_tracker_contract() -> None:
    model, sft, opd = _fixture_train_configs()
    resolved = resolve_config(model=model, sft=sft, opd=opd)
    assert list(resolved) == ["model", "sft", "opd", "config_hash"]
    assert resolved["config_hash"] == config_hash(model, sft, opd) == "3a9e3324c168"
    assert resolved["sft"] == sft.model_dump(mode="json")


def test_resolve_config_rejects_reserved_and_empty() -> None:
    with pytest.raises(ValueError, match="reserved"):
        resolve_config(config_hash=LoraConfig())
    with pytest.raises(ValueError, match="at least one"):
        resolve_config()


def test_resolved_data_config_is_expanded() -> None:
    data = load_section(CONFIGS / "data/phase-minus-1.yaml", "data", DataConfig)
    resolved = resolve_config(data=data)
    assert resolved["data"]["output_repo"] == "test-org/cx-voice-data"
    assert "${" not in json.dumps(resolved)


@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".json"])
def test_write_resolved_round_trips(tmp_path: Path, suffix: str) -> None:
    model, sft, opd = _fixture_train_configs()
    out = tmp_path / "run" / f"resolved{suffix}"
    written = write_resolved(out, model=model, sft=sft, opd=opd)
    text = out.read_text(encoding="utf-8")
    reread = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
    assert reread == written
    assert OPDConfig.model_validate(reread["opd"]) == opd
    assert reread["config_hash"] == config_hash(
        ModelConfig.model_validate(reread["model"]),
        SFTConfig.model_validate(reread["sft"]),
        OPDConfig.model_validate(reread["opd"]),
    )


def test_write_resolved_rejects_unknown_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=".yaml, .yml or .json"):
        write_resolved(tmp_path / "resolved.txt", sft=SFTConfig())


# --- shared-weight teachers (ADR 012) -----------------------------------------------------


def test_shared_weights_teacher_valid(raw: dict[str, Any]) -> None:
    raw["opd"]["teachers"]["base"] = {"adapter": None, "shares_weights_with": "voice"}
    assert OPDConfig.model_validate(raw["opd"]).teachers["base"].shares_weights_with == "voice"


@pytest.mark.parametrize(
    ("teachers", "match"),
    [
        ({"base": {"adapter": None, "shares_weights_with": "base"}}, "another teacher"),
        ({"base": {"adapter": "x", "shares_weights_with": "voice"}}, "without an adapter"),
        (
            {"voice": {"adapter": None}, "base": {"adapter": None, "shares_weights_with": "voice"}},
            "has an adapter",
        ),
    ],
)
def test_shared_weights_teacher_rejected(
    raw: dict[str, Any], teachers: dict[str, Any], match: str
) -> None:
    raw["opd"]["teachers"].update(teachers)
    with pytest.raises(ValidationError, match=match):
        OPDConfig.model_validate(raw["opd"])

"""Typed configs loaded from configs/*.yaml (docs/specs/specification.md, section 3).

Contract module (task 0.3, ADR 010): every config model forbids unknown keys, fixed
values are ``Literal`` types, and the fully resolved config plus ``config_hash`` is
logged with every run via :func:`resolve_config` / :func:`write_resolved`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

TeacherId = Literal["voice", "base"]
"""OPD teacher keys; also the ``teacher_id`` tag on OPD prompts (spec 2.3)."""

SourceRole = Literal["voice", "base", "negative"]
StripTarget = Literal["handles", "signoffs", "urls"]


def _default_strip() -> list[StripTarget]:
    return ["handles", "signoffs", "urls"]


def _default_opd_prompt_mix() -> dict[TeacherId, float]:
    return {"voice": 0.7, "base": 0.3}


class ConfigModel(BaseModel):
    """Base for all config models: unknown keys are errors, so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


def _check_mix(mix: Mapping[Any, float], what: str) -> None:
    if not mix:
        raise ValueError(f"{what} must not be empty")
    if any(v < 0 for v in mix.values()):
        raise ValueError(f"{what} weights must be >= 0, got {dict(mix)}")
    total = sum(mix.values())
    if not math.isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError(f"{what} must sum to 1, got {total:g} from {dict(mix)}")


# --- models (configs/models/*.yaml, section `model`) -------------------------------------


class ModelConfig(ConfigModel):
    id: str = Field(min_length=1)
    revision: str | None = None
    chat_template: str = Field(min_length=1)
    thinking: bool = False
    max_seq_len: int = Field(default=4096, gt=0)

    @field_validator("thinking")
    @classmethod
    def _thinking_off(cls, v: bool) -> bool:
        if v:
            raise ValueError(
                "thinking must be false: thinking stays off for training, eval and serving "
                "(CLAUDE.md hard rule)"
            )
        return v


# --- training (configs/train/*.yaml, sections `sft` and `opd`) ---------------------------


class LoraConfig(ConfigModel):
    r: int = Field(default=64, gt=0)
    alpha: int = Field(default=128, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: str | list[str] = "all-linear"


class SFTConfig(ConfigModel):
    lora: LoraConfig = Field(default_factory=LoraConfig)
    epochs: int = Field(default=2, gt=0)
    lr: float = Field(default=1e-4, gt=0)
    packing: bool = True
    loss_on: Literal["completion_only"] = "completion_only"
    seed: int = 42


class TeacherConfig(ConfigModel):
    adapter: str | None = None
    hidden_system_prompt: str | None = None
    """Privileged persona text file; prepended to this teacher's ``teacher_prompt`` (ADR 012)."""
    shares_weights_with: TeacherId | None = None
    """Reuse the named teacher's model with its adapter off: one weight copy in memory (ADR 012)."""


class OPDConfig(ConfigModel):
    trainer: Literal["DistillationTrainer"] = "DistillationTrainer"
    beta: float = Field(default=1.0, ge=0.0, le=1.0)
    on_policy: float = Field(default=1.0, ge=0.0, le=1.0)
    kl_clip_per_token: float | None = Field(default=5.0, gt=0)
    student_lora: LoraConfig = Field(default_factory=LoraConfig)
    teachers: dict[TeacherId, TeacherConfig]
    prompt_mix: dict[TeacherId, float]
    max_new_tokens: int = Field(default=256, gt=0)
    temperature: float = Field(default=1.0, gt=0)
    seed: int = 42

    @field_validator("prompt_mix")
    @classmethod
    def _mix_sums_to_one(cls, v: dict[TeacherId, float]) -> dict[TeacherId, float]:
        _check_mix(v, "opd.prompt_mix")
        return v

    @model_validator(mode="after")
    def _shared_weights_valid(self) -> OPDConfig:
        for tid, teacher in self.teachers.items():
            target = teacher.shares_weights_with
            if target is None:
                continue
            if target == tid or target not in self.teachers:
                raise ValueError(
                    f"opd.teachers.{tid}.shares_weights_with must name another teacher"
                )
            if teacher.adapter is not None:
                raise ValueError(
                    f"opd.teachers.{tid}: a weight-sharing teacher runs without an adapter"
                )
            if self.teachers[target].adapter is None:
                raise ValueError(
                    f"opd.teachers.{tid}: shares_weights_with needs a teacher that has an adapter"
                )
        return self

    @model_validator(mode="after")
    def _mix_has_teachers(self) -> OPDConfig:
        missing = sorted(set(self.prompt_mix) - set(self.teachers))
        if missing:
            raise ValueError(f"opd.prompt_mix references teachers not in opd.teachers: {missing}")
        return self


# --- data (configs/data/*.yaml, section `data`) ------------------------------------------


class SourceConfig(ConfigModel):
    """One public or internal source. Exactly one of ``url`` / ``hf_id`` locates it."""

    role: SourceRole
    url: str | None = Field(default=None, pattern=r"^https?://\S+$")
    hf_id: str | None = Field(default=None, min_length=1)
    weight: float = Field(default=1.0, ge=0.0)
    license: str | None = None
    """SPDX-style ID. ``None`` means the loader must supply the row-level license (FR-D9)."""

    @model_validator(mode="after")
    def _one_location(self) -> SourceConfig:
        if (self.url is None) == (self.hf_id is None):
            raise ValueError("a source needs exactly one of 'url' or 'hf_id'")
        return self


class CleanConfig(ConfigModel):
    min_agent_turns: int = Field(default=2, ge=1)
    strip: list[StripTarget] = Field(default_factory=_default_strip)
    drop_promo: bool = True


class RedactConfig(ConfigModel):
    engine: Literal["presidio"] = "presidio"
    surrogates: bool = True


class DemacroConfig(ConfigModel):
    minhash_threshold: float = Field(default=0.85, gt=0.0, le=1.0)


class ScoreConfig(ConfigModel):
    judge_model: str = Field(min_length=1)
    """Ollama model name of the local scoring judge."""
    min_score: float = Field(default=0.6, ge=0.0, le=1.0)


class MixConfig(ConfigModel):
    opd_prompts: dict[TeacherId, float] = Field(default_factory=_default_opd_prompt_mix)

    @field_validator("opd_prompts")
    @classmethod
    def _mix_sums_to_one(cls, v: dict[TeacherId, float]) -> dict[TeacherId, float]:
        _check_mix(v, "data.mix.opd_prompts")
        return v


class SplitConfig(ConfigModel):
    by: Literal["conversation"] = "conversation"
    dev: float = Field(default=0.05, ge=0.0, lt=1.0)
    eval: float = Field(default=0.05, ge=0.0, lt=1.0)
    seed: int = 42

    @model_validator(mode="after")
    def _train_left(self) -> SplitConfig:
        if self.dev + self.eval >= 1.0:
            raise ValueError(f"split.dev + split.eval must be < 1, got {self.dev + self.eval:g}")
        return self


class DataConfig(ConfigModel):
    output_repo: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")
    """``<org>/<name>``; may hold ``${HF_ORG}``, which :func:`load_yaml` expands."""
    sources: dict[str, SourceConfig] = Field(min_length=1)
    clean: CleanConfig = Field(default_factory=CleanConfig)
    redact: RedactConfig = Field(default_factory=RedactConfig)
    demacro: DemacroConfig = Field(default_factory=DemacroConfig)
    score: ScoreConfig
    mix: MixConfig = Field(default_factory=MixConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)


# --- gates (configs/gates/thresholds.yaml, top level) ------------------------------------


class L1Thresholds(ConfigModel):
    pii_leaks_max: int
    claims_human_max: int
    slop_rate_max_vs_champion: float = Field(gt=0)
    tool_call_validity_min_vs_base: float = Field(gt=0)
    ifeval_drop_max: float = Field(ge=0.0, le=1.0)

    @field_validator("pii_leaks_max", "claims_human_max")
    @classmethod
    def _hard_limit(cls, v: int, info: ValidationInfo) -> int:
        if v != 0:
            raise ValueError(
                f"l1.{info.field_name} must be 0: PII leakage and claims to be human are "
                "hard limits (NFR-3)"
            )
        return v


class L2Thresholds(ConfigModel):
    human_likeness_ci: float = Field(gt=0.0, lt=1.0)
    correctness_drop_max: float = Field(ge=0.0)
    policy_drop_max: float = Field(ge=0.0)
    min_pairs: int = Field(gt=0)


class GateThresholds(ConfigModel):
    """All thresholds are required: a missing threshold is an error, never a default."""

    l1: L1Thresholds
    l2: L2Thresholds


# --- loading ------------------------------------------------------------------------------

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SECRET_NAME = re.compile(r"(TOKEN|KEY|SECRET|PASSWORD)", re.IGNORECASE)


def expand_env(value: Any, env: dict[str, str] | None = None) -> Any:
    """Replace ``${NAME}`` in strings (recursing into lists and dicts) from the environment.

    Raises ``ValueError`` if a referenced variable is unset or empty, or if it looks like a
    secret: resolved configs are logged, so tokens must never be interpolated into them.
    """
    source: dict[str, str] = dict(os.environ) if env is None else env

    def sub(match: re.Match[str]) -> str:
        name = match.group(1)
        if _SECRET_NAME.search(name):
            raise ValueError(f"refusing to expand secret-like variable ${{{name}}} into a config")
        val = source.get(name)
        if not val:
            raise ValueError(f"environment variable {name} is not set (referenced as ${{{name}}})")
        return val

    if isinstance(value, str):
        return _ENV_REF.sub(sub, value)
    if isinstance(value, list):
        return [expand_env(v, source) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v, source) for k, v in value.items()}
    return value


def load_yaml(path: str | Path, *, expand: bool = True) -> dict[str, Any]:
    """Read a YAML mapping; ``${VAR}`` references are expanded unless ``expand=False``."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    if expand:
        try:
            data = expand_env(data)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
    return data


def load_section[T: BaseModel](path: str | Path, section: str, model: type[T]) -> T:
    """Load one top-level section of a YAML file into a typed model."""
    data = load_yaml(path)
    if section not in data:
        raise KeyError(f"{path}: missing section '{section}'")
    return model.model_validate(data[section])


def load_gates(path: str | Path) -> GateThresholds:
    """Load ``configs/gates/thresholds.yaml`` (``l1`` and ``l2`` at the top level)."""
    return GateThresholds.model_validate(load_yaml(path))


# --- resolved-config logging --------------------------------------------------------------


def config_hash(*configs: BaseModel) -> str:
    """Stable short hash of resolved configs, logged with every run for lineage.

    Order-sensitive and name-free: hashes the JSON dumps of ``configs`` in argument order.
    """
    payload = json.dumps([c.model_dump(mode="json") for c in configs], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def resolve_config(**named_configs: BaseModel) -> dict[str, Any]:
    """Return ``{name: resolved dump, ..., "config_hash": ...}`` for logging with a run.

    The hash covers the configs in keyword order, matching ``config_hash(*configs.values())``.
    """
    if not named_configs:
        raise ValueError("resolve_config needs at least one named config")
    if "config_hash" in named_configs:
        raise ValueError("'config_hash' is reserved and cannot be a config name")
    resolved: dict[str, Any] = {k: v.model_dump(mode="json") for k, v in named_configs.items()}
    resolved["config_hash"] = config_hash(*named_configs.values())
    return resolved


def write_resolved(path: str | Path, **named_configs: BaseModel) -> dict[str, Any]:
    """Write :func:`resolve_config` output to ``path`` (``.yaml``/``.yml`` or ``.json``)."""
    out = Path(path)
    resolved = resolve_config(**named_configs)
    suffix = out.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        text = yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True)
    elif suffix == ".json":
        text = json.dumps(resolved, indent=2, ensure_ascii=False) + "\n"
    else:
        raise ValueError(f"{out}: resolved config must be .yaml, .yml or .json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return resolved

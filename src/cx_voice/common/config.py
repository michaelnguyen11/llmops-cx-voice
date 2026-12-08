"""Typed configs loaded from configs/*.yaml (docs/specs/specification.md, section 3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class ModelConfig(BaseModel):
    id: str
    revision: str | None = None
    chat_template: str
    thinking: bool = False
    max_seq_len: int = 4096


class LoraConfig(BaseModel):
    r: int = 64
    alpha: int = 128
    dropout: float = 0.0
    target_modules: str | list[str] = "all-linear"


class SFTConfig(BaseModel):
    lora: LoraConfig = Field(default_factory=LoraConfig)
    epochs: int = 2
    lr: float = 1e-4
    packing: bool = True
    loss_on: str = "completion_only"
    seed: int = 42


class TeacherConfig(BaseModel):
    adapter: str | None = None
    hidden_system_prompt: str | None = None


class OPDConfig(BaseModel):
    trainer: str = "DistillationTrainer"
    beta: float = 1.0
    on_policy: float = 1.0
    kl_clip_per_token: float | None = 5.0
    student_lora: LoraConfig = Field(default_factory=LoraConfig)
    teachers: dict[str, TeacherConfig]
    prompt_mix: dict[str, float]
    max_new_tokens: int = 256
    temperature: float = 1.0
    seed: int = 42


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def load_section(path: str | Path, section: str, model: type[T]) -> T:
    """Load one top-level section of a YAML file into a typed model."""
    data = load_yaml(path)
    if section not in data:
        raise KeyError(f"{path}: missing section '{section}'")
    return model.model_validate(data[section])


def config_hash(*configs: BaseModel) -> str:
    """Stable short hash of resolved configs, logged with every run for lineage."""
    payload = json.dumps([c.model_dump(mode="json") for c in configs], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]

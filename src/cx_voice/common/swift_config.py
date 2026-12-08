"""Checks on ms-swift argument files ``configs/swift/*.yaml`` (spec sections 3.2-3.3).

Training configs are ms-swift YAML, validated by ms-swift itself in the swift image. Host code
only checks the keys our lineage depends on. This module must never import ``swift``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

REQUIRED_SWIFT_KEYS: tuple[str, ...] = (
    "model",
    "model_revision",
    "use_hf",
    "torch_dtype",
    "attn_impl",
    "tuner_type",
    "seed",
    "report_to",
    "enable_thinking",
)
"""Keys every ``configs/swift/*.yaml`` must set (spec 3.2)."""

INJECTED_SWIFT_KEYS: tuple[str, ...] = (
    "dataset",
    "val_dataset",
    "adapters",
    "output_dir",
    "run_name",
    "logging_dir",
)
"""Keys ``cxv train run`` injects per run (spec 3.3); a checked-in file must not set them."""

UNPINNED_REVISIONS = frozenset({"main", "master", "HEAD"})


def _report_to_has_mlflow(value: Any) -> bool:
    if isinstance(value, str):
        return value == "mlflow"
    if isinstance(value, list):
        return "mlflow" in value
    return False


def check_swift_config(cfg: Mapping[str, Any]) -> list[str]:
    """Return the errors in a checked-in ms-swift config dict; an empty list means OK.

    Rules (spec 3.2-3.4): every required key is present; ``use_hf`` is ``true``;
    ``report_to`` includes ``mlflow``; ``enable_thinking`` is ``false`` and
    ``add_non_thinking_prefix`` is not turned off; ``model_revision``
    is pinned (not a branch such as ``main``); no injected key is set; and a config that
    routes teachers by ``teacher_tag_key`` sets ``remove_unused_columns: false`` so the
    routing column reaches the trainer.
    """
    errors = [f"missing required key '{k}'" for k in REQUIRED_SWIFT_KEYS if k not in cfg]

    if "use_hf" in cfg and cfg["use_hf"] is not True:
        errors.append(f"use_hf must be true (Hugging Face Hub), got {cfg['use_hf']!r}")
    if "report_to" in cfg and not _report_to_has_mlflow(cfg["report_to"]):
        errors.append(f"report_to must include 'mlflow', got {cfg['report_to']!r}")
    if "enable_thinking" in cfg and cfg["enable_thinking"] is not False:
        errors.append(f"enable_thinking must be false, got {cfg['enable_thinking']!r}")
    if cfg.get("add_non_thinking_prefix", True) is not True:
        errors.append("add_non_thinking_prefix must stay true (thinking off in training targets)")
    if "model_revision" in cfg:
        rev = cfg["model_revision"]
        if not isinstance(rev, str) or not rev.strip() or rev in UNPINNED_REVISIONS:
            errors.append(f"model_revision must pin a commit or tag, got {rev!r}")

    errors.extend(
        f"key '{k}' is injected by cxv train run and must not be set"
        for k in INJECTED_SWIFT_KEYS
        if k in cfg
    )

    if "teacher_tag_key" in cfg and cfg.get("remove_unused_columns") is not False:
        errors.append(
            "teacher_tag_key needs remove_unused_columns: false, or ms-swift drops the "
            "routing column"
        )
    return errors

"""Checks on ms-swift argument files ``configs/swift/*.yaml`` (spec sections 3.2-3.3).

Training configs are ms-swift YAML, validated by ms-swift itself in the swift image. Host code
only checks the keys our lineage depends on. This module must never import ``swift``.
"""

from __future__ import annotations

import re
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
    "add_version",
)
"""Keys ``cxv train run`` injects per run (spec 3.3); a checked-in file must not set them.

``add_version`` is injected as ``false``: ms-swift defaults it to true
(``swift/arguments/sft_args.py:162``) and would write to ``<output_dir>/vX-<timestamp>/``.
"""

REFUSED_SWIFT_KEYS: tuple[str, ...] = (
    "hub_token",
    "cached_dataset",
    "cached_val_dataset",
    "push_to_hub",
    "resume_from_checkpoint",
)
"""Keys a checked-in file must never set (spec 3.2): a secret (``hub_token`` comes from env),
or inputs/outputs that bypass lineage (pre-tokenised caches, Hub pushes outside ``cxv``,
resuming from an unrecorded checkpoint)."""

MODEL_REF_KEYS: tuple[str, ...] = (
    "model",
    "teacher_model",
    "ref_model",
    "reward_model",
    "prm_model",  # swift/arguments/sampling_args.py:59
    "orm_model",  # swift/arguments/sampling_args.py:60
)
"""Keys naming a model (string or list); none may point at a CX Voice model repo or a local
path (``/``, ``.``, ``~``): a local checkpoint could hold weights trained on unapproved data."""
REFUSED_ADAPTER_KEYS: tuple[str, ...] = (
    "teacher_adapters",
    "ref_adapters",
    "reward_adapters",  # swift/arguments/rlhf_args.py:32
    "ref_adapter",  # not an ms-swift key at 93e0f54; refused defensively
)
"""Adapter keys a checked-in file must not set: trained weights enter only through
``cxv train run --adapter``, where their provenance is checked."""
OWN_MODEL_MARKER = "cx-voice-"
LOCAL_PATH_PREFIXES = ("/", ".", "~")

UNPINNED_REVISIONS = frozenset({"main", "master", "HEAD"})

_SCI_STRING = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$")
"""PyYAML (YAML 1.1) reads ``1e-4`` as a string; write ``1.0e-4`` (spec 3.4)."""


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _report_to_ok(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value) and "mlflow" in value


def check_swift_config(cfg: Mapping[str, Any]) -> list[str]:
    """Return the errors in a checked-in ms-swift config dict; an empty list means OK.

    Rules (spec 3.2-3.4): every required key is present; ``use_hf`` is ``true``;
    ``report_to`` includes ``mlflow``; no model key points at a ``cx-voice-`` repo or a local
    path; no ``teacher_adapters`` / ``ref_adapters`` / ``reward_adapters`` / ``ref_adapter``
    is set; ``enable_thinking`` is ``false`` and ``add_non_thinking_prefix`` is not turned off;
    ``model_revision`` is pinned (not a branch such as ``main``); no injected or refused key is
    set; no value is a scientific-notation string (``1e-4``, which PyYAML reads as text);
    and a config that
    routes teachers by ``teacher_tag_key`` sets ``remove_unused_columns: false`` so the
    routing column reaches the trainer.
    """
    errors = [f"missing required key '{k}'" for k in REQUIRED_SWIFT_KEYS if k not in cfg]

    if "use_hf" in cfg and cfg["use_hf"] is not True:
        errors.append(f"use_hf must be true (Hugging Face Hub), got {cfg['use_hf']!r}")
    if "report_to" in cfg and not _report_to_ok(cfg["report_to"]):
        errors.append(
            f"report_to must be a list of strings including 'mlflow', got {cfg['report_to']!r}"
        )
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
    errors.extend(
        f"key '{k}' is refused (secret or lineage bypass)" for k in REFUSED_SWIFT_KEYS if k in cfg
    )
    errors.extend(
        f"key '{k}' names a CX Voice model repo ({v!r}); trained weights enter only through "
        "`cxv train run --adapter`"
        for k in MODEL_REF_KEYS
        for v in _as_list(cfg.get(k))
        if isinstance(v, str) and OWN_MODEL_MARKER in v
    )
    errors.extend(
        f"key '{k}' is a local path ({v!r}); name a Hub model id (org/name) instead, trained "
        "weights enter only through `cxv train run --adapter`"
        for k in MODEL_REF_KEYS
        for v in _as_list(cfg.get(k))
        if isinstance(v, str) and v.startswith(LOCAL_PATH_PREFIXES)
    )
    errors.extend(
        f"key '{k}' is refused: trained adapters enter only through `cxv train run --adapter`"
        for k in REFUSED_ADAPTER_KEYS
        if k in cfg
    )
    errors.extend(
        f"key '{k}' is the string {v!r}; write a YAML float such as 1.0e-4"
        for k, v in cfg.items()
        if k != "model_revision" and isinstance(v, str) and _SCI_STRING.match(v)
    )

    if "teacher_tag_key" in cfg and cfg.get("remove_unused_columns") is not False:
        errors.append(
            "teacher_tag_key needs remove_unused_columns: false, or ms-swift drops the "
            "routing column"
        )
    return errors

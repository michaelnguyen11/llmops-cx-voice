"""Every checked-in ms-swift config obeys spec 3.2-3.4 (host-side check, no swift import)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from cx_voice.common.swift_config import (
    INJECTED_SWIFT_KEYS,
    REQUIRED_SWIFT_KEYS,
    check_swift_config,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "swift"
RUNNABLE = sorted(CONFIG_DIR.glob("*.yaml"))  # the glob cxv and the Makefile use
PLACEHOLDERS = sorted((CONFIG_DIR / "placeholders").glob("*.yaml"))
FILES = RUNNABLE + PLACEHOLDERS
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _load(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text())
    assert isinstance(cfg, dict)
    return cfg


def _is_placeholder(path: Path) -> bool:
    return path.read_text().startswith("# PLACEHOLDER")


def test_expected_files_exist() -> None:
    assert {p.name for p in RUNNABLE} == {
        "sft-qwen35-4b.yaml",
        "opsd-qwen35-4b.yaml",
        "sft-qwen35-4b-grounded.yaml",
        "opsd-qwen35-4b-grounded.yaml",
        "opsd-qwen35-4b-fixed-teacher.yaml",
    }
    assert {p.name for p in PLACEHOLDERS} == {"sft-qwen4-35b.yaml", "opsd-qwen4-35b.yaml"}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_config_is_valid(path: Path) -> None:
    cfg = _load(path)
    assert check_swift_config(cfg) == []
    assert all(k in cfg for k in REQUIRED_SWIFT_KEYS)
    assert not any(k in cfg for k in INJECTED_SWIFT_KEYS)
    assert cfg["use_hf"] is True
    assert cfg["enable_thinking"] is False
    assert "mlflow" in cfg["report_to"]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_model_revision_is_sha(path: Path) -> None:
    rev = _load(path)["model_revision"]
    if _is_placeholder(path) and not SHA_RE.match(str(rev)):
        return  # placeholder files may carry a marked, unresolved revision
    assert SHA_RE.match(str(rev)), rev


@pytest.mark.parametrize("path", [p for p in FILES if p.name.startswith("opsd-")], ids=str)
def test_opsd_files(path: Path) -> None:
    cfg = _load(path)
    assert cfg["rlhf_type"] == "gkd"
    assert cfg["remove_unused_columns"] is False


@pytest.mark.parametrize("path", [p for p in FILES if p.name.startswith("sft-")], ids=str)
def test_sft_files_have_no_rlhf_keys(path: Path) -> None:
    assert "rlhf_type" not in _load(path)


def test_placeholders_are_not_runnable_by_glob() -> None:
    runnable = {p.resolve() for p in CONFIG_DIR.glob("*.yaml")}
    assert PLACEHOLDERS
    assert not runnable & {p.resolve() for p in PLACEHOLDERS}


@pytest.mark.parametrize("path", PLACEHOLDERS, ids=str)
def test_placeholder_files_are_marked(path: Path) -> None:
    assert _is_placeholder(path)
    assert check_swift_config(_load(path)) == []


@pytest.mark.parametrize("path", RUNNABLE, ids=str)
def test_runnable_files_are_not_placeholders(path: Path) -> None:
    assert not _is_placeholder(path)


ALL_YAMLS = sorted(CONFIG_DIR.rglob("*.yaml"))
PLUGIN = "plugins/gb10_conv3d_no_cudnn.py"


@pytest.mark.parametrize("path", ALL_YAMLS, ids=lambda p: str(p.relative_to(CONFIG_DIR)))
def test_gb10_plugin_convention(path: Path) -> None:
    """Repository convention (spec 3.2): every config loads the GB10 Conv3d plugin."""
    plugins = _load(path)["external_plugins"]
    assert PLUGIN in plugins
    for entry in plugins:
        assert entry.startswith("plugins/"), entry
        assert (CONFIG_DIR.parents[1] / entry).is_file(), entry


RUNNABLE_SFT = [p for p in RUNNABLE if p.name.startswith("sft-")]
RUNNABLE_OPSD = [p for p in RUNNABLE if p.name.startswith("opsd-")]
FIXED_TEACHER = CONFIG_DIR / "opsd-qwen35-4b-fixed-teacher.yaml"
DYNAMIC_OPSD = [p for p in RUNNABLE_OPSD if p != FIXED_TEACHER]


@pytest.mark.parametrize("path", RUNNABLE_SFT, ids=lambda p: p.name)
def test_sft_loss_on_last_round(path: Path) -> None:
    """Loss on the last assistant turn only (spec 2.2)."""
    assert _load(path)["loss_scale"] == "last_round"


@pytest.mark.parametrize("path", RUNNABLE_SFT, ids=lambda p: p.name)
def test_group_by_length_never_with_lazy_tokenize(path: Path) -> None:
    """group_by_length reads a `lengths` column only eager tokenization adds (2.3;
    swift/arguments/base_args/base_args.py:166-175, swift/trainers/mixin.py:1498)."""
    cfg = _load(path)
    if cfg.get("group_by_length"):
        assert cfg.get("lazy_tokenize") is not True


@pytest.mark.parametrize("path", DYNAMIC_OPSD, ids=lambda p: p.name)
def test_opsd_dynamic_self_teacher(path: Path) -> None:
    """OPSD (ADR-012): GKD, fully on-policy reverse KL, student weights as the teacher."""
    cfg = _load(path)
    assert cfg["rlhf_type"] == "gkd"
    assert cfg["lmbda"] == 1.0
    assert cfg["beta"] == 1.0
    assert cfg["sft_alpha"] == 0
    assert "teacher_model" not in cfg  # dynamic self-teacher reading teacher_prompt
    assert "teacher_model_server" not in cfg
    assert cfg["remove_unused_columns"] is False  # keeps teacher_id and the grounded columns
    assert cfg["use_vllm"] is True
    assert cfg["vllm_mode"] == "colocate"


FIXED_TEACHER_KEYS = {"teacher_model", "teacher_model_revision", "teacher_model_type", "model_type"}


def test_fixed_teacher_config_differs_only_in_the_teacher_keys() -> None:
    """Task 3.1: the fixed-teacher file is a copy of the plain OPSD config plus the teacher keys
    (YAML has no include; comments may differ). `teacher_adapters` is injected by cxv, never set."""
    plain = _load(CONFIG_DIR / "opsd-qwen35-4b.yaml")
    fixed = _load(FIXED_TEACHER)
    changed = {k for k in plain.keys() | fixed.keys() if plain.get(k) != fixed.get(k)}
    assert changed == FIXED_TEACHER_KEYS
    assert fixed["teacher_model"] == fixed["model"]
    assert fixed["teacher_model_revision"] == fixed["model_revision"]
    assert fixed["teacher_model_type"] == fixed["model_type"] == "qwen3_5"
    assert fixed["use_hf"] is True
    assert "teacher_adapters" not in fixed


# Task G.6: the grounded configs are copies of the plain ones; only these keys may differ.
GROUNDED_CHANGES = {
    "sft-qwen35-4b": {"max_length"},
    # 3.1: the plain OPSD config took the grounded vLLM memory keys (one GB10 memory plan).
    "opsd-qwen35-4b": {"max_completion_length", "vllm_max_model_len"},
}


@pytest.mark.parametrize("stem", sorted(GROUNDED_CHANGES))
def test_grounded_config_differs_only_where_measured(stem: str) -> None:
    plain = _load(CONFIG_DIR / f"{stem}.yaml")
    grounded = _load(CONFIG_DIR / f"{stem}-grounded.yaml")
    changed = {
        k for k in plain.keys() | grounded.keys() if plain.get(k, None) != grounded.get(k, None)
    }
    assert changed == GROUNDED_CHANGES[stem]


# Measured 2026-12-09 (docs/runbooks/grounded-training.md): Qwen3.5-4B tokenizer, chat template,
# thinking off, whole MultiDoc2Dial train pool. Re-measure when the data or the RAG layout changes.
MEASURED_TEACHER_VIEW_MAX = 1630
"""Longest OPSD teacher view (persona + docs + customer message), in tokens."""
MEASURED_GROUNDED_SFT_ROW_MAX = 1541
"""Longest grounded SFT row (prompt + target), in tokens; measured on v0 with [n] markers."""


def test_grounded_opsd_teacher_view_fits() -> None:
    """Memory bound on the TEACHER view. Over-long student prompts are resampled
    (swift/rlhf_trainers/gkd_trainer.py:306-307), the teacher view is not; at 93e0f54 the trainer
    encodes with max_length None (swift/rlhf_trainers/rollout_mixin.py:1776-1783), so an over-long
    teacher view does not raise but grows memory without a cap."""
    cfg = _load(CONFIG_DIR / "opsd-qwen35-4b-grounded.yaml")
    assert MEASURED_TEACHER_VIEW_MAX + cfg["max_completion_length"] <= cfg["max_length"]


@pytest.mark.parametrize("path", RUNNABLE_OPSD, ids=lambda p: p.name)
def test_opsd_vllm_memory(path: Path) -> None:
    cfg = _load(path)
    assert 0 < cfg["vllm_gpu_memory_utilization"] <= 0.25  # GB10 memory plan (gb10-notes.md)
    assert json.loads(cfg["vllm_limit_mm_per_prompt"]) == {"image": 0, "video": 0}
    # max_length bounds the prompt and the completion comes on top (swift/rlhf_trainers/utils.py:
    # 791-795); vLLM raises when max_model_len - prompt <= 0 (swift/infer_engine/infer_engine.py:
    # 245-256). Unset, vLLM sizes for the model's 262,144 tokens.
    assert cfg["vllm_max_model_len"] == cfg["max_length"] + cfg["max_completion_length"]


SMOKE = sorted((CONFIG_DIR / "smoke").glob("*.yaml"))


@pytest.mark.parametrize("path", FILES + SMOKE, ids=lambda p: p.name)
def test_no_deepspeed(path: Path) -> None:
    """The swift image has no deepspeed (gb10-notes.md), and ms-swift refuses any `deepspeed` value
    at arg parsing (swift/arguments/sft_args.py:265-267): the 3.1 OPSD probe died there."""
    assert "deepspeed" not in _load(path)


def test_grounded_sft_rows_fit() -> None:
    sft = _load(CONFIG_DIR / "sft-qwen35-4b-grounded.yaml")
    assert sft["max_length"] >= MEASURED_GROUNDED_SFT_ROW_MAX


@pytest.mark.parametrize("path", [p for p in RUNNABLE if p.name.startswith("opsd-")], ids=str)
def test_opsd_files_log_step_metrics(path: Path) -> None:
    """Roadmap step 1: the OPSD metrics callback, its plugin and its input are on."""
    cfg = _load(path)
    assert "plugins/cxv_opsd_metrics.py" in cfg["external_plugins"]
    assert cfg["callbacks"] == ["cxv_opsd_metrics"]
    assert cfg["log_completions"] is True
    assert 100 % cfg["logging_steps"] == 0


@pytest.mark.parametrize("path", [p for p in FILES if p.name.startswith("sft-")], ids=str)
def test_sft_files_have_no_opsd_metrics(path: Path) -> None:
    cfg = _load(path)
    assert "callbacks" not in cfg
    assert "plugins/cxv_opsd_metrics.py" not in cfg["external_plugins"]


@pytest.mark.parametrize("path", RUNNABLE_OPSD, ids=lambda p: p.name)
def test_opsd_colocate_sets_single_process_dist(path: Path) -> None:
    """GKD + colocate vLLM needs RANK etc. (swift/arguments/rlhf_args.py:345-346 sets them for
    GRPO only; swift/rlhf_trainers/rollout_mixin.py:526), so the plugin loads first."""
    cfg = _load(path)
    assert cfg["rlhf_type"] == "gkd"
    if cfg.get("use_vllm") and cfg.get("vllm_mode") == "colocate":
        assert cfg["external_plugins"][0] == "plugins/single_process_dist.py"


def test_single_process_dist_plugin_is_tiny_and_host_free() -> None:
    """It runs only inside the swift image: no cx_voice import, one swift call."""
    text = (CONFIG_DIR.parents[1] / "plugins" / "single_process_dist.py").read_text()
    assert "import cx_voice" not in text and "from cx_voice" not in text
    assert text.count("set_default_ddp_config()") == 2  # docstring mention + the call


@pytest.mark.parametrize("name", ["sft-qwen35-4b.yaml", "sft-qwen35-4b-grounded.yaml"])
def test_sft_batches_fit_gb10_memory(name: str) -> None:
    """Train batch 8 and eval batch 8 were both killed by the memory watchdog (gb10-notes.md,
    "SFT batch size and loss memory"); 16 rows per optimizer step stay."""
    cfg = _load(CONFIG_DIR / name)
    assert cfg["per_device_train_batch_size"] <= 4
    assert cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] == 16
    assert cfg["per_device_eval_batch_size"] <= 2

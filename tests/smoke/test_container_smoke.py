"""Container smoke tests for the pinned 0.2 stack (run inside the `sft` or `opd` image).

Each image sets ``CXV_IMAGE`` (`sft` or `opd`). Tests for the other image are skipped, and
unsloth and trl's DistillationTrainer are never imported in the same process (CLAUDE.md).

Run on the GB10 through the queue, never directly while Ollama serves:

    cxv queue submit --image opd -- python -m pytest -m smoke -s -p no:cacheprovider tests/smoke
    cxv queue submit --image sft -- python -m pytest -m smoke -s -p no:cacheprovider tests/smoke

The ``--image`` launcher (ADR-011) adds the job label, runs as your uid, caps memory,
passes only allowlisted env and sets ``CXV_CONTAINER_DIGEST`` to the image id.

Peaks are written as JSON lines to ``$CXV_SMOKE_REPORT`` (default: the test's tmp dir) and
printed. Set ``CXV_SMOKE_REAL_GEMMA=1`` to also run the logits check on the pinned
google/gemma-4-E4B-it weights (downloads about 16 GB).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytestmark = [pytest.mark.smoke, pytest.mark.gpu]

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU (the GB10)", allow_module_level=True)

CXV_IMAGE = os.environ.get("CXV_IMAGE", "")
if CXV_IMAGE == "sft":
    import unsloth  # noqa: F401  must come before transformers, peft and trl

ROOT = Path(__file__).resolve().parents[2]
TINY_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_MODEL_REVISION = "edca82771e1fad8f0b7ce110ffe770c682043fec"
# Cap this process so a runaway kernel cannot take the whole unified memory (CLAUDE.md).
MEMORY_FRACTION = 0.5


only_opd = pytest.mark.skipif(CXV_IMAGE != "opd", reason="OPD test: needs CXV_IMAGE=opd")
only_sft = pytest.mark.skipif(CXV_IMAGE != "sft", reason="SFT test: needs CXV_IMAGE=sft")


@pytest.fixture(autouse=True)
def _never_mix_unsloth_and_opd_trl() -> Iterator[None]:
    """Fail if unsloth is imported next to the OPD trl (the one with DistillationTrainer).

    trl 1.15.0 (sft pin) already ships a `trl.trainer.distillation_trainer` module that
    unsloth itself imports, so the module name cannot be the guard; the trl version is.
    """

    def mixed() -> bool:
        trl = sys.modules.get("trl")
        opd_trl = trl is not None and getattr(trl, "__version__", "") != "1.15.0"
        return "unsloth" in sys.modules and opd_trl

    assert not mixed(), "unsloth and the opd trl (DistillationTrainer) in one process"
    yield
    assert not mixed(), "unsloth and the opd trl (DistillationTrainer) in one process"


def _mem_available_gb() -> float:
    import psutil

    return float(psutil.virtual_memory().available) / 2**30


@pytest.fixture
def memory_peaks(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[dict[str, Any]]:
    """Reset CUDA peak stats, then record the peaks and host MemAvailable for the test."""
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    extra: dict[str, Any] = {}
    available_before = _mem_available_gb()
    yield extra
    torch.cuda.synchronize()
    record = {
        "test": request.node.name,
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "mem_available_before_gb": round(available_before, 2),
        "mem_available_after_gb": round(_mem_available_gb(), 2),
        "container_digest": os.environ.get("CXV_CONTAINER_DIGEST", "unknown"),
        **extra,
    }
    report = Path(os.environ.get("CXV_SMOKE_REPORT", tmp_path / "smoke-report.jsonl"))
    with report.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(f"[smoke] {json.dumps(record)}")
    for key, value in record.items():
        request.node.user_properties.append((key, value))


def test_fla_gated_delta_rule_matches_reference(memory_peaks: dict[str, Any]) -> None:
    """FLA's Triton chunk kernel (forward and backward) compiles on sm_121 and matches torch."""
    pytest.importorskip("fla")
    import torch.nn.functional as F
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, naive_recurrent_gated_delta_rule

    torch.manual_seed(0)
    b, t, h, d = 1, 128, 2, 64
    q = torch.randn(b, t, h, d, device="cuda")
    k = F.normalize(torch.randn(b, t, h, d, device="cuda"), p=2, dim=-1)
    v = torch.randn(b, t, h, d, device="cuda")
    g = F.logsigmoid(torch.rand(b, t, h, device="cuda"))
    beta = torch.rand(b, t, h, device="cuda").sigmoid()

    ref, _ = naive_recurrent_gated_delta_rule(q, k, v, beta, g)

    q_, k_, v_ = (x.bfloat16().requires_grad_() for x in (q, k, v))
    out, _ = chunk_gated_delta_rule(q_, k_, v_, g, beta.bfloat16())
    out.float().sum().backward()

    rel_err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
    memory_peaks["fla_rel_err"] = rel_err
    assert rel_err < 0.05
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q_, k_, v_))


def _logits_cache_on_off(model: Any, input_ids: Any) -> float:
    with torch.no_grad():
        on = model(input_ids=input_ids, use_cache=True).logits.float()
        off = model(input_ids=input_ids, use_cache=False).logits.float()
    assert torch.isfinite(on).all() and torch.isfinite(off).all()
    return float((on - off).abs().max().item())


def test_gemma4_kv_shared_logits_use_cache_on_off(memory_peaks: dict[str, Any]) -> None:
    """transformers#45242: Gemma 4 KV-shared layers must not depend on use_cache.

    Tiny random Gemma 4 text model with KV sharing and a sequence longer than the sliding
    window, so both shared-KV and sliding-window masking paths run.
    """
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    config = Gemma4TextConfig(
        vocab_size=1024,
        vocab_size_per_layer_input=1024,
        hidden_size=128,
        hidden_size_per_layer_input=16,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        num_kv_shared_layers=2,
        sliding_window=16,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(config).to("cuda", torch.float32).eval()
    model.config._attn_implementation = "sdpa"  # head_dim 512 globals rule out FA2 on real Gemma 4
    input_ids = torch.randint(3, config.vocab_size, (2, 64), device="cuda")

    max_diff = _logits_cache_on_off(model, input_ids)
    memory_peaks["gemma4_tiny_max_abs_diff"] = max_diff
    assert max_diff < 1e-4


@only_opd
@pytest.mark.skipif(
    os.environ.get("CXV_SMOKE_REAL_GEMMA") != "1", reason="set CXV_SMOKE_REAL_GEMMA=1"
)
def test_gemma4_e4b_pinned_logits_use_cache_on_off(memory_peaks: dict[str, Any]) -> None:
    """Same check on the pinned google/gemma-4-E4B-it weights, loaded text-only with sdpa."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from cx_voice.common.config import ModelConfig, load_section

    cfg = load_section(ROOT / "configs/models/gemma4-e4b.yaml", "model", ModelConfig)
    assert cfg.revision, "model revision must be pinned"
    tokenizer = AutoTokenizer.from_pretrained(cfg.id, revision=cfg.revision)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.id, revision=cfg.revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "My order arrived damaged. What can you do?"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

    max_diff = _logits_cache_on_off(model, input_ids)
    memory_peaks["gemma4_e4b_max_abs_diff"] = max_diff
    assert max_diff < 0.1  # bf16 tolerance; garbage logits differ by orders of magnitude


@only_opd
def test_two_teacher_distillation_three_steps(memory_peaks: dict[str, Any], tmp_path: Path) -> None:
    """Synchronous DistillationTrainer: PEFT student, two teachers routed by `teacher_id`."""
    assert importlib.util.find_spec("unsloth") is None, "unsloth must not be in the opd image"
    pytest.importorskip("trl")
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DistillationConfig, DistillationTrainer

    tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL, revision=TINY_MODEL_REVISION)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def load() -> Any:
        return AutoModelForCausalLM.from_pretrained(
            TINY_MODEL, revision=TINY_MODEL_REVISION, dtype=torch.float32
        )

    # Voice teacher = base + a non-zero LoRA, the shape of the real SFT voice teacher.
    voice_lora = LoraConfig(r=8, target_modules="all-linear", init_lora_weights=False)
    voice = get_peft_model(load(), voice_lora)
    base = load()

    # Alternating rows, unshuffled, so every batch of two reaches both teachers.
    rows = [
        {
            "prompt": [{"role": "user", "content": f"Where is my order #{i}?"}],
            "teacher_id": "voice" if i % 2 == 0 else "base",
        }
        for i in range(12)
    ]
    args = DistillationConfig(
        output_dir=str(tmp_path / "opd"),
        max_steps=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        max_completion_length=16,
        beta=1.0,  # reverse KL
        temperature=1.0,
        shuffle_dataset=False,
        chat_template_kwargs={"enable_thinking": False},
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = DistillationTrainer(
        model=TINY_MODEL,
        teacher_model={"voice": voice, "base": base},
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        peft_config=LoraConfig(r=8, lora_alpha=16, target_modules="all-linear"),
    )
    trainer.train()

    history = trainer.state.log_history
    losses = [entry["loss"] for entry in history if "loss" in entry]
    keys = {key for entry in history for key in entry}
    memory_peaks["opd_steps"] = trainer.state.global_step
    memory_peaks["opd_losses"] = losses
    assert trainer.state.global_step == 3
    assert losses and all(math.isfinite(x) for x in losses)
    assert {"teacher/voice/jsd", "teacher/base/jsd"} <= keys, sorted(keys)


@only_sft
def test_unsloth_lora_sft_three_steps(memory_peaks: dict[str, Any], tmp_path: Path) -> None:
    """Unsloth FastLanguageModel + LoRA + TRL SFTTrainer (the sft-pinned trl), thinking off."""
    from importlib.metadata import version

    assert version("trl") == "1.15.0", "sft image must carry the unsloth-compatible trl"
    assert "unsloth" in sys.modules
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        TINY_MODEL,
        revision=TINY_MODEL_REVISION,
        max_seq_length=128,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        tokenizer.chat_template = (
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
        )

    # Thinking off: render with enable_thinking=False; a plain text column avoids template drift.
    rows = [
        [
            {"role": "user", "content": f"Where is my order #{i}?"},
            {"role": "assistant", "content": f"Order #{i} ships tomorrow. Anything else?"},
        ]
        for i in range(16)
    ]
    texts = [tokenizer.apply_chat_template(m, tokenize=False, enable_thinking=False) for m in rows]
    args = SFTConfig(
        output_dir=str(tmp_path / "sft"),
        max_steps=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=2e-4,
        max_length=128,
        dataset_text_field="text",
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        bf16=True,
        seed=42,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"text": texts}),
        processing_class=tokenizer,
    )
    trainer.train()

    losses = [e["loss"] for e in trainer.state.log_history if "loss" in e]
    memory_peaks["sft_steps"] = trainer.state.global_step
    memory_peaks["sft_losses"] = losses
    assert trainer.state.global_step == 3
    assert losses and all(math.isfinite(x) for x in losses)

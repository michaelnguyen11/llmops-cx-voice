"""Tiny OPSD smoke: the real ``swift rlhf`` GKD path of ``configs/swift/opsd-qwen35-4b.yaml`` on a
tiny Qwen3.5 (task 3.1). Runs INSIDE the swift image, with the checkout under test at
``/workspace``. Launched by ``tests/test_smoke_opsd.py`` (``uv run pytest -m smoke``); see
docs/runbooks/gb10-notes.md "Pre-probe gate".

What it runs: ``swift rlhf <work>/opsd-smoke.yaml``, a copy of ``configs/swift/opsd-qwen35-4b.yaml``
with that file's keys (rlhf_type gkd, LoRA, external_plugins, callbacks, log_completions, no
deepspeed, ...) and only sizes, paths and logging changed (:func:`smoke_config`): a tiny
Qwen3.5 (built here from a reduced copy of the pinned Qwen3.5-4B config, random weights, the
real tokenizer from the local HF cache, no download), 2 steps, short completions. Rows
(:data:`ROWS`) are shaped like v3d ``opsd/voice`` rows: a per-source system prompt, earlier
user/assistant turns on some, ``teacher_prompt`` from the real persona. ``--rows voice``: 5 voice
rows; ``--rows mixed``: 1 voice row and 1 ``opsd/base.jsonl``-style row (no ``teacher_prompt``),
batch 2, so every batch mixes them. The OPSD metrics callback runs with the KL probe on at every
step, with the small settings in :data:`PROBE_SETTINGS` (passed by ``CXV_OPSD_METRICS_SETTINGS``).

``--mode cpu``: ``use_vllm false`` (vLLM needs the GPU), ``use_cpu``, ``ddp_backend gloo`` and
``smoke_cpu_kernels.py`` added to the plugins. ``--mode gpu``: the config's colocate vLLM (at
utilization 0.1). ``--teacher fixed`` (task 3.1) uses ``opsd-qwen35-4b-fixed-teacher.yaml`` and does
what ``cxv train run`` does for it: a random tiny LoRA adapter (:func:`build_tiny_adapter`) is
both ``adapters`` (start) and ``teacher_adapters`` (frozen teacher), and ``teacher_model`` is the
tiny model dir, like ``model``. The adapter has non-zero B matrices (the teacher differs from
base) and targets the language-model linears. The smoke also fails if the swift log says ``using
disable_adapter() for fixed teacher`` or if ``smoke_teacher_check.py`` (a callback) finds no
separate teacher model, a trainable teacher parameter, or no LoRA in the teacher. Peak RSS of the
swift process is printed (``smoke: ... peak RSS``).
Exit 0 only if ms-swift finished both steps, logged the probe KL and the
completion metrics, and the step-0 probe KL (``kl_step0`` in ``cxv_probe.json``) is below
:data:`KL_STEP0_MAX`.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "swift" / "opsd-qwen35-4b.yaml"
CONFIG_FIXED = REPO / "configs" / "swift" / "opsd-qwen35-4b-fixed-teacher.yaml"
CPU_SHIM = "scripts/gb10/smoke_cpu_kernels.py"
TEACHER_CHECK = (
    "scripts/gb10/smoke_teacher_check.py"  # fixed teacher only: asserts a separate frozen teacher
)
DISABLE_ADAPTER_LOG = (
    "using disable_adapter() for fixed teacher"  # swift/arguments/rlhf_args.py:429
)
TOKENIZER_FILES = [
    "config.json",
    "chat_template.jinja",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "video_preprocessor_config.json",
    "vocab.json",
]
STEPS = 2
# Small KL probe for the smoke (every step, 2 prompts), passed to the metrics plugin through
# CXV_OPSD_METRICS_SETTINGS so nothing under configs/ is mounted over or edited (a queued run
# uses the worker's checkout as /workspace).
PROBE_SETTINGS = """\
kl_every: 1
len_flag_ratio: 0.6
len_flag_logs: 2
kl_at_start: true
probe_n: 2
probe_file: null
gen_batch: 2
seed: 1234
slop_phrases: resources/slop_phrases.txt
"""
PROBE_N = 2  # probe prompts; gen_batch 2 -> rope_deltas [2, 1] after generate, scoring batch 1
MAX_COMPLETION = 16
MAX_LENGTH = 512

KL_STEP0_MAX = 1e-4  # policy == reference at step 0: the probe KL must be ~0

# Voice rows shaped like v3d ``opsd/voice`` rows (cx_voice/data/format.py ``opsd_voice_rows``):
# the per-source system prompt (``student_system_for``), the history up to a customer turn
# (earlier agent turns stay), and ``teacher_prompt`` = the real persona + the last
# customer turn, no exemplars. (source, meta, turns as (role, text), the last one the user's.)
ROWS: list[tuple[str, dict[str, str] | None, list[tuple[str, str]]]] = [
    (
        "jira",
        {"tracker": "MongoDB"},
        [
            ("user", "mongod exits with code 14 after the upgrade to 4.2"),
            ("assistant", "Could you share the last lines of the mongod log?"),
            ("user", "It says WiredTiger.wt: Permission denied"),
        ],
    ),
    ("jira", {"tracker": "Jira"}, [("user", "Reindexing stops at 40% on Jira 8.5.")]),
    (
        "jira",
        {"tracker": "JFrog"},
        [
            ("user", "docker push to Artifactory returns 413"),
            ("assistant", "Is there a reverse proxy in front of it?"),
            ("user", "Yes, nginx with the default config"),
        ],
    ),
    ("jira", {"tracker": "Sonatype"}, [("user", "How do I move the Nexus blob store?")]),
    ("jira", {"tracker": "Jira"}, [("user", "LDAP users cannot log in to Confluence")]),
]


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict)
    return data


def build_tiny_model(out: Path, model_id: str, revision: str) -> None:
    """A random-weight Qwen3.5 with the real tokenizer: the 4B config with small sizes."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    src = Path(
        snapshot_download(
            model_id, revision=revision, allow_patterns=TOKENIZER_FILES, local_files_only=True
        )
    )
    cfg = json.loads((src / "config.json").read_text())
    text = cfg["text_config"]
    # Sizes kept to kernel-friendly values (head dims 64) so the same model runs in vLLM on the GPU.
    text.update(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],  # the 4B's 3:1 pattern
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        mtp_num_hidden_layers=0,
    )
    rotary_half = int(text["head_dim"] * text["rope_parameters"]["partial_rotary_factor"]) // 2
    text["rope_parameters"]["mrope_section"] = [3, 3, 2]
    assert sum(text["rope_parameters"]["mrope_section"]) == rotary_half
    cfg["vision_config"].update(
        depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128
    )
    out.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if name != "config.json" and (src / name).exists():
            shutil.copyfile(src / name, out / name)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(AutoConfig.from_pretrained(out))
    model.to(torch.bfloat16).save_pretrained(out)


def build_tiny_adapter(model: Path, out: Path) -> None:
    """A random LoRA adapter (rank 4) on the tiny model's language-model linears, the stand-in for
    R3b as ``adapters`` and ``teacher_adapters``. ``init_lora_weights=False`` gives non-zero B
    matrices, so the teacher differs from the base model (a ``disable_adapter()`` teacher, base
    Qwen, would then give other logits). Targets are the language-model linears only, as ms-swift's
    ``all-linear`` does for a multimodal model (``swift/utils/transformers_utils.py:208``); PEFT's
    own ``all-linear`` would also hit the vision tower."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration

    base = Qwen3_5ForConditionalGeneration.from_pretrained(model, torch_dtype=torch.bfloat16)
    targets = sorted(
        n
        for n, m in base.named_modules()
        if isinstance(m, torch.nn.Linear) and "language_model" in n and "visual" not in n
    )
    assert targets, "no language-model linears found"
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False)
    get_peft_model(base, cfg).save_pretrained(out)


def voice_rows() -> list[dict[str, Any]]:
    """The :data:`ROWS` as ``opsd/voice`` rows (system prompt, history, teacher_prompt)."""
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from cx_voice.common.prompts import PERSONA_PATH, load_prompt, student_system_for
    from cx_voice.train.privileged import build_teacher_prompt

    persona = load_prompt(PERSONA_PATH)
    out = []
    for i, (source, meta, turns) in enumerate(ROWS):
        msgs = [{"role": "system", "content": student_system_for(source, meta)}]
        msgs += [{"role": r, "content": t} for r, t in turns]
        out.append(
            {
                "id": f"smoke:{i}",
                "source": source,
                "license": "unknown",
                "messages": msgs,
                "teacher_prompt": build_teacher_prompt(msgs, persona),
                "teacher_id": "voice",
            }
        )
    return out


def write_rows(path: Path, mixed: bool) -> None:
    """``voice``: all voice rows. ``mixed``: one voice row (with history) and one
    ``opsd/base.jsonl``-style row (no system, no teacher view, spec 2.3); with batch size 2 every
    batch holds both, whatever the data seed."""
    rows = voice_rows()
    if mixed:
        base = {
            "id": "smoke:base",
            "source": "xlam",
            "license": "unknown",
            "messages": [{"role": "user", "content": "Thanks, that worked!"}],
            "teacher_id": "base",
        }
        rows = [rows[0], base]
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def smoke_config(
    cfg: dict[str, Any],
    mode: str,
    model: Path,
    data: Path,
    out: Path,
    adapter: Path | None = None,
) -> dict[str, Any]:
    """The OPSD config with only sizes, paths and logging changed (and vLLM off on the CPU)."""
    overrides: dict[str, Any] = {
        "model": str(model),
        "model_type": "qwen3_5",  # a local dir has no hub id: what `Qwen/Qwen3.5-4B` resolves to
        "template": "qwen3_5",
        "dataset": [str(data)],
        "output_dir": str(out),
        "add_version": False,
        "max_steps": STEPS,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "lora_rank": 4,
        "lora_alpha": 8,
        "max_length": MAX_LENGTH,
        "max_completion_length": MAX_COMPLETION,
        "vllm_max_model_len": MAX_LENGTH + MAX_COMPLETION,
        "logging_steps": 1,
        "save_steps": STEPS,
        "report_to": ["none"],  # no MLflow writes from a smoke
        "dataloader_num_workers": 0,
    }
    drop = {"model_revision", "teacher_model_revision"}  # a local dir: no revision
    out_cfg = {k: v for k, v in cfg.items() if k not in drop}
    out_cfg.update(overrides)
    if adapter is not None:  # fixed teacher: what `cxv train run` injects (spec 3.3)
        out_cfg["adapters"] = [str(adapter)]
        out_cfg["teacher_adapters"] = [str(adapter)]
        out_cfg["teacher_model"] = str(model)
        # ms-swift infers the teacher's model_type separately (pipelines/train/rlhf.py:72-74,
        # :136): a local dir is ambiguous (qwen3_5, ovis_ocr2, ...), so name it like the student's.
        out_cfg["teacher_model_type"] = overrides["model_type"]
        out_cfg["external_plugins"] = [*out_cfg["external_plugins"], TEACHER_CHECK]
        out_cfg["callbacks"] = [*out_cfg["callbacks"], "smoke_teacher_check"]
    if mode == "cpu":
        # vLLM needs the GPU; ms-swift refuses vllm_mode without use_vllm (rlhf_args.py:444-445).
        out_cfg = {k: v for k, v in out_cfg.items() if not k.startswith("vllm_")}
        out_cfg["use_vllm"] = False
        out_cfg["use_cpu"] = True  # HF TrainingArguments; bf16 without a GPU is refused otherwise
        # single_process_dist.py makes a one-rank process group; on CPU accelerate chose MPI here
        # (the NGC torch has it) and DDP's first broadcast failed (`IndexError: map::at`).
        out_cfg["ddp_backend"] = "gloo"
        out_cfg["external_plugins"] = [*out_cfg["external_plugins"], CPU_SHIM]
    else:
        out_cfg["vllm_gpu_memory_utilization"] = 0.1
    return out_cfg


def check(out: Path) -> list[str]:
    """Problems with the run's logs (empty list = pass)."""
    logs = [json.loads(line) for line in (out / "logging.jsonl").read_text().splitlines() if line]
    steps = [r for r in logs if "loss" in r or any(k.startswith("cxv/") for k in r)]
    problems = []
    if not any(r.get("global_step/max_steps", "").startswith(f"{STEPS}/") for r in logs):
        problems.append(f"no log line for step {STEPS}/{STEPS}")
    wanted = (
        "cxv/probe_kl",
        "cxv/probe_len_mean",
        "cxv/completion_n",
        "cxv/completion_len_mean",
        "cxv/completion_len_ratio",
    )
    for key in wanted:
        if not any(key in r for r in steps):
            problems.append(f"{key} never logged")
    probe = out / "cxv_probe.json"
    info = json.loads(probe.read_text()) if probe.is_file() else {}
    if info.get("probe_n") != PROBE_N:
        problems.append("cxv_probe.json missing or wrong probe_n")
    kl0 = info.get("kl_step0")
    if not isinstance(kl0, (int, float)) or isinstance(kl0, bool):
        problems.append(f"cxv_probe.json has no step-0 probe KL (kl_step0={kl0!r})")
    elif not abs(kl0) < KL_STEP0_MAX:  # NaN fails too; float noise may give -1e-9
        problems.append(f"step-0 probe KL {kl0!r}: |KL| must be < {KL_STEP0_MAX:g}")
    else:
        print(f"smoke: step-0 probe KL {kl0:.3g}", flush=True)
    return problems


def run_logged(argv: list[str], env: dict[str, str]) -> tuple[int, str]:
    """Run ``argv``, echo its output as it comes and return ``(exit code, the whole output)``."""
    proc = subprocess.Popen(
        argv, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    assert proc.stdout is not None
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return proc.wait(), "".join(lines)


def check_fixed_teacher(out: Path, log_text: str) -> list[str]:
    """Fixed teacher only: ms-swift did not fall back to ``disable_adapter()`` (base Qwen as the
    teacher) and the trainer held a separate, frozen, LoRA-carrying teacher
    (``smoke_teacher_check.py`` wrote ``cxv_teacher_check.json``)."""
    problems = []
    if DISABLE_ADAPTER_LOG in log_text:
        problems.append(f"swift log has {DISABLE_ADAPTER_LOG!r}: the teacher is base Qwen")
    marker = out / "cxv_teacher_check.json"
    if not marker.is_file():
        return [*problems, "cxv_teacher_check.json missing: the teacher check never ran"]
    info = json.loads(marker.read_text())
    problems += [f"teacher check: {p}" for p in info.get("problems", [])]
    if not info.get("problems"):
        print(f"smoke: separate frozen teacher confirmed {info}", flush=True)
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument(
        "--rows",
        choices=["voice", "mixed"],
        default="mixed",
        help="voice: 5 voice rows; mixed: 1 voice row + 1 opsd/base.jsonl-style row (batch 2)",
    )
    ap.add_argument(
        "--teacher",
        choices=["dynamic", "fixed"],
        default="dynamic",
        help="dynamic: the plain config; fixed: the fixed-teacher config + teacher_adapters",
    )
    a = ap.parse_args()
    fixed = a.teacher == "fixed"
    cfg = _load_yaml(CONFIG_FIXED if fixed else CONFIG)
    work = a.work
    model, data, out = work / "tiny-qwen35", work / "rows.jsonl", work / "out"
    for d in (model, out):
        shutil.rmtree(d, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    build_tiny_model(model, cfg["model"], cfg["model_revision"])
    adapter = work / "tiny-adapter"
    if fixed:
        shutil.rmtree(adapter, ignore_errors=True)
        build_tiny_adapter(model, adapter)
    write_rows(data, mixed=a.rows == "mixed")
    import yaml

    smoke_yaml = work / "opsd-smoke.yaml"
    smoke_yaml.write_text(
        yaml.safe_dump(smoke_config(cfg, a.mode, model, data, out, adapter if fixed else None))
    )
    argv = ["swift", "rlhf", str(smoke_yaml)]
    settings = work / "opsd-metrics.yaml"
    settings.write_text(PROBE_SETTINGS)
    env = dict(os.environ)
    env["CXV_OPSD_METRICS_SETTINGS"] = str(settings)
    if a.mode == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    print("smoke:", " ".join(argv), flush=True)
    start = time.monotonic()
    rc, log_text = run_logged(argv, env)
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
    print(f"smoke: swift rlhf exit {rc} in {time.monotonic() - start:.0f}s, "
          f"peak RSS {peak_gb:.2f} GiB", flush=True)  # fmt: skip
    if rc != 0:
        return rc
    problems = check(out)
    if fixed:
        problems += check_fixed_teacher(out, log_text)
    for p in problems:
        print("smoke: FAIL", p, flush=True)
    if not problems:
        print("smoke: PASS", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

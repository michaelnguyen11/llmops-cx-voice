"""ms-swift external plugin for the fixed-teacher OPSD smoke only (``smoke_opsd_tiny.py --teacher
fixed``, task 3.1). Never in a training config.

A ``smoke_teacher_check`` callback (looked up in ``swift.callbacks.callbacks_map`` like
``plugins/cxv_opsd_metrics.py``) checks at train start that the trainer holds a SEPARATE teacher
(``trainer.teacher_model`` is not None, which ms-swift only sets when it loaded
``teacher_adapters``: ``swift/arguments/rlhf_args.py:403-434``), that none of its parameters is
trainable (``swift/pipelines/train/rlhf.py:111``), that it carries a LoRA adapter, and that it is
not the student. It raises on any failure and writes ``<output_dir>/cxv_teacher_check.json`` for
the smoke to read.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

CALLBACK_NAME = "smoke_teacher_check"


def check_teacher(student: Any, teacher: Any) -> dict[str, Any]:
    """Facts about the teacher; ``problems`` is empty when it is a separate frozen LoRA model."""
    if teacher is None:
        return {
            "problems": ["trainer.teacher_model is None (self-distillation or disable_adapter)"]
        }
    problems: list[str] = []
    if teacher is student:
        problems.append("the teacher is the student module")
    trainable = [n for n, p in teacher.named_parameters() if p.requires_grad]
    if trainable:
        problems.append(f"{len(trainable)} teacher parameters require grad, e.g. {trainable[0]}")
    lora = [n for n, _ in teacher.named_parameters() if "lora_" in n]
    if not lora:
        problems.append("the teacher has no LoRA parameters (teacher_adapters not loaded)")
    return {
        "problems": problems,
        "teacher_trainable": len(trainable),
        "teacher_lora_params": len(lora),
        "teacher_training_mode": bool(teacher.training),
    }


def _build() -> None:
    from swift.callbacks import callbacks_map
    from swift.callbacks.base import TrainerCallback

    class TeacherCheckCallback(TrainerCallback):  # type: ignore[misc,valid-type]
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            acc = self.trainer.accelerator
            student = acc.unwrap_model(self.trainer.model)
            teacher = getattr(self.trainer, "teacher_model", None)
            if teacher is not None:
                teacher = acc.unwrap_model(teacher)
            info = check_teacher(student, teacher)
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "cxv_teacher_check.json").write_text(json.dumps(info))
            if info["problems"]:
                raise AssertionError("fixed-teacher check: " + "; ".join(info["problems"]))

    callbacks_map[CALLBACK_NAME] = TeacherCheckCallback


with contextlib.suppress(ImportError):  # host: the helper above only
    _build()

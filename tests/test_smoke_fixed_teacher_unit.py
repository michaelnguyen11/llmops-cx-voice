"""Host-side checks of the fixed-teacher smoke helpers (task 3.1); the smoke runs in the image."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    path = REPO / "scripts" / "gb10" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


smoke = _load("smoke_opsd_tiny")
check = _load("smoke_teacher_check")


class _P:
    def __init__(self, grad: bool) -> None:
        self.requires_grad = grad


class _Teacher:
    training = False

    def __init__(self, params: dict[str, bool]) -> None:
        self._p = {n: _P(g) for n, g in params.items()}

    def named_parameters(self) -> Any:
        return self._p.items()


def test_teacher_check_accepts_a_frozen_lora_teacher() -> None:
    t = _Teacher({"a.lora_A.weight": False, "a.base_layer.weight": False})
    assert check.check_teacher(object(), t)["problems"] == []


def test_teacher_check_refuses_missing_trainable_or_lora_free_teachers() -> None:
    assert check.check_teacher(object(), None)["problems"]
    assert check.check_teacher(object(), _Teacher({"a.lora_A.weight": True}))["problems"]
    assert check.check_teacher(object(), _Teacher({"a.weight": False}))["problems"]
    same = _Teacher({"a.lora_A.weight": False})
    assert check.check_teacher(same, same)["problems"]


def test_fixed_smoke_config_carries_the_teacher_and_the_check(tmp_path: Path) -> None:
    cfg = yaml.safe_load(smoke.CONFIG_FIXED.read_text())
    m, d, o, a = (tmp_path / n for n in "mdoa")
    for mode in ("cpu", "gpu"):
        out = smoke.smoke_config(cfg, mode, m, d, o, a)
        assert out["teacher_adapters"] == out["adapters"] == [str(a)]
        assert out["teacher_model"] == out["model"] == str(m)
        # a local dir: ms-swift cannot infer the teacher's model_type (failed on the GB10 smoke)
        assert out["teacher_model_type"] == out["model_type"] == "qwen3_5"
        assert "teacher_model_revision" not in out and "model_revision" not in out
        assert smoke.TEACHER_CHECK in out["external_plugins"]
        assert "smoke_teacher_check" in out["callbacks"]
    plain = smoke.smoke_config(yaml.safe_load(smoke.CONFIG.read_text()), "cpu", m, d, o)
    assert "teacher_adapters" not in plain and "teacher_model" not in plain
    assert "teacher_model_type" not in plain


def test_disable_adapter_log_fails_the_fixed_smoke(tmp_path: Path) -> None:
    (tmp_path / "cxv_teacher_check.json").write_text('{"problems": []}')
    assert smoke.check_fixed_teacher(tmp_path, "all good") == []
    bad = smoke.check_fixed_teacher(tmp_path, f"INFO {smoke.DISABLE_ADAPTER_LOG} (no extra model)")
    assert bad and "base Qwen" in bad[0]
    assert smoke.check_fixed_teacher(tmp_path / "nope", "x")  # the check never ran

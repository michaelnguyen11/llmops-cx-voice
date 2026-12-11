"""scripts/gb10/kernel_parity.py: the host-importable parts (torch is only imported in-image)."""

from __future__ import annotations

import functools
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gb10" / "kernel_parity.py"


@pytest.fixture(scope="module")
def kp() -> ModuleType:
    spec = importlib.util.spec_from_file_location("kernel_parity", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_heavy_imports_at_module_level(kp: ModuleType) -> None:
    assert "torch" not in vars(kp) and "transformers" not in vars(kp)


def _wrap_like_transformers(torch_fn, implementation):  # type: ignore[no-untyped-def]
    """Mirror hub_kernels.use_kernel_func_from_hub_with_fallback: a closure over the impl."""

    @functools.wraps(torch_fn)
    def wrapped(*a, **k):  # type: ignore[no-untyped-def]
        return implementation(*a, **k)

    return wrapped


def test_impl_modules_sees_the_resolved_package(kp: ModuleType) -> None:
    def torch_fn() -> None: ...

    fake = ModuleType("fla.ops.gated_delta_rule")
    exec("def chunk(): pass", fake.__dict__)
    fake.chunk.__module__ = "fla.ops.gated_delta_rule"
    fast = _wrap_like_transformers(torch_fn, fake.chunk)
    slow = _wrap_like_transformers(torch_fn, torch_fn)
    assert "fla.ops.gated_delta_rule" in kp._impl_modules(fast)
    assert not any(m.split(".")[0] == "fla" for m in kp._impl_modules(slow))


def test_emit_prints_one_parsable_line(kp: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    kp.emit("ops", conv_rel=0.001)
    line = capsys.readouterr().out.strip()
    assert line.startswith("PARITY ")
    assert json.loads(line[len("PARITY ") :]) == {"check": "ops", "conv_rel": 0.001}


def test_rows_needs_out(kp: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kp, "fast_path_state", lambda: {})
    with pytest.raises(SystemExit):
        kp.main(["--rows", "x.jsonl"])

"""gradcheck of the GB10 Conv3d autograd Function (CPU, float64). Skips without torch."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "gb10_conv3d_no_cudnn.py"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("gb10_conv3d_no_cudnn", PLUGIN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("stride", "padding", "dilation", "groups"),
    [(1, 0, 1, 1), (2, 1, 1, 1), (1, 1, 2, 1), (1, 1, 1, 2), (2, (1, 0, 1), (1, 2, 1), 2)],
)
def test_function_gradcheck(stride: Any, padding: Any, dilation: Any, groups: int) -> None:
    fn = _load()._Conv3dNoCudnn
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 2 * groups, 5, 6, 5, dtype=torch.float64, generator=g, requires_grad=True)
    w = torch.randn(2 * groups, 2, 2, 2, 2, dtype=torch.float64, generator=g, requires_grad=True)
    b = torch.randn(2 * groups, dtype=torch.float64, generator=g, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda *a: fn.apply(*a, stride, padding, dilation, groups), (x, w, b)
    )


def test_cpu_and_string_padding_use_original_forward() -> None:
    _load()
    conv = torch.nn.Conv3d(2, 2, 2, padding="same")
    assert conv(torch.randn(1, 2, 4, 4, 4)).shape == (1, 2, 4, 4, 4)

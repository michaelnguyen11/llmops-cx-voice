"""ms-swift external plugin (``external_plugins: [plugins/gb10_conv3d_no_cudnn.py]``).

GB10 gap (docs/runbooks/gb10-notes.md): the cuDNN in the pinned NGC vLLM 26.09 image (9.26)
has no Conv3d engine for sm_121 in bf16/fp16 forward, nor in backward for any dtype
("GET was unable to find an engine"). Qwen3.5/Qwen4 vision patch embeds are Conv3d, and ms-swift
runs a dummy image through the vision tower on text-only batches
(swift/template/base.py:2591-2596), so text SFT/OPSD fails at step 1.

Fix: Conv3d on CUDA runs forward and backward with cuDNN disabled (PyTorch's native kernels),
through a small autograd Function, because autograd runs the backward later, outside any
``cudnn.flags`` block in forward. Every other op keeps cuDNN. ms-swift imports this file in the
main process and in dataloader workers (swift/utils/utils.py:426,477). Remove it once the NGC
cuDNN supports Conv3d on sm_121. Runs only inside the swift image; host code never imports it.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

_original_forward = nn.Conv3d.forward


class _Conv3dNoCudnn(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        stride: Any,
        padding: Any,
        dilation: Any,
        groups: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.conf = (stride, padding, dilation, groups)
        with torch.backends.cudnn.flags(enabled=False):
            return torch.nn.functional.conv3d(x, weight, bias, stride, padding, dilation, groups)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        x, weight = ctx.saved_tensors
        stride, padding, dilation, groups = ctx.conf
        gx = gw = gb = None
        with torch.backends.cudnn.flags(enabled=False):
            if ctx.needs_input_grad[0]:
                gx = torch.nn.grad.conv3d_input(
                    x.shape, weight, grad, stride, padding, dilation, groups
                )
            if ctx.needs_input_grad[1]:
                gw = torch.nn.grad.conv3d_weight(
                    x, weight.shape, grad, stride, padding, dilation, groups
                )
        if ctx.has_bias and ctx.needs_input_grad[2]:
            gb = grad.sum(dim=(0, 2, 3, 4))
        return gx, gw, gb, None, None, None, None


def _forward_no_cudnn(self: nn.Conv3d, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
    if (
        not input.is_cuda
        or self.padding_mode != "zeros"
        or isinstance(self.padding, str)
        or input.dim() != 5
    ):
        return _original_forward(self, input)
    return _Conv3dNoCudnn.apply(
        input, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
    )


if not getattr(nn.Conv3d.forward, "_cxv_no_cudnn", False):
    _forward_no_cudnn._cxv_no_cudnn = True  # type: ignore[attr-defined]
    nn.Conv3d.forward = _forward_no_cudnn  # type: ignore[method-assign]

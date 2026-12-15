"""ms-swift external plugin for the CPU run of the tiny OPSD smoke only (``smoke_opsd_tiny.py``).

The swift image ships ``causal_conv1d`` and ``fla`` (CUDA/Triton kernels). transformers picks them
for Qwen3.5's linear-attention layers when they import (``use_kernel_func_from_hub_with_fallback``
in ``transformers/integrations/hub_kernels.py``, applied at ``modeling_qwen3_5.py:199-330``), and
they fail on CPU tensors (``Expected x.is_cuda() to be true``). Blocking the imports makes
transformers use its torch-only paths. The choice is made when ``modeling_qwen3_5`` is imported;
ms-swift imports external plugins in argument post-init
(``swift/arguments/base_args/base_args.py:182,235``), before it loads the model. Never in a
training config, never on the GPU.
"""

from __future__ import annotations

import sys

for _name in ("causal_conv1d", "fla"):
    if sys.modules.get(_name) is not None:
        raise RuntimeError(f"{_name} was imported before the CPU shim; the smoke would use it")
    sys.modules[_name] = None  # type: ignore[assignment]  # `import x` now raises ImportError

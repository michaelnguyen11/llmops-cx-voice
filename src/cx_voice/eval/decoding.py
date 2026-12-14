"""``swift infer`` decoding for ``cxv train generate``, ``cxv eval select`` and the drift check.

Greedy is the default: temperature 0, with vLLM's own top_p / top_k / repetition penalty (Qwen3.5
ships no ``generation_config.json``, so ms-swift's ``None`` defaults fall through to vLLM's;
``swift/pipelines/infer/infer.py`` at 93e0f54). Sampling (temperature > 0) needs a fixed ``seed``:
ms-swift ``--seed``, which sets the vLLM **engine** seed (``infer.py:68-77``); no per-request seed
is sent. A rerun with the same image, model, adapter, input order and engine settings is therefore
best-effort reproducible, not guaranteed (batching and kernels can change the draw).

Host code: no swift or vllm imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Decoding:
    """Greedy (the default) or sampled decoding. ``top_p`` and ``seed`` apply only to sampling."""

    temperature: float = 0.0
    top_p: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.temperature) and self.temperature >= 0):
            raise ValueError("temperature must be a finite number >= 0")
        if self.top_p is not None and not 0 < self.top_p <= 1:  # NaN fails this too
            raise ValueError("top_p must be in (0, 1]")
        if self.seed is not None and self.seed < 0:
            raise ValueError("seed must be >= 0")
        if self.temperature == 0 and (self.top_p is not None or self.seed is not None):
            # greedy ignores both, yet a tag would make it a new comparison (replies, GPU job,
            # judge-call ceiling) that is greedy all the same
            raise ValueError("top_p and seed apply only to sampling (temperature > 0)")
        if self.temperature > 0 and self.seed is None:
            raise ValueError("sampling (temperature > 0) needs a fixed seed")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0

    @property
    def tag(self) -> str:
        """``""`` for greedy, else e.g. ``t0.7-p0.9-s42``: names the replies and the comparison."""
        if self.greedy:
            return ""
        parts = [f"t{self.temperature:g}"]
        if self.top_p is not None:
            parts.append(f"p{self.top_p:g}")
        parts.append(f"s{self.seed}")
        return "-".join(parts)

    def as_dict(self) -> dict[str, float | int | None]:
        return {"temperature": self.temperature, "top_p": self.top_p, "seed": self.seed}


GREEDY: Decoding = Decoding()

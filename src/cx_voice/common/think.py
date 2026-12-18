"""The empty non-thinking prefix ms-swift echoes (task 5.3f; moved from ``train.generate``).

ms-swift 93e0f54 (Qwen3/3.5 templates, swift/template/templates/qwen.py:766): with thinking off
the template appends this prefix to the inference prompt (swift/template/base.py:1623-1625) and
`decode_generate_ids` prepends it again to the returned text (base.py:865-867). The model never
generated it, so it is not part of the reply. Light module (standard library only) so the serving
filter and eval can share it without importing the training code.
"""

from __future__ import annotations

from typing import Final

NON_THINKING_PREFIX: Final = "<think>\n\n</think>\n\n"


def strip_non_thinking_prefix(response: str) -> str:
    """The reply without ms-swift's echoed non-thinking prefix (exact match only)."""
    return response.removeprefix(NON_THINKING_PREFIX)


def has_think_tag(text: str) -> bool:
    """True when ``text`` holds a ``<think>`` or ``</think>`` tag (any case)."""
    low = text.lower()
    return "<think>" in low or "</think>" in low


__all__ = ["NON_THINKING_PREFIX", "has_think_tag", "strip_non_thinking_prefix"]

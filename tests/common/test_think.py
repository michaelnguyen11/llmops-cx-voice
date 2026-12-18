"""The shared non-thinking prefix helper (task 5.3f)."""

from __future__ import annotations

from cx_voice.common.think import NON_THINKING_PREFIX, has_think_tag, strip_non_thinking_prefix
from cx_voice.train import generate


def test_strip_exact_prefix_only() -> None:
    assert strip_non_thinking_prefix(NON_THINKING_PREFIX + "ok") == "ok"
    assert strip_non_thinking_prefix("<think>\nhmm</think>\n\nok") == "<think>\nhmm</think>\n\nok"
    assert strip_non_thinking_prefix(" " + NON_THINKING_PREFIX + "ok").endswith("ok")
    assert strip_non_thinking_prefix(NON_THINKING_PREFIX * 2) == NON_THINKING_PREFIX


def test_has_think_tag() -> None:
    assert has_think_tag("a </think> b") and has_think_tag("<THINK>")
    assert not has_think_tag("I think so")


def test_generate_reexports_the_same_helper() -> None:
    assert generate.NON_THINKING_PREFIX == NON_THINKING_PREFIX
    assert generate.strip_non_thinking_prefix is strip_non_thinking_prefix

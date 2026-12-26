"""Reply text checks shared by L1 (spec 5) and the OPSD training metrics (roadmap step 1).

Standard library only: ``plugins/cxv_opsd_metrics.py`` imports this module inside the swift
image (it puts ``<repo>/src`` on ``sys.path``), so training, L1 and the OPSD report count
markdown and slop the same way. Keep it free of third-party imports
(``tests/eval/test_reply_checks.py`` checks this).

- **Markdown** (spec 5, L1 "Markdown rate": bullets, headers or bold): a line that starts with a
  bullet (``-``, ``*``, ``+``, ``•``) or a numbered item (``1.`` / ``1)``) followed by text, a
  header line (``#`` to ``######`` then a space), or bold (``**x**`` / ``__x__`` on one line).
- **Slop** (spec 5, L1 "Slop-phrase rate"): one case-insensitive regex per line of
  ``resources/slop_phrases.txt``; blank lines and lines starting with ``#`` are skipped.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

SLOP_PHRASES_PATH = Path(__file__).resolve().parents[3] / "resources" / "slop_phrases.txt"

_BULLET = re.compile(r"^[ \t]*(?:[-*+•]|\d{1,3}[.)])[ \t]+\S", re.MULTILINE)
_HEADER = re.compile(r"^[ \t]*#{1,6}[ \t]+\S", re.MULTILINE)
_BOLD = re.compile(r"\*\*[^*\n]*[^*\s][^*\n]*\*\*|__[^_\n]*[^_\s][^_\n]*__")


def has_markdown(text: str) -> bool:
    """True when the reply holds a bullet or numbered line, a header line or bold text."""
    return bool(_BULLET.search(text) or _HEADER.search(text) or _BOLD.search(text))


def load_slop_patterns(path: Path = SLOP_PHRASES_PATH) -> tuple[re.Pattern[str], ...]:
    """Compiled slop regexes, one per non-comment line. An empty list is an error."""
    patterns = tuple(
        re.compile(line, re.IGNORECASE)
        for raw in path.read_text(encoding="utf-8").splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    )
    if not patterns:
        raise ValueError(f"{path} holds no slop patterns")
    return patterns


def slop_matches(text: str, patterns: Sequence[re.Pattern[str]]) -> int:
    """Number of slop matches in the reply (all patterns, non-overlapping per pattern)."""
    return sum(len(p.findall(text)) for p in patterns)


def is_stuck(text: str) -> bool:
    """The reply ends in a loop: its last 60 characters occur at least three times in it."""
    text = text.rstrip()
    return len(text) > 180 and text.count(text[-60:]) >= 3


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default method), ``q`` in [0, 100]."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100], got {q}")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


@dataclass(frozen=True)
class ReplyStats:
    """Aggregates over a set of replies. Lengths are in tokens of the caller's tokenizer."""

    n: int
    len_mean: float
    len_p50: float
    len_p90: float
    truncated_share: float
    markdown_share: float
    slop_share: float
    slop_per_100: float

    def as_metrics(self, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}n": float(self.n),
            f"{prefix}len_mean": self.len_mean,
            f"{prefix}len_p50": self.len_p50,
            f"{prefix}len_p90": self.len_p90,
            f"{prefix}truncated_share": self.truncated_share,
            f"{prefix}markdown_share": self.markdown_share,
            f"{prefix}slop_share": self.slop_share,
            f"{prefix}slop_per_100": self.slop_per_100,
        }


def reply_stats(
    replies: Iterable[tuple[str, int]],
    patterns: Sequence[re.Pattern[str]],
    max_len: int | None = None,
) -> ReplyStats | None:
    """Stats over ``(text, token_length)`` pairs; ``None`` for no replies.

    ``truncated_share`` is the share with ``token_length >= max_len`` (0 when ``max_len`` is
    None): a reply that hit ``max_completion_length`` was cut, not finished.
    """
    items = list(replies)
    if not items:
        return None
    n = len(items)
    lengths = [float(k) for _, k in items]
    slop = [slop_matches(t, patterns) for t, _ in items]
    return ReplyStats(
        n=n,
        len_mean=sum(lengths) / n,
        len_p50=percentile(lengths, 50),
        len_p90=percentile(lengths, 90),
        truncated_share=(sum(k >= max_len for _, k in items) / n) if max_len else 0.0,
        markdown_share=sum(has_markdown(t) for t, _ in items) / n,
        slop_share=sum(s > 0 for s in slop) / n,
        slop_per_100=100 * sum(slop) / n,
    )


__all__ = [
    "SLOP_PHRASES_PATH",
    "ReplyStats",
    "has_markdown",
    "is_stuck",
    "load_slop_patterns",
    "percentile",
    "reply_stats",
    "slop_matches",
]

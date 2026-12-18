"""Metrics from the real calls of a ``claude_cli`` run (task 1.5 tracking).

``CallStats`` (``common/judge_cli.py``) counts every real ``claude`` call once: batch calls,
fallback and retry calls, failed ones too. The per-item verdict records only hold shares, so
call counts, latency and tokens in MLflow come from here. Host code only; no MLflow import.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cx_voice.common.judge_cli import CallStats


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile; 0.0 for no values."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else 0.0


def call_stats_of(judge: Any) -> CallStats | None:
    """The judge's real-call stats, or ``None`` when it has no call counter (``Judge``, stubs)."""
    fn = getattr(judge, "call_stats", None)
    stats = fn() if callable(fn) else None
    return stats if isinstance(stats, CallStats) else None


def input_tokens(stats: CallStats) -> int:
    u = stats.usage
    return u.input_tokens + u.cache_read_tokens + u.cache_creation_tokens


def stats_metrics(prefix: str, stats: CallStats, items: int | None = None) -> dict[str, float]:
    """``<prefix>.calls``, latency p50/p95, per-call token percentiles, fallbacks and retries.

    ``items``: items the calls were made for (the denominator of ``fallback_rate``); omit when
    unknown.
    """
    out: dict[str, float] = {
        f"{prefix}.calls": float(stats.calls),
        f"{prefix}.latency_p50_s": percentile(stats.latencies_s, 0.5),
        f"{prefix}.latency_p95_s": percentile(stats.latencies_s, 0.95),
        f"{prefix}.fallback_items": float(stats.fallback_items),
        f"{prefix}.retries": float(stats.retries),
        f"{prefix}.refused_items": float(stats.refused_items),
    }
    if stats.call_tokens:
        tokens = [float(t) for t in stats.call_tokens]
        out[f"{prefix}.tokens_per_call_p50"] = percentile(tokens, 0.5)
        out[f"{prefix}.tokens_per_call_p95"] = percentile(tokens, 0.95)
    if items is not None:
        out[f"{prefix}.fallback_rate"] = stats.fallback_items / items if items else 0.0
    return out

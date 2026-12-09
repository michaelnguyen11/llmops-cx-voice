"""Judge call observer: aggregate stats for every call, MLflow traces for a sample (task 1.7).

The judges (``Judge``, ``ClaudeCliJudge``) call :func:`observe` once per real call (never for a
verdict read from the resumable store). The observer keeps counters and latencies for the build
run's metrics, and for a deterministic sample of ``custom_id`` values (``CXV_TRACE_SAMPLE``) it
emits one MLflow trace through a :class:`TraceSink`.

A trace holds only what the judge was sent after redaction (``item.user_text``), the model, the
backend, the rubric sha, the parsed scores or the unscored reason, latency, token counts and
attempts. Never the system prompt, raw text, environment values or credentials.

Tracing is best effort: the first sink error logs one warning and turns tracing off; scoring
never fails because of it. All methods are safe to call from the judge's worker threads.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from cx_voice.common.judge import JudgeItem, Verdict

log = logging.getLogger(__name__)

TRACE_NAME = "judge.score_turn"
_SAMPLE_BUCKETS = 10_000


class TraceSink(Protocol):
    def emit(
        self,
        name: str,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        attributes: Mapping[str, Any],
        tags: Mapping[str, str],
        start_ns: int,
        end_ns: int,
        ok: bool,
    ) -> None: ...


class MlflowTraceSink:
    """Writes each call as a one-span trace in ``experiment_id``, linked to ``run_id``.

    Uses ``MlflowClient.start_trace`` / ``end_trace`` (no thread-local context), so it is safe
    in worker threads. Export is asynchronous: call ``mlflow.flush_trace_async_logging()`` at
    the end of the run. The global tracking URI must point at the server (the build recorder
    sets it) and credentials must be in the process env while the build runs.
    """

    def __init__(self, experiment_id: str, run_id: str | None) -> None:
        from mlflow import MlflowClient

        self._client = MlflowClient()
        self._experiment_id = experiment_id
        self._run_id = run_id

    def emit(
        self,
        name: str,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        attributes: Mapping[str, Any],
        tags: Mapping[str, str],
        start_ns: int,
        end_ns: int,
        ok: bool,
    ) -> None:
        span = self._client.start_trace(
            name,
            span_type="LLM",
            inputs=dict(inputs),
            attributes=dict(attributes),
            tags=dict(tags),
            experiment_id=self._experiment_id,
            start_time_ns=start_ns,
            run_id=self._run_id,
        )
        self._client.end_trace(
            span.trace_id,
            outputs=dict(outputs),
            status="OK" if ok else "ERROR",
            end_time_ns=end_ns,
        )


def sampled(custom_id: str, fraction: float) -> bool:
    """Deterministic: the same ``custom_id`` is always (not) sampled for a given fraction."""
    if fraction >= 1.0:
        return True
    if fraction <= 0.0:
        return False
    digest = hashlib.sha256(custom_id.encode()).digest()
    return int.from_bytes(digest[:4], "big") % _SAMPLE_BUCKETS < fraction * _SAMPLE_BUCKETS


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


@dataclass
class JudgeObserver:
    """Stats for every judge call plus sampled traces. One per build."""

    model: str
    backend: str
    rubric_sha: str
    sample: float = 0.0
    sink: TraceSink | None = None
    calls: int = 0
    traces: int = 0
    retried: int = 0
    thinking_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latencies_s: list[float] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _warned: bool = False

    def record(
        self,
        item: JudgeItem,
        verdict: Verdict,
        *,
        start_ns: int,
        end_ns: int | None = None,
        attempts: int = 1,
        timed: bool = True,
    ) -> None:
        """Count one call and trace it if sampled. Never raises."""
        end = end_ns if end_ns is not None else time.time_ns()
        latency = (end - start_ns) / 1e9
        u = verdict.usage
        with self._lock:
            self.calls += 1
            self.retried += int(attempts > 1)
            self.thinking_tokens += verdict.thinking_tokens
            self.input_tokens += u.input_tokens + u.cache_read_tokens + u.cache_creation_tokens
            self.output_tokens += u.output_tokens
            if timed:
                self.latencies_s.append(latency)
            sink = self.sink
        if sink is None or not sampled(item.custom_id, self.sample):
            return
        try:
            self._emit(sink, item, verdict, start_ns, end, latency if timed else None, attempts)
        except Exception as exc:  # tracing must never fail scoring
            self._disable(type(exc).__name__)

    def _emit(
        self,
        sink: TraceSink,
        item: JudgeItem,
        verdict: Verdict,
        start_ns: int,
        end_ns: int,
        latency: float | None,
        attempts: int,
    ) -> None:
        u = verdict.usage
        attributes: dict[str, Any] = {
            "attempts": attempts,
            "input_tokens": u.input_tokens + u.cache_read_tokens + u.cache_creation_tokens,
            "output_tokens": u.output_tokens,
            "thinking_tokens": verdict.thinking_tokens,
        }
        if latency is not None:
            attributes["latency_s"] = round(latency, 3)
        outputs: dict[str, Any] = (
            dict(verdict.payload)
            if verdict.payload is not None
            else {"unscored_reason": verdict.reason or "unknown"}
        )
        sink.emit(
            TRACE_NAME,
            inputs={
                "custom_id": item.custom_id,
                "content_sha": item.content_sha,
                "text": item.user_text,
                "rubric_sha": self.rubric_sha,
                "model": self.model,
                "backend": verdict.backend,
            },
            outputs=outputs,
            attributes=attributes,
            tags={"cxv.backend": verdict.backend, "cxv.scored": str(verdict.scored).lower()},
            start_ns=start_ns,
            end_ns=end_ns,
            ok=verdict.scored,
        )
        with self._lock:
            self.traces += 1

    def disable(self, error: str = "disabled") -> None:
        """Stop tracing (stats continue); one warning in total."""
        self._disable(error)

    def _disable(self, error: str) -> None:
        with self._lock:
            first = not self._warned
            self._warned = True
            self.sink = None
        if first:
            log.warning(
                "judge tracing disabled after an MLflow error (%s); scoring continues", error
            )

    def metrics(self) -> dict[str, float]:
        """Aggregates for the build run (``judge.*``)."""
        with self._lock:
            out: dict[str, float] = {
                "judge.calls": float(self.calls),
                "judge.retried_calls": float(self.retried),
                "judge.thinking_tokens": float(self.thinking_tokens),
                "judge.input_tokens": float(self.input_tokens),
                "judge.output_tokens": float(self.output_tokens),
                "judge.traces": float(self.traces),
            }
            if self.latencies_s:
                out["judge.latency_p50_s"] = _percentile(self.latencies_s, 0.50)
                out["judge.latency_p95_s"] = _percentile(self.latencies_s, 0.95)
        return out

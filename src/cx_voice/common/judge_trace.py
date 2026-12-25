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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from cx_voice.common.env import context_tags
from cx_voice.common.judge import JudgeItem, Usage, Verdict
from cx_voice.common.judge_cli import CallStats
from cx_voice.common.judge_stats import input_tokens, percentile, stats_metrics

log = logging.getLogger(__name__)

TRACE_NAME = "judge.score_turn"
BATCH_TRACE_NAME = "judge.score_batch"
_SAMPLE_BUCKETS = 10_000
LOOKUP_PAGE = 100
LOOKUP_DELAYS_S = (0.0, 1.0, 2.0, 4.0)
"""Waits before each look-up of traces on the server: at most four look-ups, 7 s of waiting."""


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
    ) -> str | None:
        """The trace id, when the sink has one."""
        ...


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
    ) -> str:
        span = self._client.start_trace(
            name,
            span_type="LLM",
            inputs=dict(inputs),
            attributes=dict(attributes),
            tags={**context_tags(), **tags},  # cxv.session / task / pr, as on the run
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
        return span.trace_id

    def on_server(self, trace_ids: Mapping[str, str]) -> set[str]:
        """The ``custom_id`` s whose trace (``{custom_id: trace id}``) the server has.

        The export is asynchronous and its errors are only logged by MLflow
        (``mlflow/tracing/export/mlflow_v3.py`` ``_log_trace``, 3.18.0), so an emitted trace proves
        nothing. This flushes the queue (``mlflow/tracking/fluent.py``
        ``flush_trace_async_logging``) and reads the run's traces back page by page
        (``mlflow/tracking/client.py`` ``MlflowClient.search_traces``: ``run_id`` with
        ``locations``, next page in ``.token``). A trace counts when it is finished and its span
        holds the ``custom_id``. Missing traces are looked up again after each of
        :data:`LOOKUP_DELAYS_S`. Never raises: what a server error hides is not found, and the
        pages read before the error still count.
        """
        import mlflow

        found: set[str] = set()
        for delay in LOOKUP_DELAYS_S:
            if len(found) == len(trace_ids):
                break
            time.sleep(delay)
            try:
                mlflow.flush_trace_async_logging()
                self._lookup(trace_ids, found)
            except Exception as exc:
                log.warning("trace lookup failed (%s)", type(exc).__name__)
        return found

    def _lookup(self, trace_ids: Mapping[str, str], found: set[str]) -> None:
        """Add to ``found`` page by page: a failed request keeps the pages before it."""
        from mlflow.entities.trace_state import TraceState

        by_trace = {tid: cid for cid, tid in trace_ids.items()}
        token: str | None = None
        while True:
            page = self._client.search_traces(
                locations=[self._experiment_id],
                run_id=self._run_id,
                max_results=LOOKUP_PAGE,
                page_token=token,
            )
            for trace in page:
                cid = by_trace.get(trace.info.trace_id)
                if cid is None or trace.info.state not in (TraceState.OK, TraceState.ERROR):
                    continue
                if any((s.inputs or {}).get("custom_id") == cid for s in trace.data.spans):
                    found.add(cid)
            token = page.token
            if not token:
                return


def sampled(custom_id: str, fraction: float) -> bool:
    """Deterministic: the same ``custom_id`` is always (not) sampled for a given fraction."""
    if fraction >= 1.0:
        return True
    if fraction <= 0.0:
        return False
    digest = hashlib.sha256(custom_id.encode()).digest()
    return int.from_bytes(digest[:4], "big") % _SAMPLE_BUCKETS < fraction * _SAMPLE_BUCKETS


@dataclass
class JudgeObserver:
    """Stats for every judge call plus sampled traces. One per judge (score, label) per build.

    ``stats`` (the judge's ``call_stats``, possibly summed with earlier attempts) is the source of
    ``<prefix>.calls``, latency and tokens when given: per-item records only hold shares of a
    batch call and never see a failed one. Without it the per-item records are used.
    """

    model: str
    backend: str
    rubric_sha: str
    sample: float = 0.0
    sink: TraceSink | None = None
    prefix: str = "judge"
    trace_name: str = TRACE_NAME
    stats: Callable[[], CallStats] | None = None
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
        batch_id: str | None = None,
        batch_size: int = 1,
    ) -> None:
        """Count one verdict and trace it if sampled. Never raises."""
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
            self._emit(
                sink, item, verdict, start_ns, end, latency if timed else None, attempts,
                batch_id, batch_size,
            )  # fmt: skip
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
        batch_id: str | None,
        batch_size: int,
    ) -> None:
        u = verdict.usage
        attributes: dict[str, Any] = {
            "attempts": attempts,
            "batch_size": batch_size,
            "input_tokens": u.input_tokens + u.cache_read_tokens + u.cache_creation_tokens,
            "output_tokens": u.output_tokens,
            "thinking_tokens": verdict.thinking_tokens,
        }
        if batch_id is not None:
            attributes["batch_id"] = batch_id
        if latency is not None:
            attributes["latency_s"] = round(latency, 3)
        outputs: dict[str, Any] = (
            dict(verdict.payload)
            if verdict.payload is not None
            else {"unscored_reason": verdict.reason or "unknown"}
        )
        sink.emit(
            self.trace_name,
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

    def record_batch_issue(
        self,
        batch_id: str,
        items: Sequence[JudgeItem],
        detail: str,
        valid: int,
        usage: Usage,
        *,
        start_ns: int,
        end_ns: int,
    ) -> None:
        """Trace a batch call that failed (``valid == 0``) or answered only ``valid`` items.

        Ids and content hashes only (the items' text is in their own traces). Never raises.
        """
        with self._lock:
            sink = self.sink
        if sink is None or not sampled(batch_id, self.sample):
            return
        try:
            sink.emit(
                BATCH_TRACE_NAME,
                inputs={
                    "batch_id": batch_id,
                    "custom_ids": [i.custom_id for i in items],
                    "content_shas": [i.content_sha for i in items],
                    "rubric_sha": self.rubric_sha,
                    "model": self.model,
                    "backend": self.backend,
                },
                outputs={"unscored_reason": detail, "valid": valid, "fallback": len(items) - valid},
                attributes={
                    "batch_id": batch_id,
                    "batch_size": len(items),
                    "valid_items": valid,
                    "latency_s": round((end_ns - start_ns) / 1e9, 3),
                    "input_tokens": usage.input_tokens
                    + usage.cache_read_tokens
                    + usage.cache_creation_tokens,
                    "output_tokens": usage.output_tokens,
                },
                tags={"cxv.backend": self.backend, "cxv.scored": "false"},
                start_ns=start_ns,
                end_ns=end_ns,
                ok=False,
            )
        except Exception as exc:  # tracing must never fail scoring
            self._disable(type(exc).__name__)
            return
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
        """Aggregates for the run (``<prefix>.*``): real calls when ``stats`` is set."""
        p = self.prefix
        real = self.stats() if self.stats is not None else None
        with self._lock:
            out: dict[str, float] = {
                f"{p}.retried_calls": float(self.retried),
                f"{p}.traces": float(self.traces),
            }
            if real is not None:
                out.update(stats_metrics(p, real))
                out[f"{p}.thinking_tokens"] = float(real.thinking_tokens)
                out[f"{p}.input_tokens"] = float(input_tokens(real))
                out[f"{p}.output_tokens"] = float(real.usage.output_tokens)
                return out
            out[f"{p}.calls"] = float(self.calls)
            out[f"{p}.thinking_tokens"] = float(self.thinking_tokens)
            out[f"{p}.input_tokens"] = float(self.input_tokens)
            out[f"{p}.output_tokens"] = float(self.output_tokens)
            if self.latencies_s:
                out[f"{p}.latency_p50_s"] = percentile(self.latencies_s, 0.50)
                out[f"{p}.latency_p95_s"] = percentile(self.latencies_s, 0.95)
        return out

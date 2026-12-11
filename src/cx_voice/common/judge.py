"""Thin Anthropic judge client: system prompt + items -> structured verdicts (task 1.5, FR-D5).

Generic on purpose: the data quality scorer (``data/score.py``) uses it now and the M4 L2 judge
will reuse it. The caller supplies the rubric (``system``), a JSON schema, a pydantic model that
validates the answer, and a list of :class:`JudgeItem` (an id plus the user-message text).

API settings (Opus 5.5 era; see the PR for the why)
---------------------------------------------------
* ``system`` is one text block with ``cache_control: ephemeral``. It is byte-identical across
  requests (no timestamps, canonical schema JSON). Per-item data goes only in the user message.
* ``output_config = {effort, format: {type: json_schema}}``. Effort defaults to ``"low"`` here
  (the API default is ``medium``): scoring is a short classification. No ``thinking`` (it cannot
  be disabled on this model), no ``temperature``/``top_p``/``top_k``, no prefill, no forced
  ``tool_choice``.
* ``stop_reason`` is checked before the content is read. ``refusal`` and ``max_tokens`` give an
  *unscored* verdict with a reason; a bad item never crashes the batch.
* Bulk runs use the Message Batches API (50% cost); small runs use ``messages.create``. Both
  return the same ``dict[custom_id, Verdict]``.
* Resumable: batch ids and verdicts are persisted under a :class:`JudgeStore` directory, so a
  crash does not re-pay for finished work.
* The SDK already retries (``max_retries``); there is no retry loop here. Transient failures
  are returned as ``retryable`` verdicts and are not persisted, so the next run retries them.

Privacy: logs carry counts, ids and cost only. Never prompts, never the key.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import anthropic
from pydantic import BaseModel, ValidationError

from cx_voice.common.env import Settings, load_settings

log = logging.getLogger(__name__)

API_KEY_VAR = "ANTHROPIC_API_KEY"
CLI_BACKEND = "claude_cli"
Effort = Literal["low", "medium", "high", "xhigh", "max"]
DEFAULT_EFFORT: Effort = "low"
DEFAULT_MAX_TOKENS = 4096
"""Thinking tokens count toward ``max_tokens``; leave room even at low effort."""
MAX_BATCH_REQUESTS = 90_000
"""Below the 100k API limit."""
MAX_BATCH_BYTES = 200 * 1024 * 1024
"""Below the 256 MB API limit (measured on the serialised request params)."""
POLL_SECONDS = 30.0
_MTOK = 1_000_000.0
_SAFE_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

# --- errors and pricing ----------------------------------------------------------------------


class JudgeError(RuntimeError):
    """Judge misconfiguration or corrupt state. Messages never contain secrets or prompts."""


@dataclass(frozen=True)
class Price:
    """USD per million tokens (standard, non-batch)."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    min_cache_tokens: int = 4096
    """Shortest prompt prefix that is cached; below it ``cache_control`` is silently ignored."""


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.0, output=20.0, cache_read=0.20, cache_write=5.0),
}
"""Keyed by exact model id. Add rows here; an unknown model reports no USD estimate."""
BATCH_DISCOUNT = 0.5
FATAL_ERROR_TYPES = frozenset(
    {
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "not_found_error",
        "request_too_large",
    }
)
"""Error ``type`` values (batch results) that mean a bad request, key, permission or model."""


@dataclass(frozen=True)
class Usage:
    """Token counts of one response (or a sum of them)."""

    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_creation_tokens + other.cache_creation_tokens,
            self.output_tokens + other.output_tokens,
        )

    def to_json(self) -> dict[str, int]:
        return {
            "input": self.input_tokens,
            "cache_read": self.cache_read_tokens,
            "cache_creation": self.cache_creation_tokens,
            "output": self.output_tokens,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, int]) -> Usage:
        return cls(raw["input"], raw["cache_read"], raw["cache_creation"], raw["output"])


def split_int(total: int, parts: int) -> list[int]:
    """``parts`` integers that sum to ``total``; the remainder goes to the first."""
    base, rest = divmod(total, parts)
    return [base + rest] + [base] * (parts - 1)


def split_usage(usage: Usage, parts: int) -> list[Usage]:
    """Even integer split of one call's usage over ``parts`` items (sums back to ``usage``)."""
    cols = zip(
        split_int(usage.input_tokens, parts),
        split_int(usage.cache_read_tokens, parts),
        split_int(usage.cache_creation_tokens, parts),
        split_int(usage.output_tokens, parts),
        strict=True,
    )
    return [Usage(*c) for c in cols]


def usage_from_api(usage: Any) -> Usage:
    """Read an API ``usage`` object; missing or null counters are 0."""
    return Usage(
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        cache_read_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
        cache_creation_tokens=int(getattr(usage, "cache_creation_input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
    )


def cost_usd(usage: Usage, model: str, *, batch: bool) -> float | None:
    """Estimated USD for ``usage``; ``None`` if the model is not in :data:`PRICES`."""
    p = PRICES.get(model)
    if p is None:
        return None
    total = (
        usage.input_tokens * p.input
        + usage.cache_read_tokens * p.cache_read
        + usage.cache_creation_tokens * p.cache_write
        + usage.output_tokens * p.output
    ) / _MTOK
    return total * (BATCH_DISCOUNT if batch else 1.0)


@dataclass(frozen=True)
class CostEstimate:
    n_items: int
    usage: Usage
    usd: float | None
    batch: bool


def estimate_cost(
    n_items: int,
    avg_tokens: int,
    *,
    model: str,
    system_tokens: int = 1500,
    avg_output_tokens: int = 400,
    cache_hit_rate: float = 0.95,
    batch: bool = True,
) -> CostEstimate:
    """Dry-run cost before spending (no API call).

    ``avg_tokens`` is the average per-item user-message size. The system prompt is assumed to be
    a cache read for ``cache_hit_rate`` of the items and a cache write for the rest, unless it
    is below the model's minimum cacheable prefix (then nothing is cached).
    ``avg_output_tokens`` includes thinking tokens, which are billed as output.
    """
    price = PRICES.get(model)
    if price is not None and system_tokens < price.min_cache_tokens:
        cache_hit_rate = 0.0  # prefix too short to be cached: every request pays full input
        uncached = n_items * system_tokens
        usage = Usage(
            input_tokens=n_items * avg_tokens + uncached,
            output_tokens=n_items * avg_output_tokens,
        )
        return CostEstimate(n_items, usage, cost_usd(usage, model, batch=batch), batch)
    hits = round(n_items * cache_hit_rate)
    usage = Usage(
        input_tokens=n_items * avg_tokens,
        cache_read_tokens=hits * system_tokens,
        cache_creation_tokens=(n_items - hits) * system_tokens,
        output_tokens=n_items * avg_output_tokens,
    )
    return CostEstimate(n_items, usage, cost_usd(usage, model, batch=batch), batch)


def count_tokens(
    client: anthropic.Anthropic, *, model: str, system: str, user_texts: Sequence[str]
) -> list[int]:
    """Exact input tokens for a few sample items (live; one cheap call per sample)."""
    out: list[int] = []
    for text in user_texts:
        resp = client.messages.count_tokens(
            model=model,
            system=system,
            messages=[{"role": "user", "content": text}],
        )
        out.append(int(resp.input_tokens))
    return out


# --- data types ------------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeItem:
    """One thing to judge. ``custom_id`` must match ``[a-zA-Z0-9_-]{1,64}`` (batch API rule)."""

    custom_id: str
    user_text: str

    def __post_init__(self) -> None:
        if not _SAFE_ID.match(self.custom_id):
            raise JudgeError("custom_id must match [a-zA-Z0-9_-]{1,64}")

    @property
    def content_sha(self) -> str:
        return hashlib.sha256(self.user_text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class JudgeSpec:
    """Everything that is the same for every item of a run."""

    model: str
    system: str
    schema: Mapping[str, Any]
    output_model: type[BaseModel]
    effort: Effort = DEFAULT_EFFORT
    max_tokens: int = DEFAULT_MAX_TOKENS
    batch_size: int = 1
    """Items per ``claude_cli`` call. Part of :meth:`digest` only when above 1."""

    def canonical_schema(self) -> dict[str, Any]:
        """Key-sorted copy, so the request bytes (and the prompt cache key) are stable."""
        result: dict[str, Any] = json.loads(json.dumps(self.schema, sort_keys=True))
        return result

    def digest(self) -> str:
        """Identity of the settings that shape answers; a stored run must match it."""
        parts: list[Any] = [
            self.model,
            self.system,
            self.canonical_schema(),
            self.effort,
            self.max_tokens,
        ]
        if self.batch_size > 1:  # batch 1 keeps the pre-batching digest, so old stores stay valid
            parts.append({"batch_size": self.batch_size})
        blob = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Verdict:
    """Result for one item: ``payload`` (validated, JSON-ready) or an unscored ``reason``."""

    custom_id: str
    payload: dict[str, Any] | None
    reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    batch: bool = False
    retryable: bool = False
    """Transient (rate limit, expiry, connection): never persisted, retried on the next run."""
    backend: str = "anthropic"
    """Which backend produced this verdict (``anthropic`` or ``claude_cli``); stored with it."""
    thinking_tokens: int = 0
    """Thinking tokens reported by the backend (``claude_cli`` only); part of output tokens."""
    batch_size: int = 1
    """Items that shared the ``claude_cli`` call behind this verdict; ``usage`` and
    ``thinking_tokens`` are this item's even share of that call (see :func:`split_usage`)."""

    @property
    def scored(self) -> bool:
        return self.payload is not None


def build_params(spec: JudgeSpec, item: JudgeItem) -> dict[str, Any]:
    """Request params for ``messages.create`` / one batch request (see module docstring)."""
    return {
        "model": spec.model,
        "max_tokens": spec.max_tokens,
        "system": [
            {"type": "text", "text": spec.system, "cache_control": {"type": "ephemeral"}},
        ],
        "messages": [{"role": "user", "content": item.user_text}],
        "output_config": {
            "effort": spec.effort,
            "format": {"type": "json_schema", "schema": spec.canonical_schema()},
        },
    }


# --- response -> verdict ---------------------------------------------------------------------


def _fail(custom_id: str, reason: str, usage: Usage, batch: bool, retry: bool = False) -> Verdict:
    return Verdict(custom_id, None, reason, usage, batch, retry)


def verdict_from_message(
    custom_id: str, message: Any, output_model: type[BaseModel], *, batch: bool
) -> Verdict:
    """Parse one API ``Message``. ``stop_reason`` is checked before the content is read."""
    usage = usage_from_api(getattr(message, "usage", None))
    stop = getattr(message, "stop_reason", None)
    if stop == "refusal":
        details = getattr(message, "stop_details", None)
        category = getattr(details, "category", None) or "none"
        return _fail(custom_id, f"refusal:{category}", usage, batch)
    if stop == "max_tokens":
        return _fail(custom_id, "max_tokens", usage, batch)
    if stop != "end_turn":
        return _fail(custom_id, f"stop_reason:{stop}", usage, batch)
    text = next(
        (b.text for b in getattr(message, "content", []) if getattr(b, "type", "") == "text"),
        None,
    )
    if text is None:
        return _fail(custom_id, "no_text_block", usage, batch)
    try:
        payload = json.loads(text)
        parsed = output_model.model_validate(payload)
    except json.JSONDecodeError:
        return _fail(custom_id, "invalid_json", usage, batch)
    except ValidationError:
        return _fail(custom_id, "schema_invalid", usage, batch)
    return Verdict(custom_id, parsed.model_dump(mode="json"), None, usage, batch)


def verdict_from_batch_result(entry: Any, output_model: type[BaseModel]) -> Verdict:
    """Parse one ``MessageBatchIndividualResponse`` (succeeded/errored/canceled/expired)."""
    cid = str(entry.custom_id)
    result = entry.result
    kind = getattr(result, "type", None)
    if kind == "succeeded":
        return verdict_from_message(cid, result.message, output_model, batch=True)
    if kind == "errored":
        err = getattr(getattr(result, "error", None), "error", None)
        etype = str(getattr(err, "type", "unknown"))
        # Same rule as the SDK-exception path: client-side (4xx-like) types are deterministic,
        # only overloaded/api/rate-limit types may succeed on a retry.
        return _fail(cid, f"errored:{etype}", Usage(), True, retry=etype not in FATAL_ERROR_TYPES)
    if kind == "expired":
        return _fail(cid, "expired", Usage(), True, retry=True)
    if kind == "canceled":
        return _fail(cid, "canceled", Usage(), True, retry=True)
    return _fail(cid, f"result_type:{kind}", Usage(), True, retry=True)


def _api_failure(custom_id: str, exc: Exception) -> Verdict:
    """Map an SDK error to a retryable unscored verdict, or raise :class:`JudgeError`.

    Retryable: rate limit, 5xx, connection errors. Anything else (400/401/403/404, ...) is a
    configuration problem (bad request, key, permission, unknown model): fail the run fast
    instead of silently producing unscored rows.
    """
    if isinstance(exc, anthropic.RateLimitError):
        reason = "rate_limited"
    elif isinstance(exc, anthropic.APIStatusError):
        if exc.status_code < 500:
            raise JudgeError(
                f"judge API rejected the request (HTTP {exc.status_code}); "
                "check the model id, API key, permissions and request"
            ) from None
        reason = f"api_status_{exc.status_code}"
    elif isinstance(exc, anthropic.APIConnectionError):
        reason = "connection_error"
    else:  # pragma: no cover - callers only pass SDK errors
        raise exc
    return _fail(custom_id, reason, Usage(), False, retry=True)


# --- persistence -----------------------------------------------------------------------------


class JudgeStore:
    """Run directory (``$CXV_RUNS_DIR/score/<run>/``): batch registry plus verdict log.

    ``meta.json`` pins the spec digest (model, rubric, schema, effort; not the backend, so a run
    can be finished on the other backend; each verdict records which backend scored it);
    ``batches.json`` maps batch id to its items;
    ``verdicts.jsonl`` is append-only (the last line per ``custom_id`` wins). Prompts are never
    stored, only ids, content hashes, validated payloads, reasons and usage.
    """

    def __init__(self, root: Path, spec: JudgeSpec, *, read_only: bool = False) -> None:
        self.root = root
        self.read_only = read_only
        """Read-only (``--stored-only``): nothing is created, written or truncated; the store may
        belong to a paused or running scorer. A missing store is a :class:`JudgeError`."""
        if read_only:
            if not root.is_dir():
                raise JudgeError(f"judge store {root} does not exist (read-only: not created)")
        else:
            root.mkdir(parents=True, exist_ok=True)
        self._meta = root / "meta.json"
        self._batches = root / "batches.json"
        self._verdicts = root / "verdicts.jsonl"
        self._check_spec(spec.digest())
        self._registry: dict[str, dict[str, Any]] = self._read_json(self._batches, {})
        self.torn_lines = 0
        """Truncated final lines skipped on load (0 or 1)."""
        self._stored: dict[str, tuple[str, Verdict]] = dict(self._load_verdicts())

    @staticmethod
    def _read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
        if not path.is_file():
            return default
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise JudgeError(f"corrupt judge state file: {path.name}") from None
        if not isinstance(data, dict):
            raise JudgeError(f"corrupt judge state file: {path.name}")
        return data

    def _check_spec(self, digest: str) -> None:
        meta = self._read_json(self._meta, {})
        if not meta and self.read_only:
            raise JudgeError(f"judge store {self.root} has no meta.json (read-only: not created)")
        if not meta:
            self._write_atomic(self._meta, {"spec_digest": digest})
        elif meta.get("spec_digest") != digest:
            raise JudgeError(
                "stored run used a different model, rubric, schema or effort; use a new run name"
            )

    @staticmethod
    def _write_atomic(path: Path, data: Mapping[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _parse_verdict(raw: bytes) -> tuple[str, tuple[str, Verdict]]:
        row = json.loads(raw.decode("utf-8"))
        v = Verdict(
            row["id"],
            row["payload"],
            row["reason"],
            Usage.from_json(row["usage"]),
            bool(row["batch"]),
            backend=str(row.get("backend", "anthropic")),  # rows before 1.5-cli
            thinking_tokens=int(row.get("thinking_tokens", 0)),
            batch_size=int(row.get("batch_size", 1)),  # rows before batching
        )
        return row["id"], (row["sha"], v)

    def _load_verdicts(self) -> Iterator[tuple[str, tuple[str, Verdict]]]:
        """Stored verdicts. A bad *final* line is a torn append (SIGKILL, OOM): it is skipped,
        counted in ``torn_lines``, logged, and cut from the file so the next append starts on a
        clean line (that turn is scored again). A bad line anywhere else raises ``JudgeError``.
        """
        self.torn_lines = 0
        if not self._verdicts.is_file():
            return
        data = self._verdicts.read_bytes()
        lines = data.split(b"\n")
        last = max((i for i, ln in enumerate(lines) if ln.strip()), default=-1)
        offset = 0
        for i, line in enumerate(lines):
            start, offset = offset, offset + len(line) + 1
            if not line.strip():
                continue
            try:
                yield self._parse_verdict(line)
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
                if i != last:
                    raise JudgeError("corrupt verdicts.jsonl") from None
                self.torn_lines += 1
                if not self.read_only:
                    os.truncate(self._verdicts, start)
                log.warning(
                    "judge store: skipped a truncated last line in verdicts.jsonl (%d bytes); "
                    "that turn will be scored again",
                    len(line),
                )

    def get(self, item: JudgeItem) -> Verdict | None:
        """Stored verdict for this item, only if its content is unchanged."""
        hit = self._stored.get(item.custom_id)
        return hit[1] if hit and hit[0] == item.content_sha else None

    def put(self, item_sha: str, verdict: Verdict) -> None:
        """Persist a final (non-retryable) verdict."""
        if self.read_only:
            raise JudgeError("judge store is read-only")
        if verdict.retryable:
            return
        self._stored[verdict.custom_id] = (item_sha, verdict)
        row = {
            "id": verdict.custom_id,
            "sha": item_sha,
            "payload": verdict.payload,
            "reason": verdict.reason,
            "usage": verdict.usage.to_json(),
            "batch": verdict.batch,
            "backend": verdict.backend,
            "thinking_tokens": verdict.thinking_tokens,
        }
        if verdict.batch_size > 1:  # absent for single-item rows: old readers see no change
            row["batch_size"] = verdict.batch_size
        with self._verdicts.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    def open_batches(self) -> dict[str, dict[str, str]]:
        """``batch_id -> {custom_id: content_sha}`` for batches not yet fully collected."""
        return {
            bid: dict(entry["items"])
            for bid, entry in self._registry.items()
            if not entry.get("done")
        }

    def register_batch(self, batch_id: str, items: Iterable[JudgeItem]) -> None:
        self._registry[batch_id] = {
            "done": False,
            "items": {i.custom_id: i.content_sha for i in items},
        }
        self._write_atomic(self._batches, self._registry)

    def mark_done(self, batch_id: str, *, failed: bool = False) -> None:
        self._registry[batch_id]["done"] = True
        if failed:
            self._registry[batch_id]["failed"] = True
        self._write_atomic(self._batches, self._registry)


# --- client ----------------------------------------------------------------------------------


def load_api_key(settings: Settings | None = None) -> str:
    """``ANTHROPIC_API_KEY`` via :class:`Settings` (process env over the repo ``.env``).

    The error names the variable, never a value.
    """
    cfg = settings or load_settings()
    if cfg.anthropic_api_key is None:
        raise JudgeError(f"{API_KEY_VAR} is not set (process env or repo .env)")
    return cfg.anthropic_api_key.get_secret_value()


def make_client(api_key: str | None = None, *, max_retries: int = 4) -> anthropic.Anthropic:
    """SDK client; the SDK does the retrying (rate limits, 5xx, connection errors)."""
    return anthropic.Anthropic(api_key=api_key or load_api_key(), max_retries=max_retries)


Mode = Literal["sync", "batch"]


class CallObserver(Protocol):
    """Receives one record per real judge call (see ``common/judge_trace.py``); never raises."""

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
    ) -> None: ...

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
        """A batch call that failed (``valid == 0``) or answered only ``valid`` of its items."""
        ...


class Scorer(Protocol):
    """What the data scorer needs from a judge backend: :class:`Judge` or ``ClaudeCliJudge``."""

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]: ...


class Judge:
    """Run a :class:`JudgeSpec` over items, synchronously or through the Batches API."""

    def __init__(
        self,
        client: anthropic.Anthropic,
        spec: JudgeSpec,
        *,
        store: JudgeStore | None = None,
        poll_seconds: float = POLL_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        max_batch_requests: int = MAX_BATCH_REQUESTS,
        max_batch_bytes: int = MAX_BATCH_BYTES,
    ) -> None:
        self.client = client
        self.spec = spec
        self.store = store
        self.poll_seconds = poll_seconds
        self._sleep = sleep
        self.max_batch_requests = max_batch_requests
        self.max_batch_bytes = max_batch_bytes
        self.observer: CallObserver | None = None

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
        """One verdict per item, keyed by ``custom_id``. Never raises for a bad item."""
        ids = [i.custom_id for i in items]
        if len(set(ids)) != len(ids):
            raise JudgeError("duplicate custom_id in items")
        results: dict[str, Verdict] = {}
        pending: list[JudgeItem] = []
        for item in items:
            stored = self.store.get(item) if self.store else None
            if stored is not None:
                results[item.custom_id] = stored
            else:
                pending.append(item)
        log.info(
            "judge: %d items, %d stored, %d to run (%s)",
            len(items),
            len(results),
            len(pending),
            mode,
        )
        if pending:
            started = time.time_ns()
            fresh = self._run_sync(pending) if mode == "sync" else self._run_batch(pending)
            results.update(fresh)
            if mode != "sync":  # batch verdicts have no per-call latency
                self._observe_batch(pending, fresh, started)
        return results

    # -- sync -------------------------------------------------------------------------------

    def _run_sync(self, items: Sequence[JudgeItem]) -> dict[str, Verdict]:
        out: dict[str, Verdict] = {}
        for item in items:
            out[item.custom_id] = self._one_sync(item)
        return out

    def _one_sync(self, item: JudgeItem) -> Verdict:
        started = time.time_ns()
        try:
            msg = self.client.messages.create(**build_params(self.spec, item))
        except (
            anthropic.RateLimitError,
            anthropic.APIStatusError,
            anthropic.APIConnectionError,
        ) as e:
            v = _api_failure(item.custom_id, e)
        else:
            v = verdict_from_message(item.custom_id, msg, self.spec.output_model, batch=False)
            self._persist(item.content_sha, v)
        if self.observer is not None:
            self.observer.record(item, v, start_ns=started)
        return v

    def _observe_batch(
        self, items: Sequence[JudgeItem], verdicts: Mapping[str, Verdict], started: int
    ) -> None:
        if self.observer is None:
            return
        for item in items:
            v = verdicts.get(item.custom_id)
            if v is not None:
                self.observer.record(item, v, start_ns=started, timed=False)

    def _persist(self, sha: str, verdict: Verdict) -> None:
        if self.store is not None:
            self.store.put(sha, verdict)

    # -- batch ------------------------------------------------------------------------------

    def _chunks(self, items: Sequence[JudgeItem]) -> Iterator[list[JudgeItem]]:
        """Split by request count and serialised size (sorted by id: stable chunking)."""
        chunk: list[JudgeItem] = []
        size = 0
        for item in sorted(items, key=lambda i: i.custom_id):
            n = len(json.dumps(build_params(self.spec, item)))
            if chunk and (len(chunk) >= self.max_batch_requests or size + n > self.max_batch_bytes):
                yield chunk
                chunk, size = [], 0
            chunk.append(item)
            size += n
        if chunk:
            yield chunk

    def _run_batch(self, pending: Sequence[JudgeItem]) -> dict[str, Verdict]:
        by_id = {i.custom_id: i for i in pending}
        out: dict[str, Verdict] = {}
        held: set[str] = set()
        # 1. Batches from an earlier (crashed) run: collect, do not pay again.
        if self.store is not None:
            for bid, members in self.store.open_batches().items():
                got, complete = self._collect(bid, members)
                # Only items whose content is unchanged since submission; others are re-scored.
                fresh = {k for k in members if k in by_id and members[k] == by_id[k].content_sha}
                out.update({k: v for k, v in got.items() if k in fresh})
                if not complete:  # still running or unreachable: never resubmit these
                    held.update(k for k in fresh if k not in got)
        for cid in held:
            out[cid] = _fail(cid, "batch_pending", Usage(), True, retry=True)
        # 2. Everything still without a final verdict goes into new batches.
        todo = [
            i
            for i in pending
            if i.custom_id not in held and (i.custom_id not in out or out[i.custom_id].retryable)
        ]
        for chunk in self._chunks(todo):
            out.update(self._submit(chunk))
        return out

    def _submit(self, chunk: Sequence[JudgeItem]) -> dict[str, Verdict]:
        requests = [{"custom_id": i.custom_id, "params": build_params(self.spec, i)} for i in chunk]
        try:
            batch = self.client.messages.batches.create(requests=requests)  # type: ignore[arg-type]
        except (
            anthropic.RateLimitError,
            anthropic.APIStatusError,
            anthropic.APIConnectionError,
        ) as e:
            return {i.custom_id: _api_failure(i.custom_id, e) for i in chunk}
        if self.store is not None:
            self.store.register_batch(batch.id, chunk)
        log.info("judge: batch %s created with %d requests", batch.id, len(chunk))
        members = {i.custom_id: i.content_sha for i in chunk}
        got, _ = self._collect(batch.id, members)
        return {
            i.custom_id: got.get(
                i.custom_id, _fail(i.custom_id, "missing_result", Usage(), True, True)
            )
            for i in chunk
        }

    def _collect(
        self, batch_id: str, members: Mapping[str, str]
    ) -> tuple[dict[str, Verdict], bool]:
        """Poll until ``ended``, stream results keyed by custom_id, persist final ones."""
        out: dict[str, Verdict] = {}
        try:
            while self.client.messages.batches.retrieve(batch_id).processing_status != "ended":
                self._sleep(self.poll_seconds)
            for entry in self.client.messages.batches.results(batch_id):
                cid = str(entry.custom_id)
                if cid not in members:
                    continue
                v = verdict_from_batch_result(entry, self.spec.output_model)
                out[cid] = v
                self._persist(members[cid], v)
        except anthropic.NotFoundError:
            # Batch expired or deleted on the server: stop waiting for it, re-submit its items.
            log.warning("judge: batch %s not found; marked failed", batch_id)
            if self.store is not None:
                self.store.mark_done(batch_id, failed=True)
            return out, True
        except (
            anthropic.RateLimitError,
            anthropic.APIStatusError,
            anthropic.APIConnectionError,
        ) as e:
            _api_failure("", e)  # raises JudgeError for 4xx; transient: keep batch registered
            log.warning("judge: batch %s collection interrupted (%s)", batch_id, type(e).__name__)
            return out, False
        if self.store is not None:
            self.store.mark_done(batch_id)
        log.info("judge: batch %s collected %d results", batch_id, len(out))
        return out, True


# --- reporting -------------------------------------------------------------------------------


def total_usage(verdicts: Iterable[Verdict]) -> tuple[Usage, Usage]:
    """``(sync usage, batch usage)`` summed over API verdicts (they are priced differently).

    ``claude_cli`` verdicts are skipped: subscription usage has no API price (see
    :func:`cli_usage`).
    """
    sync, batch = Usage(), Usage()
    for v in verdicts:
        if v.backend == CLI_BACKEND:
            continue
        if v.batch:
            batch = batch + v.usage
        else:
            sync = sync + v.usage
    return sync, batch


def cli_usage(verdicts: Iterable[Verdict]) -> tuple[Usage, int, int]:
    """``(usage, calls, thinking tokens)`` over ``claude_cli`` verdicts (no API price)."""
    usage, thinking = Usage(), 0
    shares = 0.0  # a batch of k verdicts is one call: each counts 1/k
    for v in verdicts:
        if v.backend == CLI_BACKEND:
            usage, thinking = usage + v.usage, thinking + v.thinking_tokens
            shares += 1.0 / max(v.batch_size, 1)
    return usage, round(shares), thinking

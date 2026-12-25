"""``claude_cli`` judge backend: score turns through ``claude -p`` on the Claude subscription.

Task 1.5 follow-up (FR-D5). Same contract as :class:`cx_voice.common.judge.Judge`: a
:class:`JudgeSpec` plus :class:`JudgeItem` list gives ``dict[custom_id, Verdict]``, with the same
resumable :class:`JudgeStore` (a run can be started on one backend and finished on the other;
every stored verdict records its backend).

How one call runs (flags checked against ``claude --help``, version 2.1.337)
---------------------------------------------------------------------------
``--system-prompt-file`` is hidden from ``--help`` (registered with ``hideHelp()`` in the
2.1.337 binary); re-check it by hand when the CLI is upgraded.

``claude -p --output-format json --json-schema <schema> --model M --system-prompt-file <rubric file>
--effort low --tools "" --strict-mcp-config --setting-sources "" --disable-slash-commands
--no-session-persistence``; the prompt goes on stdin; the process runs in a neutral temp dir
with list argv (never a shell). The rubric is written to the temp dir and passed as a file.

* **Interrupts.** Children run in their own process group and are tracked; on Ctrl-C, SIGTERM,
  SIGHUP or any exception no new call starts and the running ones are killed before the error
  propagates. That covers the preflight calls (``--version``, ``auth status``) too. SIGTERM and
  SIGHUP are turned into ``KeyboardInterrupt`` while a run is in progress (main thread only).
* **No ``--bare``.** Its help says auth is then strictly ``ANTHROPIC_API_KEY`` / ``apiKeyHelper``
  and OAuth (the subscription login) is never read.
* **Child env** is an allowlist (``KEEP_VARS``: PATH, HOME, locale, TERM, TMPDIR, ``XDG_*``,
  proxies and CA bundles, ``CLAUDE_CONFIG_DIR``): no ``ANTHROPIC_*``, no ``CLAUDE*`` host
  session marker (``CLAUDECODE``, ``CLAUDE_CODE_SIMPLE`` turns on bare mode), no ``HF_TOKEN`` or
  ``MLFLOW_*``. The CLI therefore uses the subscription login and cannot silently bill an API
  key.
* **Thinking off** (CLAUDE.md): there is no CLI flag. We set ``--effort low`` plus the env vars
  ``CLAUDE_CODE_DISABLE_THINKING=1`` and ``MAX_THINKING_TOKENS=0`` (both strings are in the
  2.1.337 binary). Whether a model that always thinks honours them cannot be forced from here,
  so thinking tokens from the envelope are recorded (``Verdict.thinking_tokens``, metric
  ``score.cli.thinking_tokens``) and a pilot run shows the truth.

Outcomes of one call (:func:`parse_envelope`)
---------------------------------------------
* ``ok``: ``structured_output`` (or, failing that, JSON in ``result``) validates.
* ``limit``: usage or rate limit. The run stops cleanly (:class:`JudgeLimitReached`), nothing is
  hammered, finished verdicts are already stored, the reset time is passed on when the text has
  one.
* ``auth``: not logged in / ``claude`` missing. Fail fast (:class:`JudgeAuthError`).
* ``malformed``: bad JSON or schema: one retry, then an unscored (stored) verdict.
* ``refused``: the model's safeguards refused the input (``stop_reason`` ``refusal``, or the
  "safeguards flagged this message" text; since 2026-12-17 this hits some benign turns). The same
  input refuses every time, so there is no retry: an unscored (stored) verdict with reason
  ``refused``, counted in ``CallStats.refused_items`` (metric ``score.refused_items``) and not
  toward the ten-in-a-row stop. A refused batch call falls back to single calls, so only the
  items that refuse on their own end up ``refused``. The prompt and rubric are never changed to
  avoid it.
* wrong model: every answer names the models that wrote it (``modelUsage``). One that names any
  other model than the spec's (:func:`model_key`) is an ``error`` with reason ``wrong_model``: one
  retry, never stored. With ``require_model`` (gates, calibration and its labels) an answer that
  names none is the same with reason ``model_unknown``; the data scorer accepts it.
* ``error`` / timeout: one retry, then an unscored *retryable* verdict (not stored, so the next
  run tries again). Ten failures in a row stop the run (``JudgeError``).

Privacy: logs carry counts and ids only; never prompts, never env values.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

from cx_voice.common.judge import (
    CLI_BACKEND,
    CallObserver,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Mode,
    Usage,
    Verdict,
    split_int,
    split_usage,
)

log = logging.getLogger(__name__)

CLAUDE_BIN = "claude"
DEFAULT_CONCURRENCY = 4
DEFAULT_TIMEOUT_S = 180.0
SECONDS_PER_CALL = 10.0
"""Assumed latency of one call, for the wall-time estimate only (a pilot measures the real one)."""
MAX_ATTEMPTS = 2
MAX_CONSECUTIVE_FAILURES = 10
SYSTEM_FILE = "system-prompt.md"
BATCH_SYSTEM_FILE = "system-prompt-batch.md"
TIMEOUT_PER_EXTRA_ITEM_S = 15.0
"""Call timeout grows by this per extra item of a batch (``timeout_s + 15 s * (k - 1)``)."""
SECONDS_PER_EXTRA_ITEM = 3.0
"""Assumed extra latency per additional item in a batched call (estimate only)."""
BATCH_PREAMBLE = """

# Batched request

The user message holds several independent items, each wrapped as `<item id="...">...</item>`.
Rate each item independently, as if it were the only one. Return exactly one verdict per id, in
the field `verdicts`, each with its `id` and the fields the output schema asks for. Never let one
item affect another: no comparing, no calibrating against the others, no shared context.
"""
SUBSCRIPTION_AUTH = "claude.ai"
"""The only ``authMethod`` accepted: a Claude subscription login (see :meth:`check_ready`)."""
FIRST_PARTY = "firstParty"
KEEP_VARS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "TERM",
        "TMPDIR",
        "CLAUDE_CONFIG_DIR",
        # network: proxies and extra CA bundles, so a corporate setup keeps working
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "NODE_EXTRA_CA_CERTS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    }
)
KEEP_PREFIXES = ("LC_", "XDG_")
"""``claude`` gets an allowlist (``KEEP_VARS`` plus these prefixes), never the whole env: the host
env holds ``HF_TOKEN``, ``MLFLOW_*`` and API keys that the CLI has no use for."""
THINKING_OFF_ENV: Mapping[str, str] = {
    "CLAUDE_CODE_DISABLE_THINKING": "1",
    "MAX_THINKING_TOKENS": "0",
}
LOGIN_HINT = "run `claude`, then `/login` (as the user that runs cxv)"

_AUTH_ERRORS = frozenset({"no_credential", "authentication_failed"})
_AUTH_TEXT = re.compile(r"not logged in|/login|invalid api key|authentication|oauth", re.I)
_LIMIT_TEXT = re.compile(
    r"hit your|usage limit|limit reached|rate.?limit|out of (extra )?usage", re.I
)
_RESET_TEXT = re.compile(r"resets?\s*(?:at|in|on)?\s*([^\n.]{1,60})", re.I)
_FORGES_ITEM = re.compile(r"</?item\b", re.I)
_REFUSAL_TEXT = re.compile(r"safeguards flagged this message", re.I)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")

_MODEL_ID = re.compile(r"claude-[a-z0-9]+(?:[-.][a-z0-9]+)*(?:\[[a-z0-9]+\])?")

OutcomeKind = Literal["ok", "limit", "auth", "malformed", "error", "refused"]


class JudgeAuthError(JudgeError):
    """``claude`` is missing or not logged in. The message tells the user how to log in."""


class JudgeLimitReached(JudgeError):
    """Usage or rate limit hit. State is saved; re-run the same command to resume."""

    def __init__(self, message: str, reset: str | None = None) -> None:
        super().__init__(message)
        self.reset = reset


# --- child process ---------------------------------------------------------------------------


def child_env(
    environ: Mapping[str, str], extra: Mapping[str, str] = THINKING_OFF_ENV
) -> dict[str, str]:
    """Env for ``claude``: the allowlist only (see ``KEEP_VARS``), so no API key, token or
    host-session marker (``CLAUDECODE``) reaches it; plus ``extra`` (thinking off)."""
    env = {k: v for k, v in environ.items() if k in KEEP_VARS or k.startswith(KEEP_PREFIXES)}
    env.update(extra)
    return env


def auth_mode_intended(environ: Mapping[str, str]) -> tuple[str, list[str]]:
    """``("subscription", [dropped variable names])``; names only, never values."""
    dropped = sorted(k for k in environ if k not in child_env(environ, {}))
    return "subscription", dropped


def build_argv(
    spec: JudgeSpec,
    system_file: str,
    claude: str = CLAUDE_BIN,
    schema: Mapping[str, Any] | None = None,
) -> list[str]:
    """Argument list for one scoring call (prompt on stdin). Never contains ``--bare``.

    The rubric is read from ``system_file`` (``--system-prompt-file``), so its size is not
    limited by the command-line length. ``schema`` replaces the spec's (batched calls).
    """
    return [
        claude,
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(
            spec.canonical_schema() if schema is None else schema,
            sort_keys=True,
            separators=(",", ":"),
        ),
        "--model",
        spec.model,
        "--system-prompt-file",
        system_file,
        "--effort",
        spec.effort,
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]


class Runner(Protocol):
    """Starts ``claude`` and waits for it; tests inject a fake."""

    def __call__(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]: ...


@dataclass(frozen=True)
class CallStats:
    """Real ``claude`` calls of one :meth:`ClaudeCliJudge.run`: batch, fallback and retry calls,
    each counted once with its own usage (a verdict's usage is only a per-item share)."""

    calls: int = 0
    usage: Usage = Usage()
    thinking_tokens: int = 0
    latencies_s: tuple[float, ...] = ()
    fallback_items: int = 0
    """Items of a batch that were retried as single calls."""
    retries: int = 0
    """Extra single-item attempts after a failed first one (not counting batch fallbacks)."""
    call_tokens: tuple[int, ...] = ()
    """Total tokens (input + cache + output) of each real call, for per-call percentiles."""
    refused_items: int = 0
    """Items refused by the model's safeguards (stored as unscored ``refused``). Counts this
    run's calls only; ``score.unscored.refused`` is the full total, stored verdicts included."""

    def __add__(self, other: CallStats) -> CallStats:
        """Sum of two runs (usage-limit resumes): counts add, per-call lists concatenate."""
        return CallStats(
            self.calls + other.calls,
            self.usage + other.usage,
            self.thinking_tokens + other.thinking_tokens,
            (*self.latencies_s, *other.latencies_s),
            self.fallback_items + other.fallback_items,
            self.retries + other.retries,
            (*self.call_tokens, *other.call_tokens),
            self.refused_items + other.refused_items,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "usage": self.usage.to_json(),
            "thinking_tokens": self.thinking_tokens,
            "latencies_s": [round(x, 3) for x in self.latencies_s],
            "fallback_items": self.fallback_items,
            "retries": self.retries,
            "call_tokens": list(self.call_tokens),
            "refused_items": self.refused_items,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> CallStats:
        return cls(
            int(raw["calls"]),
            Usage.from_json(raw["usage"]),
            int(raw["thinking_tokens"]),
            tuple(float(x) for x in raw["latencies_s"]),
            int(raw["fallback_items"]),
            int(raw.get("retries", 0)),
            tuple(int(x) for x in raw.get("call_tokens", ())),
            int(raw.get("refused_items", 0)),
        )


# --- batching --------------------------------------------------------------------------------


class BatchOut(BaseModel):
    """Envelope of a batched answer; each entry is validated on its own (one bad verdict must
    not cost the others)."""

    verdicts: list[Any]


def batch_schema(item_schema: Mapping[str, Any]) -> dict[str, Any]:
    """``{"verdicts": [item schema + id]}`` from a per-item object schema."""
    item: dict[str, Any] = json.loads(json.dumps(item_schema, sort_keys=True))
    item["properties"] = {"id": {"type": "string"}, **item.get("properties", {})}
    item["required"] = ["id", *item.get("required", [])]
    return {
        "type": "object",
        "properties": {"verdicts": {"type": "array", "items": item}},
        "required": ["verdicts"],
        "additionalProperties": False,
    }


def batch_groups(items: Sequence[JudgeItem], size: int, seed: str) -> list[list[JudgeItem]]:
    """Deterministic batches: items ordered by a seeded hash of ``custom_id`` (so a batch mixes
    sources and positions, whatever the input order), then cut into runs of ``size``. An item
    whose text holds ``<item`` or ``</item`` (any case) is never batched: it goes alone, so it
    cannot forge a delimiter and is sent exactly as a single call would send it."""
    ordered = sorted(
        items, key=lambda i: hashlib.sha256(f"{seed}:{i.custom_id}".encode()).hexdigest()
    )
    safe = [i for i in ordered if not _FORGES_ITEM.search(i.user_text)]
    solo = [[i] for i in ordered if _FORGES_ITEM.search(i.user_text)]
    return [safe[k : k + size] for k in range(0, len(safe), size)] + solo


def batch_user_text(group: Sequence[JudgeItem]) -> tuple[str, dict[str, JudgeItem]]:
    """User message and ``local id -> item`` map. Ids are random per call (``x`` + 8 hex), so
    neither the text of an item nor a model answer can rely on guessable ids."""
    local: dict[str, JudgeItem] = {}
    for item in group:
        lid = "x" + secrets.token_hex(4)
        while lid in local:
            lid = "x" + secrets.token_hex(4)
        local[lid] = item
    body = "\n".join(f'<item id="{lid}">\n{it.user_text}\n</item>' for lid, it in local.items())
    return body, local


def pick_verdicts(
    raw: Sequence[Any], local: Mapping[str, JudgeItem], output_model: type[BaseModel]
) -> dict[str, dict[str, Any]]:
    """``local id -> payload`` for ids that appear exactly once, are known and validate."""
    ids = [r.get("id") if isinstance(r, dict) else None for r in raw]
    good: dict[str, dict[str, Any]] = {}
    for lid, r in zip(ids, raw, strict=True):
        if not isinstance(lid, str) or lid not in local or ids.count(lid) != 1:
            continue
        body = {k: v for k, v in r.items() if k != "id"}
        try:
            good[lid] = output_model.model_validate(body).model_dump(mode="json")
        except ValidationError:
            continue
    return good


# --- envelope --------------------------------------------------------------------------------


@dataclass(frozen=True)
class CliOutcome:
    kind: OutcomeKind
    payload: dict[str, Any] | None = None
    usage: Usage = Usage()
    thinking_tokens: int = 0
    detail: str = ""
    reset: str | None = None


def _int(value: Any) -> int:
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


def usage_from_envelope(envelope: Mapping[str, Any]) -> tuple[Usage, int]:
    """``(usage, thinking tokens)``; missing counters are 0."""
    raw = envelope.get("usage")
    u: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    details = u.get("output_tokens_details")
    thinking = _int(details.get("thinking_tokens")) if isinstance(details, Mapping) else 0
    return (
        Usage(
            input_tokens=_int(u.get("input_tokens")),
            cache_read_tokens=_int(u.get("cache_read_input_tokens")),
            cache_creation_tokens=_int(u.get("cache_creation_input_tokens")),
            output_tokens=_int(u.get("output_tokens")),
        ),
        thinking,
    )


def _classify_error(envelope: Mapping[str, Any], usage: Usage) -> CliOutcome:
    text = str(envelope.get("result") or "")
    api_error = str(envelope.get("api_error") or "")
    if api_error in _AUTH_ERRORS or _AUTH_TEXT.search(text):
        return CliOutcome("auth", usage=usage, detail=api_error or "not_logged_in")
    if api_error == "rate_limit" or _LIMIT_TEXT.search(text):
        m = _RESET_TEXT.search(text)
        return CliOutcome(
            "limit", usage=usage, detail="usage_limit", reset=m.group(1).strip() if m else None
        )
    if envelope.get("stop_reason") == "refusal" or _REFUSAL_TEXT.search(text):
        return CliOutcome("refused", usage=usage, detail="refused")
    return CliOutcome("error", usage=usage, detail=f"api_error:{api_error or 'unknown'}"[:80])


def _structured(envelope: Mapping[str, Any]) -> Any:
    """``structured_output`` if present, else the ``result`` text parsed as JSON.

    Raises ``LookupError`` when there is no text at all, ``json.JSONDecodeError`` when it is not
    JSON.
    """
    if envelope.get("structured_output") is not None:
        return envelope["structured_output"]
    text = envelope.get("result")
    if not isinstance(text, str) or not text.strip():
        raise LookupError("no result")
    return json.loads(_FENCE.sub("", text.strip()))


def parse_envelope(
    stdout: str, output_model: type[BaseModel], model: str, *, require_model: bool = False
) -> CliOutcome:
    """Map the ``--output-format json`` result object to a :class:`CliOutcome`.

    Unscored reasons match the API path: ``invalid_json``, ``schema_invalid``, ``no_text_block``.
    An answer of another model than ``model`` is an ``error`` (retried, never stored); a refusal
    that names no model stays a refusal, because it is not a verdict anyway.
    """
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        return CliOutcome("malformed", detail="invalid_json")
    if not isinstance(envelope, dict):
        return CliOutcome("malformed", detail="invalid_json")
    usage, thinking = usage_from_envelope(envelope)
    if envelope.get("is_error") or envelope.get("stop_reason") == "refusal":
        out = _classify_error(envelope, usage)
        if out.kind == "refused" and (why := _model_problem(envelope, model, False)):
            return CliOutcome("error", usage=usage, detail=why)
        return out
    if why := _model_problem(envelope, model, require_model):
        return CliOutcome("error", usage=usage, thinking_tokens=thinking, detail=why)

    def bad(reason: str) -> CliOutcome:
        return CliOutcome("malformed", usage=usage, thinking_tokens=thinking, detail=reason)

    if str(envelope.get("subtype", "")).startswith("error_max_structured"):
        return bad("schema_invalid")
    try:
        raw = _structured(envelope)
    except LookupError:
        return bad("no_text_block")
    except json.JSONDecodeError:
        return bad("invalid_json")
    try:
        parsed = output_model.model_validate(raw)
    except ValidationError:
        return bad("schema_invalid")
    return CliOutcome("ok", parsed.model_dump(mode="json"), usage, thinking)


# --- answering model -------------------------------------------------------------------------


def is_full_model_id(model: str) -> bool:
    """A versioned id (``claude-opus-5-5``), not an alias (``opus``, ``claude-opus-latest``)
    that can resolve to any model."""
    return (
        _MODEL_ID.fullmatch(model) is not None
        and any(c.isdigit() for c in model.split("[")[0])
        and "latest" not in model
    )


def model_key(model: str) -> str:
    """The model behind an id: ``.`` read as ``-``, without a context suffix (``[1m]``) or a
    ``-YYYYMMDD`` date."""
    base = re.sub(r"\[[^\]]*\]$", "", model.strip().lower()).replace(".", "-")
    return re.sub(r"-\d{8}$", "", base)


def _model_problem(envelope: Mapping[str, Any], model: str, required: bool) -> str | None:
    """Why the answer does not count as ``model``'s, or ``None``. An alias in the data scorer's
    config cannot be compared with the full id the CLI reports, so it is not checked."""
    used = envelope.get("modelUsage")
    names = [str(n) for n in used] if isinstance(used, Mapping) else []
    if not names:
        return "model_unknown" if required else None
    if not is_full_model_id(model):
        return None
    return "wrong_model" if any(model_key(n) != model_key(model) for n in names) else None


# --- readiness and estimate ------------------------------------------------------------------


@dataclass(frozen=True)
class CliInfo:
    version: str
    auth_method: str


@dataclass(frozen=True)
class CliEstimate:
    n_calls: int
    concurrency: int
    seconds_per_call: float = SECONDS_PER_CALL
    n_items: int = 0
    batch_size: int = 1

    @property
    def wall_seconds(self) -> float:
        return self.n_calls * self.seconds_per_call / max(self.concurrency, 1)

    def describe(self) -> str:
        hours = self.wall_seconds / 3600.0
        batched = (
            f" ({self.n_items} items in batches of {self.batch_size})"
            if self.batch_size > 1
            else ""
        )
        return (
            f"claude_cli: subscription, no API charge; {self.n_calls} calls{batched}; "
            f"expected wall time "
            f"~{hours:.1f} h at {self.concurrency}-way concurrency (assumed "
            f"{self.seconds_per_call:g} s/call; a --score-limit pilot measures it). A large run "
            "can span several usage-limit windows and resumes where it stopped."
        )


def estimate_cli_run(
    n_items: int,
    concurrency: int = DEFAULT_CONCURRENCY,
    seconds_per_call: float = SECONDS_PER_CALL,
    batch_size: int = 1,
) -> CliEstimate:
    """Calls = ``ceil(n_items / batch_size)``; a batched call is assumed slower by
    ``SECONDS_PER_EXTRA_ITEM`` per extra item (a pilot measures the real figure)."""
    calls = -(-n_items // batch_size)
    per_call = seconds_per_call + SECONDS_PER_EXTRA_ITEM * (min(batch_size, n_items or 1) - 1)
    return CliEstimate(calls, concurrency, per_call, n_items, batch_size)


# --- judge -----------------------------------------------------------------------------------


class ClaudeCliJudge:
    """Run a :class:`JudgeSpec` over items with ``claude -p`` (bounded thread pool)."""

    backend = CLI_BACKEND

    def __init__(
        self,
        spec: JudgeSpec,
        *,
        store: JudgeStore | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        claude: str = CLAUDE_BIN,
        runner: Runner | None = None,
        environ: Mapping[str, str] | None = None,
        require_model: bool = False,
    ) -> None:
        """``require_model``: an answer that does not name its model is not a verdict; the spec
        then needs a full model id."""
        if concurrency < 1:
            raise JudgeError("concurrency must be >= 1")
        if require_model and not is_full_model_id(spec.model):
            raise JudgeError(f"judge model {spec.model!r} is an alias: give the full model id")
        self.spec = spec
        self.store = store
        self.require_model = require_model
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        self.claude = claude
        self._runner: Runner = runner or self._run_tracked
        self._environ = environ if environ is not None else os.environ
        self._tmp = tempfile.TemporaryDirectory(prefix="cxv-claude-")  # neutral cwd, not the repo
        self._system_file = str(Path(self._tmp.name) / SYSTEM_FILE)
        Path(self._system_file).write_text(spec.system, encoding="utf-8")
        self._batch_system_file = str(Path(self._tmp.name) / BATCH_SYSTEM_FILE)
        if spec.batch_size > 1:
            Path(self._batch_system_file).write_text(spec.system + BATCH_PREAMBLE, encoding="utf-8")
        self._children: set[subprocess.Popen[str]] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stop_error: JudgeError | None = None
        self._failures = 0
        self._stats = CallStats()
        self.info: CliInfo | None = None
        self.observer: CallObserver | None = None

    # -- child processes --------------------------------------------------------------------

    def _run_tracked(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        """The only place that starts ``claude``: list argv, no shell, own process group.

        Children are tracked so an interrupt can kill them (:meth:`_kill_children`).
        """
        child = subprocess.Popen(  # noqa: S603
            list(argv),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(env),
            cwd=cwd,
            shell=False,
            start_new_session=True,
        )
        with self._lock:
            self._children.add(child)
        try:
            if self._stop.is_set():  # stopped between the check and the spawn
                _kill_group(child)
            out, err = child.communicate(input, timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(child)
            child.communicate()
            raise
        except BaseException:  # Ctrl-C / SIGTERM while waiting: never leave the child running
            _kill_group(child)
            with contextlib.suppress(Exception):
                child.wait(timeout=5)
            raise
        finally:
            with self._lock:
                self._children.discard(child)
        return subprocess.CompletedProcess(list(argv), child.returncode, out, err)

    def _kill_children(self) -> None:
        with self._lock:
            children = list(self._children)
        for child in children:
            _kill_group(child)

    # -- readiness --------------------------------------------------------------------------

    def _exec(self, args: Sequence[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
        try:
            return self._runner(
                [self.claude, *args],
                input="",
                env=child_env(self._environ),
                cwd=self._tmp.name,
                timeout=timeout,
            )
        except FileNotFoundError:
            raise JudgeAuthError(
                f"`{self.claude}` is not on PATH; install Claude Code and {LOGIN_HINT}"
            ) from None
        except subprocess.TimeoutExpired:
            raise JudgeError(f"`{self.claude} {args[0]}` timed out") from None
        except OSError as exc:
            raise JudgeError(f"cannot start `{self.claude}`: {type(exc).__name__}") from None

    def check_ready(self) -> CliInfo:
        """Fail fast unless ``claude`` runs on a subscription login; logs the mode, no values.

        Accepted: ``authMethod == "claude.ai"`` and, when reported, ``apiProvider ==
        "firstParty"``. Everything else bills an API account or a cloud provider and is refused:
        ``api_key``, ``api_key_helper``, ``third_party`` (Bedrock/Vertex), ``none``, and
        ``oauth_token`` too. A long-lived OAuth token is a subscription token, but it can only
        reach the child through ``CLAUDE_CODE_OAUTH_TOKEN``, which :func:`child_env` removes; if
        ``claude`` reports it anyway we cannot tell which account it bills, so we fail closed.

        ``auth status`` runs with the same :func:`child_env` and neutral cwd as the scoring calls.
        It has no ``--setting-sources`` option (checked on 2.1.337), so a user-settings
        ``apiKeyHelper`` shows up here as ``api_key_helper`` and is refused even though the
        scoring calls (which pass ``--setting-sources ""``) would not load it.
        """
        if self.info is not None:
            return self.info
        if shutil.which(self.claude) is None and not Path(self.claude).is_file():
            raise JudgeAuthError(
                f"`{self.claude}` is not on PATH; install Claude Code and {LOGIN_HINT}"
            )
        version = (self._exec(["--version"]).stdout or "").strip().split(" ")[0] or "unknown"
        status = self._exec(["auth", "status", "--json"])
        try:
            data = json.loads(status.stdout)
        except json.JSONDecodeError:
            data = {}
        if status.returncode != 0 or not isinstance(data, dict) or not data.get("loggedIn"):
            raise JudgeAuthError(f"claude is not logged in: {LOGIN_HINT}")
        method = str(data.get("authMethod") or "unknown")
        provider = str(data.get("apiProvider")) if "apiProvider" in data else None
        if method != SUBSCRIPTION_AUTH or (provider is not None and provider != FIRST_PARTY):
            raise JudgeAuthError(
                f"claude is logged in with auth method '{method}'"
                f"{'' if provider is None else f' (provider {provider})'}, not a Claude "
                "subscription login, so calls would bill an API account. Run `claude`, then "
                "`/login` and choose your Claude subscription (claude.ai account)."
            )
        mode, dropped = auth_mode_intended(self._environ)
        log.info(
            "judge: claude_cli %s, intended auth=%s, auth method=%s, dropped %d env vars",
            version,
            mode,
            method,
            len(dropped),
        )
        self.info = CliInfo(version, method)
        return self.info

    # -- one call ---------------------------------------------------------------------------

    def _call(self, item: JudgeItem) -> CliOutcome:
        return self._invoke(
            build_argv(self.spec, self._system_file, self.claude),
            item.user_text,
            self.spec.output_model,
        )

    def call_stats(self) -> CallStats:
        """Snapshot of the real calls made since the last :meth:`run` started."""
        with self._lock:
            return self._stats

    def _count(self, out: CliOutcome, started: float) -> None:
        u = out.usage
        total = u.input_tokens + u.cache_read_tokens + u.cache_creation_tokens + u.output_tokens
        with self._lock:
            self._stats += CallStats(
                1, u, out.thinking_tokens, (time.monotonic() - started,), call_tokens=(total,)
            )

    def _invoke(
        self, argv: list[str], text: str, model: type[BaseModel], timeout: float | None = None
    ) -> CliOutcome:
        """One ``claude`` call, counted once (usage, latency) in :meth:`call_stats`."""
        started = time.monotonic()
        out = self._invoke_raw(argv, text, model, timeout)
        if out.kind != "auth" or out.detail != "claude_missing":
            self._count(out, started)
        return out

    def _invoke_raw(
        self, argv: list[str], text: str, model: type[BaseModel], timeout: float | None
    ) -> CliOutcome:
        try:
            proc = self._runner(
                argv,
                input=text,
                env=child_env(self._environ),
                cwd=self._tmp.name,
                timeout=self.timeout_s if timeout is None else timeout,
            )
        except subprocess.TimeoutExpired:
            return CliOutcome("error", detail="timeout")
        except FileNotFoundError:
            return CliOutcome("auth", detail="claude_missing")
        except OSError as exc:  # permissions, resource limits: not worth retrying
            raise JudgeError(f"cannot start `{self.claude}`: {type(exc).__name__}") from None
        out = parse_envelope(
            proc.stdout or "", model, self.spec.model, require_model=self.require_model
        )
        if out.kind == "malformed" and proc.returncode != 0 and not (proc.stdout or "").strip():
            return CliOutcome("error", detail=f"exit_{proc.returncode}")
        return out

    def _stop_run(self, error: JudgeError) -> None:
        with self._lock:
            if self._stop_error is None:
                self._stop_error = error
        self._stop.set()

    def _one(self, item: JudgeItem) -> Verdict | None:
        """Verdict for one item, or ``None`` if the run was stopped before or during it."""
        out = CliOutcome("error", detail="not_run")
        started, attempts = time.time_ns(), 0
        for _ in range(MAX_ATTEMPTS):
            if self._stop.is_set():
                return None
            attempts += 1
            try:
                out = self._call(item)
            except JudgeError as exc:
                self._stop_run(exc)
                return None
            if out.kind in ("ok", "limit", "auth", "refused"):  # refused: same input, same answer
                break
            if self._stop.is_set():  # killed by an interrupt: not a real failure, store nothing
                return None
        if attempts > 1:
            with self._lock:
                self._stats += CallStats(retries=attempts - 1)
        if out.kind == "limit":
            self._stop_run(_limit_error(out.reset))
            return None
        if out.kind == "auth":
            self._stop_run(JudgeAuthError(f"claude is not logged in or missing: {LOGIN_HINT}"))
            return None
        verdict = self._finish(item, out)
        if self.observer is not None:
            self.observer.record(item, verdict, start_ns=started, attempts=attempts)
        return verdict

    def _finish(self, item: JudgeItem, out: CliOutcome, batch_size: int = 1) -> Verdict:
        scored = out.kind == "ok"
        v = Verdict(
            item.custom_id,
            out.payload,
            None if scored else out.detail,
            out.usage,
            batch=False,
            retryable=out.kind == "error",
            backend=CLI_BACKEND,
            thinking_tokens=out.thinking_tokens,
            batch_size=batch_size,
        )
        refused = out.kind == "refused"
        with self._lock:
            if refused:  # neither a success nor an outage: leaves the in-a-row count alone
                self._stats += CallStats(refused_items=1)
            else:
                self._failures = 0 if scored else self._failures + 1
            tripped = self._failures >= MAX_CONSECUTIVE_FAILURES
            if self.store is not None:
                self.store.put(item.content_sha, v)
        if tripped:
            self._stop_run(
                JudgeError(
                    f"claude CLI failed {MAX_CONSECUTIVE_FAILURES} calls in a row "
                    f"(last: {v.reason}); check `claude auth status` and the model id"
                )
            )
        return v

    def _batch(self, group: list[JudgeItem]) -> list[Verdict]:
        """One call for the group. Items the call did not answer validly fall back to single
        calls (:meth:`_one`, which retries once more and then stores an unscored verdict)."""
        if self._stop.is_set():
            return []
        text, local = batch_user_text(group)
        batch_id = "b" + secrets.token_hex(6)
        started = time.time_ns()
        argv = build_argv(
            self.spec,
            self._batch_system_file,
            self.claude,
            batch_schema(self.spec.canonical_schema()),
        )
        try:
            extra = TIMEOUT_PER_EXTRA_ITEM_S * (len(group) - 1)
            out = self._invoke(argv, text, BatchOut, self.timeout_s + extra)
        except JudgeError as exc:
            self._stop_run(exc)
            return []
        if out.kind != "ok":  # a failed call is a real call: trace it before any early return
            self._note_batch_issue(batch_id, group, out, 0, started)
        if out.kind != "ok" and self._stop.is_set():  # an ok answer is kept, as in _one
            return []
        if out.kind == "limit":
            self._stop_run(_limit_error(out.reset))
            return []
        if out.kind == "auth":
            self._stop_run(JudgeAuthError(f"claude is not logged in or missing: {LOGIN_HINT}"))
            return []
        raw = (out.payload or {}).get("verdicts", []) if out.kind == "ok" else []
        good = pick_verdicts(raw, local, self.spec.output_model)
        log.info("judge: batch of %d: %d valid, rest to single calls", len(group), len(good))
        if out.kind == "ok" and len(good) < len(group):
            self._note_batch_issue(batch_id, group, out, len(good), started)
        verdicts = self._batch_verdicts(local, good, out, started, batch_id)
        redo = len(local) - len(good)
        with self._lock:
            self._stats += CallStats(fallback_items=redo)
        for lid, item in local.items():
            if lid not in good and not self._stop.is_set():
                v = self._one(item)
                if v is not None:
                    verdicts.append(v)
        return verdicts

    def _note_batch_issue(
        self, batch_id: str, group: Sequence[JudgeItem], out: CliOutcome, valid: int, started: int
    ) -> None:
        """Tell the observer about a batch call that failed or answered only some items."""
        if self.observer is not None:
            self.observer.record_batch_issue(
                batch_id,
                group,
                out.detail or out.kind,
                valid,
                out.usage,
                start_ns=started,
                end_ns=time.time_ns(),
            )

    def _batch_verdicts(
        self,
        local: Mapping[str, JudgeItem],
        good: Mapping[str, dict[str, Any]],
        out: CliOutcome,
        started: int,
        batch_id: str | None = None,
    ) -> list[Verdict]:
        """Store the valid verdicts of a batch call, each with an even share of its usage.

        This is the per-item view. Call counts and total usage come from :meth:`call_stats`,
        which also covers the share of items the call did not answer.
        """
        k = len(local)
        usages = dict(zip(local, split_usage(out.usage, k), strict=True))
        thinking = dict(zip(local, split_int(out.thinking_tokens, k), strict=True))
        verdicts: list[Verdict] = []
        for lid, payload in good.items():
            share = CliOutcome("ok", payload, usages[lid], thinking[lid])
            v = self._finish(local[lid], share, batch_size=k)
            if self.observer is not None:
                self.observer.record(
                    local[lid], v, start_ns=started, attempts=1, batch_id=batch_id, batch_size=k
                )
            verdicts.append(v)
        return verdicts

    def _unit(self, group: list[JudgeItem]) -> list[Verdict]:
        if len(group) == 1:
            v = self._one(group[0])
            return [] if v is None else [v]
        return self._batch(group)

    # -- run --------------------------------------------------------------------------------

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
        """One verdict per item (``mode`` is ignored: there is no batch API for the CLI).

        With ``spec.batch_size > 1`` pending items go out in deterministic batches, one call per
        batch (:func:`batch_groups`); items a batch does not answer validly are retried as single
        calls.

        Raises :class:`JudgeLimitReached` / :class:`JudgeAuthError` / :class:`JudgeError` when the
        run must stop; verdicts finished before that are already in the store.
        """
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
            "judge: claude_cli %d items, %d stored, %d to run",
            len(items),
            len(results),
            len(pending),
        )
        if not pending:
            return results
        with signals_as_interrupt():
            self.check_ready()
            self._stop.clear()
            self._stop_error = None
            self._failures = 0
            with self._lock:
                self._stats = CallStats()
            done = 0
            pool = ThreadPoolExecutor(max_workers=self.concurrency)
            groups = (
                batch_groups(pending, self.spec.batch_size, self.spec.digest())
                if self.spec.batch_size > 1
                else [[i] for i in pending]
            )
            try:
                futures = [pool.submit(self._unit, g) for g in groups]
                for fut in as_completed(futures):
                    got = fut.result()
                    for v in got:
                        results[v.custom_id] = v
                    before, done = done, done + len(got)
                    if done // 100 != before // 100:
                        log.info("judge: claude_cli %d/%d items finished", done, len(pending))
            except BaseException:  # Ctrl-C, SIGTERM or a bug: no new children, kill running ones
                self._stop.set()
                self._kill_children()
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            pool.shutdown(wait=True)
        if self._stop_error is not None:
            raise self._stop_error
        return results

    def cli_version(self) -> str:
        return self.info.version if self.info else "unknown"


def _limit_error(reset: str | None) -> JudgeLimitReached:
    when = f" Limit resets: {reset}." if reset else ""
    return JudgeLimitReached(
        f"Claude usage limit reached; progress is saved.{when} Re-run the same command after "
        "the reset to resume (finished turns are not scored again).",
        reset,
    )


def _kill_group(child: subprocess.Popen[str]) -> None:
    """SIGKILL the child's whole process group (it was started with ``start_new_session``).

    Skipped once the child has been reaped: its PID (and so its group id) may then belong to an
    unrelated process. Same check as :meth:`subprocess.Popen.send_signal`.
    """
    if child.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signal.SIGKILL)


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


@contextlib.contextmanager
def signals_as_interrupt() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP into ``KeyboardInterrupt`` for the duration of a run.

    So ``kill <pid>`` or a closed terminal stops the run the same way Ctrl-C does: no new calls,
    running children killed. Only the main thread may install handlers; elsewhere this is a no-op.
    The previous handlers are restored afterwards.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous: dict[signal.Signals, Any] = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        handler = signal.getsignal(sig)
        # Leave ignored signals alone (``nohup`` sets SIGHUP to SIG_IGN) and handlers set from C
        # (``getsignal`` returns None for those and they cannot be restored from Python).
        if handler is None or handler == signal.SIG_IGN:
            continue
        previous[sig] = handler
        signal.signal(sig, _raise_interrupt)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

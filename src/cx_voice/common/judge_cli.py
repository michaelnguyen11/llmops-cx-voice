"""``claude_cli`` judge backend: score turns through ``claude -p`` on the Claude subscription.

Task 1.5 follow-up (FR-D5). Same contract as :class:`cx_voice.common.judge.Judge`: a
:class:`JudgeSpec` plus :class:`JudgeItem` list gives ``dict[custom_id, Verdict]``, with the same
resumable :class:`JudgeStore` (a run can be started on one backend and finished on the other;
every stored verdict records its backend).

How one call runs (flags checked against ``claude --help``, version 2.1.337)
---------------------------------------------------------------------------
``claude -p --output-format json --json-schema <schema> --model M --system-prompt <rubric>
--effort low --tools "" --strict-mcp-config --setting-sources "" --disable-slash-commands
--no-session-persistence``; the prompt goes on stdin; the process runs in a neutral temp dir
with list argv (never a shell).

* **No ``--bare``.** Its help says auth is then strictly ``ANTHROPIC_API_KEY`` / ``apiKeyHelper``
  and OAuth (the subscription login) is never read.
* **Child env** drops ``ANTHROPIC_*`` (key, auth token, profile, base url), every ``CLAUDE*``
  variable (host session markers such as ``CLAUDECODE`` and ``CLAUDE_CODE_SIMPLE``, which turns
  on bare mode, and ``CLAUDE_CODE_USE_BEDROCK``/``_VERTEX``) except ``CLAUDE_CONFIG_DIR``. The
  CLI therefore uses the subscription login and cannot silently bill an API key.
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
* ``error`` / timeout: one retry, then an unscored *retryable* verdict (not stored, so the next
  run tries again). Ten failures in a row stop the run (``JudgeError``).

Privacy: logs carry counts and ids only; never prompts, never env values.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ValidationError

from cx_voice.common.judge import (
    CLI_BACKEND,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Mode,
    Usage,
    Verdict,
)

log = logging.getLogger(__name__)

CLAUDE_BIN = "claude"
DEFAULT_CONCURRENCY = 4
DEFAULT_TIMEOUT_S = 180.0
SECONDS_PER_CALL = 10.0
"""Assumed latency of one call, for the wall-time estimate only (a pilot measures the real one)."""
MAX_ATTEMPTS = 2
MAX_CONSECUTIVE_FAILURES = 10
MAX_ARG_CHARS = 100_000
"""Linux caps one argv string at 128 KiB; the rubric is passed as one."""
KEEP_VARS = frozenset({"CLAUDE_CONFIG_DIR"})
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
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")

OutcomeKind = Literal["ok", "limit", "auth", "malformed", "error"]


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
    """Env for ``claude``: no API credentials or host-session markers (see module docstring)."""
    env = {
        k: v
        for k, v in environ.items()
        if k in KEEP_VARS or not (k.startswith("ANTHROPIC_") or k.startswith("CLAUDE"))
    }
    env.update(extra)
    return env


def auth_mode_intended(environ: Mapping[str, str]) -> tuple[str, list[str]]:
    """``("subscription", [dropped variable names])``; names only, never values."""
    dropped = sorted(k for k in environ if k not in child_env(environ, {}))
    return "subscription", dropped


def build_argv(spec: JudgeSpec, claude: str = CLAUDE_BIN) -> list[str]:
    """Argument list for one scoring call (prompt on stdin). Never contains ``--bare``."""
    if len(spec.system) > MAX_ARG_CHARS:
        raise JudgeError("rubric is too large to pass as one command-line argument")
    return [
        claude,
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(spec.canonical_schema(), separators=(",", ":")),
        "--model",
        spec.model,
        "--system-prompt",
        spec.system,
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
    def __call__(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]: ...


def run_subprocess(
    argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
) -> subprocess.CompletedProcess[str]:
    """The only place that starts ``claude``: list argv, no shell, captured output."""
    return subprocess.run(  # noqa: S603
        list(argv),
        input=input,
        env=dict(env),
        cwd=cwd,
        timeout=timeout,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )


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
    return CliOutcome("error", usage=usage, detail=f"api_error:{api_error or 'unknown'}"[:80])


def _structured(envelope: Mapping[str, Any]) -> Any:
    """``structured_output`` if present, else the ``result`` text parsed as JSON."""
    if envelope.get("structured_output") is not None:
        return envelope["structured_output"]
    text = envelope.get("result")
    if not isinstance(text, str):
        raise ValueError("no result")
    return json.loads(_FENCE.sub("", text.strip()))


def parse_envelope(stdout: str, output_model: type[BaseModel]) -> CliOutcome:
    """Map the ``--output-format json`` result object to a :class:`CliOutcome`."""
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        return CliOutcome("malformed", detail="invalid_envelope")
    if not isinstance(envelope, dict):
        return CliOutcome("malformed", detail="invalid_envelope")
    usage, thinking = usage_from_envelope(envelope)
    if envelope.get("is_error"):
        return _classify_error(envelope, usage)
    if str(envelope.get("subtype", "")).startswith("error_max_structured"):
        return CliOutcome("malformed", usage=usage, detail="structured_output_retries")
    try:
        parsed = output_model.model_validate(_structured(envelope))
    except (ValueError, TypeError, ValidationError):  # JSONDecodeError is a ValueError
        return CliOutcome(
            "malformed", usage=usage, thinking_tokens=thinking, detail="schema_invalid"
        )
    return CliOutcome("ok", parsed.model_dump(mode="json"), usage, thinking)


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

    @property
    def wall_seconds(self) -> float:
        return self.n_calls * self.seconds_per_call / max(self.concurrency, 1)

    def describe(self) -> str:
        hours = self.wall_seconds / 3600.0
        return (
            f"claude_cli: subscription, no API charge; {self.n_calls} calls; expected wall time "
            f"~{hours:.1f} h at {self.concurrency}-way concurrency (assumed "
            f"{self.seconds_per_call:g} s/call; a --score-limit pilot measures it). A large run "
            "can span several usage-limit windows and resumes where it stopped."
        )


def estimate_cli_run(
    n_calls: int, concurrency: int = DEFAULT_CONCURRENCY, seconds_per_call: float = SECONDS_PER_CALL
) -> CliEstimate:
    return CliEstimate(n_calls, concurrency, seconds_per_call)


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
        runner: Runner = run_subprocess,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        if concurrency < 1:
            raise JudgeError("concurrency must be >= 1")
        self.spec = spec
        self.store = store
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        self.claude = claude
        self._runner = runner
        self._environ = environ if environ is not None else os.environ
        self._tmp = tempfile.TemporaryDirectory(prefix="cxv-claude-")  # neutral cwd, not the repo
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stop_error: JudgeError | None = None
        self._failures = 0
        self.info: CliInfo | None = None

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

    def check_ready(self) -> CliInfo:
        """Fail fast unless ``claude`` runs and is logged in; logs the auth mode, no values."""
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
        if re.sub(r"[^a-z]", "", method.lower()) in {"apikey", "apikeyhelper"}:
            log.warning(
                "judge: claude auth method is an API key (%s), not the subscription", method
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
        try:
            proc = self._runner(
                build_argv(self.spec, self.claude),
                input=item.user_text,
                env=child_env(self._environ),
                cwd=self._tmp.name,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            return CliOutcome("error", detail="timeout")
        except FileNotFoundError:
            return CliOutcome("auth", detail="claude_missing")
        out = parse_envelope(proc.stdout or "", self.spec.output_model)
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
        for _ in range(MAX_ATTEMPTS):
            if self._stop.is_set():
                return None
            out = self._call(item)
            if out.kind in ("ok", "limit", "auth"):
                break
        if out.kind == "limit":
            self._stop_run(_limit_error(out.reset))
            return None
        if out.kind == "auth":
            self._stop_run(JudgeAuthError(f"claude is not logged in or missing: {LOGIN_HINT}"))
            return None
        return self._finish(item, out)

    def _finish(self, item: JudgeItem, out: CliOutcome) -> Verdict:
        scored = out.kind == "ok"
        v = Verdict(
            item.custom_id,
            out.payload,
            None if scored else ("invalid_output" if out.kind == "malformed" else out.detail),
            out.usage,
            batch=False,
            retryable=out.kind == "error",
            backend=CLI_BACKEND,
            thinking_tokens=out.thinking_tokens,
        )
        with self._lock:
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

    # -- run --------------------------------------------------------------------------------

    def run(self, items: Sequence[JudgeItem], *, mode: Mode = "batch") -> dict[str, Verdict]:
        """One verdict per item (``mode`` is ignored: there is no batch API for the CLI).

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
        self.check_ready()
        self._stop.clear()
        self._stop_error = None
        self._failures = 0
        done = 0
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures = [pool.submit(self._one, i) for i in pending]
            for fut in as_completed(futures):
                v = fut.result()
                if v is not None:
                    results[v.custom_id] = v
                done += 1
                if done % 100 == 0:
                    log.info("judge: claude_cli %d/%d calls finished", done, len(pending))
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

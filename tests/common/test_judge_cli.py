"""The claude_cli judge backend (task 1.5 follow-up). No real ``claude`` call: a fake runner."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from cx_voice.common import judge_cli
from cx_voice.common.judge import (
    CLI_BACKEND,
    Judge,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Usage,
    Verdict,
    cli_usage,
    total_usage,
)
from cx_voice.common.judge_cli import (
    ClaudeCliJudge,
    JudgeAuthError,
    JudgeLimitReached,
    build_argv,
    child_env,
    estimate_cli_run,
    parse_envelope,
)

SCHEMA = {
    "type": "object",
    "required": ["score", "flags"],
    "properties": {"score": {"type": "number"}, "flags": {"type": "array", "items": {}}},
    "additionalProperties": False,
}
GOOD = {"score": 0.8, "flags": []}


class Out(BaseModel):
    score: float = Field(ge=0, le=1)
    flags: list[str]


MODEL = "claude-opus-5-5"


def spec() -> JudgeSpec:
    return JudgeSpec(MODEL, "RUBRIC TEXT", SCHEMA, Out)


def items(n: int = 3) -> list[JudgeItem]:
    return [JudgeItem(f"t{i}", f"<context>c{i}</context>") for i in range(n)]


def envelope(**kw: Any) -> str:
    base: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "structured_output": GOOD,
        "result": "",
        "usage": {
            "input_tokens": 10,
            "cache_read_input_tokens": 4,
            "cache_creation_input_tokens": 2,
            "output_tokens": 30,
            "output_tokens_details": {"thinking_tokens": 7},
        },
    }
    base.update(kw)
    return json.dumps(base)


def proc(stdout: str, code: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, stdout, "")


class FakeRunner:
    """Scripted ``claude``: ``--version``, ``auth status`` and scoring calls."""

    def __init__(
        self,
        replies: Sequence[Any] = (),
        logged_in: bool = True,
        auth_method: str = "claude.ai",
        provider: str | None = "firstParty",
    ) -> None:
        self.replies = list(replies)
        self.logged_in = logged_in
        self.auth_method = auth_method
        self.provider = provider
        self.calls: list[dict[str, Any]] = []
        self.scoring_calls = 0

    def __call__(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append({"argv": list(argv), "input": input, "env": dict(env), "cwd": cwd})
        if argv[1] == "--version":
            return proc("2.1.337 (Claude Code)\n")
        if argv[1:3] == ["auth", "status"]:
            body: dict[str, Any] = {"loggedIn": self.logged_in, "authMethod": self.auth_method}
            if self.provider is not None:
                body["apiProvider"] = self.provider
            return proc(json.dumps(body), 0 if self.logged_in else 1)
        self.scoring_calls += 1
        reply = self.replies.pop(0) if self.replies else envelope()
        if isinstance(reply, BaseException):
            raise reply
        return proc(reply)

    def scoring(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["argv"][1] == "-p"]


@pytest.fixture(autouse=True)
def _on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_cli.shutil, "which", lambda name: f"/usr/bin/{name}")


def make(runner: FakeRunner, store: JudgeStore | None = None, **kw: Any) -> ClaudeCliJudge:
    env = {"PATH": "/usr/bin", "HOME": "/home/u"}
    return ClaudeCliJudge(
        spec(), store=store, runner=runner, concurrency=kw.pop("concurrency", 1), environ=env, **kw
    )


# --- argv, env, cwd, stdin ------------------------------------------------------------------


def test_argv_shape_has_no_bare_and_is_a_list() -> None:
    argv = build_argv(spec(), "/tmp/x/system-prompt.md")
    assert isinstance(argv, list) and argv[:2] == ["claude", "-p"]
    assert "--bare" not in argv
    pairs = {argv[i]: argv[i + 1] for i, a in enumerate(argv[:-1]) if a.startswith("--")}
    assert pairs["--output-format"] == "json"
    assert pairs["--model"] == "claude-opus-5-5"
    assert pairs["--system-prompt-file"] == "/tmp/x/system-prompt.md"
    assert "--system-prompt" not in argv and "RUBRIC TEXT" not in argv
    assert pairs["--effort"] == "low"
    assert pairs["--tools"] == "" and pairs["--setting-sources"] == ""
    assert json.loads(pairs["--json-schema"]) == SCHEMA
    for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
        assert flag in argv


def test_rubric_goes_to_a_file_in_the_temp_cwd_whatever_its_size() -> None:
    big = JudgeSpec("m", "x" * 300_000, SCHEMA, Out)
    runner = FakeRunner()
    judge = ClaudeCliJudge(big, runner=runner, environ={})  # keeps the temp dir alive
    judge.run(items(1))
    argv = runner.scoring()[0]["argv"]
    path = Path(argv[argv.index("--system-prompt-file") + 1])
    assert path.parent == Path(runner.scoring()[0]["cwd"]) and path.stat().st_size == 300_000
    assert all(len(a) < 100_000 for a in argv)


def test_child_env_scrubs_credentials_and_host_markers() -> None:
    environ = {
        "PATH": "/bin",
        "HOME": "/h",
        "ANTHROPIC_API_KEY": "sk-secret",
        "ANTHROPIC_AUTH_TOKEN": "tok",
        "ANTHROPIC_PROFILE": "p",
        "ANTHROPIC_BASE_URL": "http://x",
        "CLAUDECODE": "1",
        "CLAUDE_CODE_SIMPLE": "1",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CONFIG_DIR": "/cfg",
        "MLFLOW_TRACKING_PASSWORD": "mlflow-secret",
        "MLFLOW_TRACKING_URI": "http://x",
        "HF_TOKEN": "hf_secret",
        "LC_ALL": "C",
        "XDG_CONFIG_HOME": "/xdg",
        "HTTPS_PROXY": "http://proxy",
        "NODE_EXTRA_CA_CERTS": "/ca.pem",
    }
    env = child_env(environ)
    assert not [k for k in env if k.startswith("MLFLOW_")] and "HF_TOKEN" not in env
    assert env["LC_ALL"] == "C" and env["XDG_CONFIG_HOME"] == "/xdg"
    assert env["HTTPS_PROXY"] == "http://proxy" and env["NODE_EXTRA_CA_CERTS"] == "/ca.pem"
    assert "hf_secret" not in json.dumps(env)
    assert not [k for k in env if k.startswith("ANTHROPIC_")]
    assert "CLAUDECODE" not in env and "CLAUDE_CODE_SIMPLE" not in env
    assert "CLAUDE_CODE_USE_BEDROCK" not in env
    assert env["CLAUDE_CONFIG_DIR"] == "/cfg" and env["PATH"] == "/bin"
    assert env["MAX_THINKING_TOKENS"] == "0" and env["CLAUDE_CODE_DISABLE_THINKING"] == "1"
    assert "sk-secret" not in json.dumps(env)


def test_call_uses_stdin_neutral_cwd_and_scrubbed_env() -> None:
    runner = FakeRunner()
    judge = ClaudeCliJudge(
        spec(),
        runner=runner,
        concurrency=1,
        environ={"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-secret"},
    )
    judge.run(items(1))
    call = runner.scoring()[0]
    assert call["input"] == "<context>c0</context>"
    assert call["cwd"] != str(Path.cwd()) and "cxv-claude-" in call["cwd"]
    for c in runner.calls:  # the preflight calls are scrubbed too
        assert "ANTHROPIC_API_KEY" not in c["env"]


def test_default_runner_uses_list_argv_no_shell_own_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    class FakePopen:
        pid = 4242
        returncode = 0

        def __init__(self, argv: Any, **kw: Any) -> None:
            seen.update(argv=argv, **kw)

        def communicate(self, input: str | None = None, timeout: float | None = None) -> Any:
            return "{}", ""

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    judge = ClaudeCliJudge(spec(), environ={})
    judge._run_tracked(["claude", "-p"], input="x", env={}, cwd="/tmp", timeout=5)
    assert seen["shell"] is False and seen["argv"] == ["claude", "-p"]
    assert seen["start_new_session"] is True and not judge._children


# --- envelope parsing -----------------------------------------------------------------------


def test_parse_structured_output_and_usage() -> None:
    out = parse_envelope(envelope(), Out, MODEL)
    assert out.kind == "ok" and out.payload == GOOD
    assert out.usage == Usage(10, 4, 2, 30) and out.thinking_tokens == 7


def test_parse_result_text_fallback_with_code_fence() -> None:
    text = "```json\n" + json.dumps(GOOD) + "\n```"
    out = parse_envelope(envelope(structured_output=None, result=text), Out, MODEL)
    assert out.kind == "ok" and out.payload == GOOD


@pytest.mark.parametrize(
    "stdout",
    [
        "not json",
        "[]",
        envelope(structured_output={"score": 3, "flags": []}),
        envelope(structured_output=None, result="prose"),
        envelope(subtype="error_max_structured_output_retries", structured_output=None),
    ],
)
def test_parse_malformed(stdout: str) -> None:
    assert parse_envelope(stdout, Out, MODEL).kind == "malformed"


@pytest.mark.parametrize(
    ("stdout", "reason"),
    [
        ("not json", "invalid_json"),
        (envelope(structured_output=None, result="prose"), "invalid_json"),
        (envelope(structured_output=None, result=""), "no_text_block"),
        (envelope(structured_output={"score": 3, "flags": []}), "schema_invalid"),
        (envelope(subtype="error_max_structured_output_retries"), "schema_invalid"),
    ],
)
def test_unscored_reasons_match_the_api_path(stdout: str, reason: str) -> None:
    assert parse_envelope(stdout, Out, MODEL).detail == reason


def test_parse_error_states() -> None:
    login = envelope(is_error=True, api_error="no_credential", result="Not logged in")
    assert parse_envelope(login, Out, MODEL).kind == "auth"
    limit = envelope(is_error=True, result="You've hit your limit · resets 3:00pm (UTC)")
    out = parse_envelope(limit, Out, MODEL)
    assert out.kind == "limit" and out.reset is not None and "3:00pm" in out.reset
    rate = envelope(is_error=True, api_error="rate_limit", result="")
    assert parse_envelope(rate, Out, MODEL).kind == "limit"
    other = envelope(is_error=True, api_error="server", result="boom")
    assert parse_envelope(other, Out, MODEL).kind == "error"


# --- the model that answered ------------------------------------------------------------------


def used(*models: str, **kw: Any) -> str:
    """An envelope whose ``modelUsage`` names ``models`` (CLI 2.1.357 has one key, the full id)."""
    return envelope(modelUsage={m: {"inputTokens": 1} for m in models}, **kw)


@pytest.mark.parametrize("name", [MODEL, MODEL + "-20260301", MODEL + "[1m]", "claude-opus-5.5"])
def test_the_requested_model_is_accepted(name: str) -> None:
    assert parse_envelope(used(name), Out, MODEL, require_model=True).kind == "ok"
    assert parse_envelope(used(MODEL), Out, name, require_model=True).kind == "ok"


@pytest.mark.parametrize(
    "names", [("claude-sonnet-5-6",), (MODEL, "claude-haiku-5"), ("claude-opus-5",)]
)
@pytest.mark.parametrize("strict", [False, True])
def test_another_model_is_no_verdict(names: tuple[str, ...], strict: bool) -> None:
    good = parse_envelope(used(*names), Out, MODEL, require_model=strict)
    assert (good.kind, good.detail, good.payload) == ("error", "wrong_model", None)
    assert good.usage.output_tokens == 30  # the call is still counted
    bad_schema = used(*names, structured_output={"score": 3})
    assert parse_envelope(bad_schema, Out, MODEL, require_model=strict).detail == "wrong_model"
    refusal = used(*names, stop_reason="refusal")
    assert parse_envelope(refusal, Out, MODEL, require_model=strict).detail == "wrong_model"


@pytest.mark.parametrize("extra", [{}, {"modelUsage": {}}, {"modelUsage": None}])
def test_an_answer_that_names_no_model(extra: dict[str, Any]) -> None:
    strict = parse_envelope(envelope(**extra), Out, MODEL, require_model=True)
    assert (strict.kind, strict.detail) == ("error", "model_unknown")
    assert parse_envelope(envelope(**extra), Out, MODEL).kind == "ok"  # the data scorer
    refusal = envelope(stop_reason="refusal", **extra)
    assert parse_envelope(refusal, Out, MODEL, require_model=True).kind == "refused"


def test_an_alias_is_not_compared_and_strict_judges_refuse_it() -> None:
    assert parse_envelope(used(MODEL), Out, "opus").kind == "ok"
    alias = JudgeSpec("opus", "RUBRIC TEXT", SCHEMA, Out)
    ClaudeCliJudge(alias, runner=FakeRunner(), environ={})
    with pytest.raises(JudgeError, match="full model id"):
        ClaudeCliJudge(alias, runner=FakeRunner(), environ={}, require_model=True)


def test_wrong_model_is_retried_once_and_never_stored(tmp_path: Path) -> None:
    store = JudgeStore(tmp_path / "run", spec())
    other = used("claude-sonnet-5-6")
    runner = FakeRunner([other, other, other, used(MODEL)])
    v = make(runner, store, require_model=True).run(items(2))
    assert v["t0"].reason == "wrong_model" and v["t0"].retryable and v["t0"].payload is None
    assert v["t1"].scored and runner.scoring_calls == 4
    assert store.get(items(2)[0]) is None and store.get(items(2)[1]) is not None


def test_gate_and_label_judges_require_the_model_and_the_data_scorer_does_not(
    tmp_path: Path,
) -> None:
    from cx_voice.common.config import JudgeConfig, ScoreConfig
    from cx_voice.data import score
    from cx_voice.eval import grounded_l2, select_l2

    cfg = JudgeConfig(backend=CLI_BACKEND, model=MODEL)
    for judge in (
        select_l2.make_judge(cfg, tmp_path),
        grounded_l2.make_grounded_judge(cfg, tmp_path),
    ):
        assert isinstance(judge, ClaudeCliJudge) and judge.require_model
    data = score.make_judge(ScoreConfig(judge=cfg), tmp_path / "score")
    assert isinstance(data, ClaudeCliJudge) and not data.require_model


# --- run: retries, unscored, stop states ------------------------------------------------------


def test_run_scores_and_records_backend_and_thinking() -> None:
    v = make(FakeRunner()).run(items(2))
    assert {x.backend for x in v.values()} == {CLI_BACKEND}
    assert all(x.scored and not x.batch and x.thinking_tokens == 7 for x in v.values())
    usage, calls, thinking = cli_usage(v.values())
    assert calls == 2 and thinking == 14 and usage.output_tokens == 60
    assert total_usage(v.values()) == (Usage(), Usage())  # no API price for the subscription


def test_malformed_then_ok_is_retried_once() -> None:
    runner = FakeRunner(["garbage", envelope()])
    v = make(runner).run(items(1))
    assert v["t0"].scored and runner.scoring_calls == 2


def test_malformed_twice_is_unscored_and_stored(tmp_path: Path) -> None:
    store = JudgeStore(tmp_path / "run", spec())
    runner = FakeRunner(["garbage", "garbage"])
    v = make(runner, store).run(items(1))
    assert not v["t0"].scored and v["t0"].reason == "invalid_json" and not v["t0"].retryable
    assert runner.scoring_calls == 2
    runner2 = FakeRunner()
    again = make(runner2, JudgeStore(tmp_path / "run", spec())).run(items(1))
    assert runner2.scoring_calls == 0 and again["t0"].reason == "invalid_json"


def test_timeout_retries_then_retryable_and_not_stored(tmp_path: Path) -> None:
    store = JudgeStore(tmp_path / "run", spec())
    boom = subprocess.TimeoutExpired("claude", 1)
    runner = FakeRunner([boom, boom])
    v = make(runner, store).run(items(1))
    assert v["t0"].retryable and v["t0"].reason == "timeout" and runner.scoring_calls == 2
    assert store.get(items(1)[0]) is None


def test_usage_limit_stops_cleanly_and_resumes(tmp_path: Path) -> None:
    store = JudgeStore(tmp_path / "run", spec())
    limit = envelope(is_error=True, result="You've hit your limit · resets 7pm")
    runner = FakeRunner([envelope(), limit])
    with pytest.raises(JudgeLimitReached) as exc:
        make(runner, store).run(items(4))
    assert exc.value.reset == "7pm" and "Re-run" in str(exc.value) and "7pm" in str(exc.value)
    assert runner.scoring_calls == 2  # one done, one limited, the rest never sent
    runner2 = FakeRunner()
    v = make(runner2, JudgeStore(tmp_path / "run", spec())).run(items(4))
    assert runner2.scoring_calls == 3 and all(x.scored for x in v.values())


def test_not_logged_in_mid_run_fails_fast() -> None:
    bad = envelope(is_error=True, api_error="authentication_failed", result="Please run /login")
    with pytest.raises(JudgeAuthError, match="/login"):
        make(FakeRunner([bad])).run(items(3))


def test_claude_missing_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_cli.shutil, "which", lambda name: None)
    with pytest.raises(JudgeAuthError, match="PATH.*login"):
        make(FakeRunner()).run(items(1))


def test_not_logged_in_preflight_fails_fast() -> None:
    runner = FakeRunner(logged_in=False)
    with pytest.raises(JudgeAuthError, match="/login"):
        make(runner).check_ready()
    assert runner.scoring_calls == 0


@pytest.mark.parametrize(
    ("method", "provider"),
    [
        ("api_key", "firstParty"),
        ("api_key_helper", "firstParty"),
        ("oauth_token", "firstParty"),
        ("none", "firstParty"),
        ("claude.ai", "third_party"),
        ("claude.ai", "bedrock"),
    ],
)
def test_preflight_refuses_anything_that_is_not_a_subscription_login(
    method: str, provider: str
) -> None:
    runner = FakeRunner(auth_method=method, provider=provider)
    with pytest.raises(JudgeAuthError, match="subscription") as exc:
        make(runner).check_ready()
    assert "/login" in str(exc.value) and runner.scoring_calls == 0
    with pytest.raises(JudgeAuthError):
        make(runner).run(items(1))  # run() preflights too: no scoring call is made
    assert runner.scoring_calls == 0


def test_preflight_accepts_subscription_with_or_without_provider_field() -> None:
    assert make(FakeRunner(provider=None)).check_ready().auth_method == "claude.ai"
    assert make(FakeRunner(provider="firstParty")).check_ready().auth_method == "claude.ai"


def test_auth_status_runs_with_the_scoring_isolation() -> None:
    runner = FakeRunner()
    judge = ClaudeCliJudge(
        spec(), runner=runner, environ={"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "k"}
    )
    judge.run(items(1))
    status = next(c for c in runner.calls if c["argv"][1:3] == ["auth", "status"])
    scoring = runner.scoring()[0]
    assert status["env"] == scoring["env"] and status["cwd"] == scoring["cwd"]
    assert "ANTHROPIC_API_KEY" not in status["env"]


def test_spawn_oserror_fails_fast_without_retrying() -> None:
    runner = FakeRunner([PermissionError("denied")] * 10)
    with pytest.raises(JudgeError, match="cannot start"):
        make(runner).run(items(5))
    assert runner.scoring_calls == 1


def test_interrupt_starts_no_new_calls_and_returns_promptly() -> None:
    starts: list[float] = []
    lock = threading.Lock()

    def slow(
        argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if argv[1] == "--version":
            return proc("2.1.337")
        if argv[1] == "auth":
            return proc(json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))
        with lock:
            starts.append(time.monotonic())
        time.sleep(0.2)
        return proc(envelope())

    judge = ClaudeCliJudge(spec(), runner=slow, concurrency=4, environ={})

    def boom(*_: Any) -> None:
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGALRM, boom)
    t0 = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        with pytest.raises(KeyboardInterrupt):
            judge.run([JudgeItem(f"i{n}", f"t{n}") for n in range(80)])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5  # in-flight calls finish (0.2 s); the 76 queued ones never start
    assert sum(1 for t in starts if t > t0 + 0.5 + 0.05) == 0
    assert len(starts) < 20


class _Child:
    pid = 7


def test_interrupt_kills_tracked_children(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[int] = []
    monkeypatch.setattr(judge_cli, "_kill_group", lambda child: killed.append(child.pid))
    judge = ClaudeCliJudge(spec(), runner=FakeRunner(), environ={})
    fake = _Child()
    judge._children.add(fake)  # type: ignore[arg-type]
    judge._kill_children()
    assert killed == [7]


def test_preflight_reports_version_and_auth_method() -> None:
    info = make(FakeRunner()).check_ready()
    assert info.version == "2.1.337" and info.auth_method == "claude.ai"


def test_consecutive_failures_stop_the_run() -> None:
    runner = FakeRunner(["x"] * 100)
    with pytest.raises(JudgeError, match="in a row"):
        make(runner).run(items(30))
    assert runner.scoring_calls < 30 * 2


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(JudgeError, match="duplicate"):
        make(FakeRunner()).run([JudgeItem("a", "x"), JudgeItem("a", "y")])


def test_concurrent_run_scores_every_item() -> None:
    v = make(FakeRunner(), concurrency=4).run(items(20))
    assert len(v) == 20 and all(x.scored for x in v.values())


# --- store: backend recorded, resume across backends ------------------------------------------


def test_store_records_backend_and_legacy_rows_default_to_anthropic(tmp_path: Path) -> None:
    root = tmp_path / "run"
    store = JudgeStore(root, spec())
    make(FakeRunner(), store).run(items(1))
    row = json.loads((root / "verdicts.jsonl").read_text().splitlines()[0])
    assert row["backend"] == CLI_BACKEND and row["thinking_tokens"] == 7
    legacy = {k: v for k, v in row.items() if k not in ("backend", "thinking_tokens")}
    (root / "verdicts.jsonl").write_text(json.dumps(legacy) + "\n")
    got = JudgeStore(root, spec()).get(items(1)[0])
    assert got is not None and got.backend == "anthropic"


def test_resume_across_backends_both_ways(tmp_path: Path) -> None:
    root = tmp_path / "run"
    api = JudgeStore(root, spec())
    api.put(items(2)[0].content_sha, Verdict("t0", GOOD, None, Usage(1, 0, 0, 1), True))
    runner = FakeRunner()
    v = make(runner, JudgeStore(root, spec())).run(items(2))
    assert runner.scoring_calls == 1  # t0 came from the API verdict
    assert v["t0"].backend == "anthropic" and v["t1"].backend == CLI_BACKEND
    # the Anthropic judge sees both as stored (no client call is made)
    both = Judge(None, spec(), store=JudgeStore(root, spec())).run(items(2))  # type: ignore[arg-type]
    assert {x.backend for x in both.values()} == {"anthropic", CLI_BACKEND}


# --- estimate ---------------------------------------------------------------------------------


def test_estimate_says_subscription_calls_and_wall_time() -> None:
    text = estimate_cli_run(50_000, 4).describe()
    assert "subscription, no API charge" in text and "50000 calls" in text and "34.7 h" in text


def test_settings_read_cli_knobs() -> None:
    from cx_voice.common.env import load_settings

    env = {
        "CXV_JOB_ID": "j",  # skip the repo .env
        "HF_TOKEN": "t",
        "HF_ORG": "o",
        "MLFLOW_TRACKING_URI": "http://h",
        "CXV_JUDGE_CONCURRENCY": "6",
        "CXV_CLAUDE_TIMEOUT_S": "30",
        "CXV_CLAUDE_BIN": "/opt/claude",
    }
    s = load_settings(environ=env)
    got = (s.cxv_judge_concurrency, s.cxv_claude_timeout_s, s.cxv_claude_bin)
    assert got == (6, 30.0, "/opt/claude")
    assert load_settings(environ={**env, "CXV_JUDGE_CONCURRENCY": ""}).cxv_judge_concurrency == 4


def test_real_child_process_group_is_killed_on_interrupt() -> None:
    judge = ClaudeCliJudge(spec(), environ={})
    box: list[subprocess.CompletedProcess[str]] = []
    t = threading.Thread(
        target=lambda: box.append(
            judge._run_tracked(
                ["sh", "-c", "sleep 30 & wait"], input="", env={}, cwd="/tmp", timeout=60
            )
        )
    )
    t0 = time.monotonic()
    t.start()
    while not judge._children and time.monotonic() - t0 < 5:
        time.sleep(0.01)
    judge._kill_children()
    t.join(5)
    assert not t.is_alive() and time.monotonic() - t0 < 5
    assert box[0].returncode != 0 and not judge._children


class _ReapedChild:
    pid = 424242

    def poll(self) -> int:
        return 0


def test_kill_group_skips_a_reaped_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reaped child's PID may already belong to another process: never signal it."""
    calls: list[int] = []
    monkeypatch.setattr(judge_cli.os, "killpg", lambda pid, sig: calls.append(pid))
    judge_cli._kill_group(_ReapedChild())  # type: ignore[arg-type]
    assert calls == []


def test_sigterm_stops_the_run_like_ctrl_c_and_restores_handlers() -> None:
    starts: list[float] = []
    lock = threading.Lock()

    def slow(
        argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if argv[1] == "--version":
            return proc("2.1.337")
        if argv[1] == "auth":
            return proc(json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))
        with lock:
            starts.append(time.monotonic())
        time.sleep(0.2)
        return proc(envelope())

    judge = ClaudeCliJudge(spec(), runner=slow, concurrency=4, environ={})
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP))
    sent: list[float] = []

    def send() -> None:
        sent.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGTERM)

    timer = threading.Timer(0.5, send)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            judge.run([JudgeItem(f"i{n}", f"t{n}") for n in range(80)])
    finally:
        timer.cancel()
    assert time.monotonic() - sent[0] < 1.0
    assert sum(1 for t in starts if t > sent[0] + 0.05) == 0
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)) == before


def test_ignored_sighup_stays_ignored_under_nohup() -> None:
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with judge_cli.signals_as_interrupt():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is judge_cli._raise_interrupt
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, old)


def test_interrupt_while_waiting_on_a_child_kills_it() -> None:
    """Covers the preflight calls too: they go through the same tracked runner."""
    judge = ClaudeCliJudge(spec(), environ={})
    marker = "sleep 31.4159"

    def boom(*_: Any) -> None:
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGALRM, boom)
    signal.setitimer(signal.ITIMER_REAL, 0.3)
    t0 = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            judge._run_tracked(["sh", "-c", marker], input="", env={}, cwd="/tmp", timeout=60)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert time.monotonic() - t0 < 5 and not judge._children
    left = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True, check=False)
    assert left.returncode == 1, left.stdout


def test_settings_reject_bad_redact_workers() -> None:
    from cx_voice.common.env import SettingsError, load_settings

    env = {"CXV_JOB_ID": "j", "HF_TOKEN": "t", "HF_ORG": "o", "MLFLOW_TRACKING_URI": "http://h"}
    for bad in ("0", "-2", "many"):
        with pytest.raises(SettingsError, match="CXV_REDACT_WORKERS"):
            load_settings(environ={**env, "CXV_REDACT_WORKERS": bad})

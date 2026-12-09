"""The claude_cli judge backend (task 1.5 follow-up). No real ``claude`` call: a fake runner."""

from __future__ import annotations

import json
import subprocess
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


def spec() -> JudgeSpec:
    return JudgeSpec("claude-opus-5-5", "RUBRIC TEXT", SCHEMA, Out)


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

    def __init__(self, replies: Sequence[Any] = (), logged_in: bool = True) -> None:
        self.replies = list(replies)
        self.logged_in = logged_in
        self.calls: list[dict[str, Any]] = []
        self.scoring_calls = 0

    def __call__(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append({"argv": list(argv), "input": input, "env": dict(env), "cwd": cwd})
        if argv[1] == "--version":
            return proc("2.1.337 (Claude Code)\n")
        if argv[1:3] == ["auth", "status"]:
            body = {"loggedIn": self.logged_in, "authMethod": "claude.ai"}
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
    argv = build_argv(spec())
    assert isinstance(argv, list) and argv[:2] == ["claude", "-p"]
    assert "--bare" not in argv
    pairs = {argv[i]: argv[i + 1] for i, a in enumerate(argv[:-1]) if a.startswith("--")}
    assert pairs["--output-format"] == "json"
    assert pairs["--model"] == "claude-opus-5-5"
    assert pairs["--system-prompt"] == "RUBRIC TEXT"
    assert pairs["--effort"] == "low"
    assert pairs["--tools"] == "" and pairs["--setting-sources"] == ""
    assert json.loads(pairs["--json-schema"]) == SCHEMA
    for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
        assert flag in argv


def test_argv_rejects_oversized_rubric() -> None:
    big = JudgeSpec("m", "x" * 200_000, SCHEMA, Out)
    with pytest.raises(JudgeError, match="too large"):
        build_argv(big)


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
    }
    env = child_env(environ)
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


def test_run_subprocess_never_uses_a_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(argv: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
        seen.update(argv=argv, **kw)
        return proc("{}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    judge_cli.run_subprocess(["claude", "-p"], input="x", env={}, cwd="/tmp", timeout=5)
    assert seen["shell"] is False and seen["argv"] == ["claude", "-p"] and seen["timeout"] == 5


# --- envelope parsing -----------------------------------------------------------------------


def test_parse_structured_output_and_usage() -> None:
    out = parse_envelope(envelope(), Out)
    assert out.kind == "ok" and out.payload == GOOD
    assert out.usage == Usage(10, 4, 2, 30) and out.thinking_tokens == 7


def test_parse_result_text_fallback_with_code_fence() -> None:
    text = "```json\n" + json.dumps(GOOD) + "\n```"
    out = parse_envelope(envelope(structured_output=None, result=text), Out)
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
    assert parse_envelope(stdout, Out).kind == "malformed"


def test_parse_error_states() -> None:
    login = envelope(is_error=True, api_error="no_credential", result="Not logged in")
    assert parse_envelope(login, Out).kind == "auth"
    limit = envelope(is_error=True, result="You've hit your limit · resets 3:00pm (UTC)")
    out = parse_envelope(limit, Out)
    assert out.kind == "limit" and out.reset is not None and "3:00pm" in out.reset
    rate = envelope(is_error=True, api_error="rate_limit", result="")
    assert parse_envelope(rate, Out).kind == "limit"
    other = envelope(is_error=True, api_error="server", result="boom")
    assert parse_envelope(other, Out).kind == "error"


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
    assert not v["t0"].scored and v["t0"].reason == "invalid_output" and not v["t0"].retryable
    assert runner.scoring_calls == 2
    runner2 = FakeRunner()
    again = make(runner2, JudgeStore(tmp_path / "run", spec())).run(items(1))
    assert runner2.scoring_calls == 0 and again["t0"].reason == "invalid_output"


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

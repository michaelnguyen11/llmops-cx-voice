"""Judge observer metrics and traces count real calls (task 1.5 tracking). Fake runner only."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from cx_voice.common import judge_cli
from cx_voice.common.judge import JudgeItem, JudgeSpec, JudgeStore
from cx_voice.common.judge_cli import CallStats, ClaudeCliJudge
from cx_voice.common.judge_trace import BATCH_TRACE_NAME, TRACE_NAME, JudgeObserver

SCHEMA = {
    "type": "object",
    "required": ["score", "flags"],
    "properties": {"score": {"type": "number"}, "flags": {"type": "array", "items": {}}},
    "additionalProperties": False,
}
SLEEP_S = 0.02


class Out(BaseModel):
    score: float = Field(ge=0, le=1)
    flags: list[str]


def envelope(**kw: Any) -> str:
    base: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "structured_output": {"score": 0.8, "flags": []},
        "result": "",
        "usage": {"input_tokens": 10, "output_tokens": 30},
    }
    base.update(kw)
    return json.dumps(base)


class Runner:
    """Answers version, auth and scoring; the first batched call can be malformed."""

    def __init__(self, bad_first_batch: bool = False) -> None:
        self.bad_first_batch = bad_first_batch
        self.scoring = 0

    def __call__(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        def done(out: str) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess([], 0, out, "")

        if argv[1] == "--version":
            return done("2.1.337 (Claude Code)\n")
        if argv[1:3] == ["auth", "status"]:
            return done(json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))
        self.scoring += 1
        time.sleep(SLEEP_S)
        ids = re.findall(r'<item id="(x[0-9a-f]{8})">', input)
        if not ids:
            return done(envelope())
        if self.bad_first_batch and self.scoring == 1:
            return done("this is not json")
        rows = [{"id": i, "score": 0.5, "flags": []} for i in ids]
        return done(envelope(structured_output={"verdicts": rows}))


class Sink:
    def __init__(self) -> None:
        self.emitted: list[dict[str, Any]] = []

    def emit(self, name: str, **kw: Any) -> None:
        self.emitted.append({"name": name, **kw})


@pytest.fixture(autouse=True)
def _on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_cli.shutil, "which", lambda name: f"/usr/bin/{name}")


def run_ten(tmp_path: Path, sink: Sink | None = None) -> tuple[ClaudeCliJudge, JudgeObserver]:
    spec = JudgeSpec("claude-opus-5-5", "RUBRIC", SCHEMA, Out, batch_size=5)
    judge = ClaudeCliJudge(
        spec,
        store=JudgeStore(tmp_path / "store", spec),
        runner=Runner(bad_first_batch=True),
        concurrency=1,
        environ={"PATH": "/usr/bin", "HOME": "/home/u"},
    )
    obs = JudgeObserver("claude-opus-5-5", "claude_cli", "r", sample=1.0, sink=sink)
    obs.stats = judge.call_stats
    judge.observer = obs
    items = [JudgeItem(f"t{i}", f"<context>c{i}</context>") for i in range(10)]
    verdicts = judge.run(items)
    assert len(verdicts) == 10 and all(v.scored for v in verdicts.values())
    return judge, obs


def test_judge_calls_are_real_calls_not_items(tmp_path: Path) -> None:
    judge, obs = run_ten(tmp_path)
    # malformed batch (1) + its 5 single fallbacks + the good batch (1) = 7 real calls
    stats = judge.call_stats()
    assert stats.calls == 7 and stats.fallback_items == 5 and len(stats.latencies_s) == 7
    assert obs.calls == 10  # per-item records: what the metrics used to count
    m = obs.metrics()
    assert m["judge.calls"] == 7.0 and m["judge.fallback_items"] == 5.0
    # one batch call is one latency sample, not five
    assert m["judge.latency_p95_s"] < SLEEP_S * 3
    assert sum(stats.latencies_s) < 7 * SLEEP_S * 3
    # tokens: each answered call once (10 in + 30 out); the malformed answer has no usage
    assert m["judge.input_tokens"] == 60.0 and m["judge.output_tokens"] == 180.0


def test_stats_sum_and_roundtrip() -> None:
    a = CallStats(2, thinking_tokens=3, latencies_s=(1.0, 2.0), fallback_items=1, retries=1)
    b = CallStats(3, latencies_s=(4.0,), call_tokens=(7,))
    total = a + b
    assert total.calls == 5 and total.latencies_s == (1.0, 2.0, 4.0) and total.retries == 1
    assert CallStats.from_json(json.loads(json.dumps(total.to_json()))) == total


def test_traces_carry_batch_size_and_id_and_a_failed_batch_emits_one(tmp_path: Path) -> None:
    sink = Sink()
    run_ten(tmp_path, sink)
    items = [e for e in sink.emitted if e["name"] == TRACE_NAME]
    batches = [e for e in sink.emitted if e["name"] == BATCH_TRACE_NAME]
    assert len(items) == 10 and len(batches) == 1
    grouped = [e for e in items if e["attributes"]["batch_size"] == 5]
    singles = [e for e in items if e["attributes"]["batch_size"] == 1]
    assert len(grouped) == 5 and len(singles) == 5  # the 5 of the good batch; the 5 fallbacks
    ids = {e["attributes"]["batch_id"] for e in grouped}
    assert len(ids) == 1 and all("batch_id" not in e["attributes"] for e in singles)
    failed = batches[0]
    assert failed["ok"] is False and failed["attributes"]["batch_size"] == 5
    assert failed["attributes"]["batch_id"] not in ids  # the malformed one is another call
    assert failed["outputs"]["unscored_reason"] == "invalid_json"
    assert len(failed["inputs"]["custom_ids"]) == 5
    assert "text" not in failed["inputs"]  # ids and hashes only


def test_retries_are_counted(tmp_path: Path) -> None:
    spec = JudgeSpec("claude-opus-5-5", "RUBRIC", SCHEMA, Out)
    runner = Runner()
    replies = iter(["not json", None])  # first single call malformed, then fine

    def flaky(
        argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if argv[1] == "-p" and (r := next(replies)) is not None:
            return subprocess.CompletedProcess([], 0, r, "")
        return runner(argv, input=input, env=env, cwd=cwd, timeout=timeout)

    judge = ClaudeCliJudge(
        spec, runner=flaky, concurrency=1, environ={"PATH": "/usr/bin", "HOME": "/h"}
    )
    judge.run([JudgeItem("a", "<context>x</context>")])
    stats = judge.call_stats()
    assert stats.calls == 2 and stats.retries == 1 and len(stats.call_tokens) == 2

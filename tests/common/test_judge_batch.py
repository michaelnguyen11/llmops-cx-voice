"""Batched claude_cli judging (task 1.5 follow-up). No real ``claude`` call: a fake runner."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from test_judge_cli import SCHEMA, FakeRunner, Out, envelope, proc

from cx_voice.common import judge_cli
from cx_voice.common.judge import (
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Usage,
    cli_usage,
    split_int,
    split_usage,
)
from cx_voice.common.judge_cli import (
    ClaudeCliJudge,
    JudgeAuthError,
    JudgeLimitReached,
    batch_groups,
    estimate_cli_run,
)


@pytest.fixture(autouse=True)
def _on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_cli.shutil, "which", lambda name: f"/usr/bin/{name}")


def spec(size: int = 1, model: str = "claude-opus-5-5") -> JudgeSpec:
    return JudgeSpec(model, "RUBRIC TEXT", SCHEMA, Out, batch_size=size)


def make(runner: FakeRunner, store: JudgeStore | None, size: int = 3) -> ClaudeCliJudge:
    env = {"PATH": "/usr/bin", "HOME": "/home/u"}
    return ClaudeCliJudge(spec(size), store=store, runner=runner, concurrency=1, environ=env)


def items(n: int) -> list[JudgeItem]:
    return [JudgeItem(f"t{i}", f"<context>c{i}</context>") for i in range(n)]


def local_ids(text: str) -> list[str]:
    return re.findall(r'<item id="(i\d+)">', text)


def verdicts_reply(ids: Sequence[str]) -> str:
    rows = [{"id": i, "score": 0.5, "flags": []} for i in ids]
    return envelope(structured_output={"verdicts": rows})


def rows_reply(rows: list[dict[str, Any]]) -> str:
    return envelope(structured_output={"verdicts": rows})


class BatchRunner(FakeRunner):
    """Answers a batched call with one good verdict per id unless a reply is queued."""

    systems: list[str] = []

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.systems = []

    def __call__(
        self, argv: Sequence[str], *, input: str, env: Mapping[str, str], cwd: str, timeout: float
    ) -> subprocess.CompletedProcess[str]:
        if argv[1] == "-p" and not self.replies and local_ids(input):
            system = Path(argv[argv.index("--system-prompt-file") + 1])
            self.systems.append(system.read_text())
            self.calls.append({"argv": list(argv), "input": input, "env": dict(env), "cwd": cwd})
            self.scoring_calls += 1
            return proc(verdicts_reply(local_ids(input)))
        return super().__call__(argv, input=input, env=env, cwd=cwd, timeout=timeout)


def test_digest_unchanged_for_one_and_different_above() -> None:
    plain = JudgeSpec("claude-opus-5-5", "RUBRIC TEXT", SCHEMA, Out)
    assert spec(1).digest() == plain.digest()
    assert spec(20).digest() != plain.digest()
    assert spec(20).digest() != spec(5).digest()
    assert spec(20, "claude-sonnet-5-5").digest() != spec(20).digest()  # the model is in it


def test_split_usage_sums_to_the_call_total() -> None:
    u = Usage(10, 7, 3, 31)
    parts = split_usage(u, 4)
    assert sum(parts, Usage()) == u
    assert parts[0].output_tokens == 10 and parts[1].output_tokens == 7  # remainder to the first
    assert split_int(7, 3) == [3, 2, 2]


def test_batches_are_deterministic_and_mix_the_input_order() -> None:
    a = batch_groups(items(10), 4, "seed")
    b = batch_groups(list(reversed(items(10))), 4, "seed")
    ids = [[i.custom_id for i in g] for g in a]
    assert ids == [[i.custom_id for i in g] for g in b]
    assert [len(g) for g in a] == [4, 4, 2]
    assert ids != [[f"t{k}" for k in range(n, n + 4)] for n in (0, 4, 8)]
    assert ids != [[i.custom_id for i in g] for g in batch_groups(items(10), 4, "other")]


def test_batched_call_shape_and_mapping(tmp_path: Path) -> None:
    runner = BatchRunner()
    store = JudgeStore(tmp_path / "r", spec(3))
    v = make(runner, store).run(items(6))
    assert runner.scoring_calls == 2 and len(v) == 6 and all(x.scored for x in v.values())
    call = runner.scoring()[0]
    argv = call["argv"]
    schema = json.loads(argv[argv.index("--json-schema") + 1])
    item = schema["properties"]["verdicts"]["items"]
    assert schema["required"] == ["verdicts"] and "id" in item["required"]
    assert set(item["properties"]) == {"id", "score", "flags"}
    assert argv[argv.index("--system-prompt-file") + 1].endswith("system-prompt-batch.md")
    text = runner.systems[0].lower()
    assert "rubric text" in text
    assert "independently" in text and "one verdict per id" in text
    assert len(local_ids(call["input"])) == 3 and "<context>c" in call["input"]
    assert sorted(v) == [f"t{i}" for i in range(6)]  # mapped back to the custom_ids
    assert all(store.get(i) is not None for i in items(6))
    assert all(x.batch_size == 3 for x in v.values())


def test_batch_usage_is_split_evenly_and_recorded(tmp_path: Path) -> None:
    v = make(BatchRunner(), JudgeStore(tmp_path / "r", spec(3))).run(items(3))
    usage, calls, thinking = cli_usage(v.values())
    assert usage == Usage(10, 4, 2, 30) and calls == 1 and thinking == 7
    stored = JudgeStore(tmp_path / "r", spec(3)).get(items(3)[0])
    assert stored is not None and stored.batch_size == 3


def test_missing_duplicate_and_invalid_ids_fall_back_to_single_calls(tmp_path: Path) -> None:
    rows = [
        {"id": "i1", "score": 0.5, "flags": []},
        {"id": "i1", "score": 0.9, "flags": []},  # duplicate: both dropped
        {"id": "i3", "score": 7, "flags": []},  # invalid
        {"id": "zz", "score": 0.5, "flags": []},  # unknown
    ]  # i2 missing
    runner = BatchRunner([rows_reply(rows)])
    v = make(runner, JudgeStore(tmp_path / "r", spec(3))).run(items(3))
    assert runner.scoring_calls == 4  # 1 batch + 3 single calls
    assert all(x.scored for x in v.values())
    assert sorted(x.batch_size for x in v.values()) == [1, 1, 1]


def test_partial_batch_keeps_the_valid_verdicts(tmp_path: Path) -> None:
    rows = [{"id": "i1", "score": 0.5, "flags": []}, {"id": "i3", "score": 0.5, "flags": []}]
    runner = BatchRunner([rows_reply(rows)])
    v = make(runner, JudgeStore(tmp_path / "r", spec(3))).run(items(3))
    assert runner.scoring_calls == 2 and all(x.scored for x in v.values())
    assert sorted(x.batch_size for x in v.values()) == [1, 3, 3]
    assert "<item" not in runner.scoring()[1]["input"]  # the fallback is a plain single call


def test_malformed_batch_falls_back_to_single_calls(tmp_path: Path) -> None:
    runner = BatchRunner(["not json"])
    v = make(runner, JudgeStore(tmp_path / "r", spec(3))).run(items(3))
    assert runner.scoring_calls == 4 and all(x.scored and x.batch_size == 1 for x in v.values())


def test_unscored_after_fallback_keeps_the_reason(tmp_path: Path) -> None:
    runner = BatchRunner([rows_reply([]), "x", "x"])  # batch answers nothing; item 1 fails twice
    v = make(runner, JudgeStore(tmp_path / "r", spec(2))).run(items(2))
    unscored = [x for x in v.values() if not x.scored]
    assert len(unscored) == 1 and unscored[0].reason == "invalid_json"


def test_limit_mid_batch_resumes_without_rescoring(tmp_path: Path) -> None:
    store = JudgeStore(tmp_path / "r", spec(2))
    limit = envelope(is_error=True, result="You've hit your limit · resets 7pm")
    runner = BatchRunner([verdicts_reply(["i1", "i2"]), limit])
    with pytest.raises(JudgeLimitReached):
        make(runner, store, 2).run(items(6))
    assert runner.scoring_calls == 2  # batch 1 stored, batch 2 limited, batch 3 never sent
    stored = {i.custom_id for i in items(6) if store.get(i) is not None}
    assert len(stored) == 2
    runner2 = BatchRunner()
    v = make(runner2, JudgeStore(tmp_path / "r", spec(2)), 2).run(items(6))
    assert runner2.scoring_calls == 2 and all(x.scored for x in v.values())
    sent = " ".join(c["input"] for c in runner2.scoring())
    assert not any(f"<context>c{cid[1:]}</context>" in sent for cid in stored)


def test_batch_auth_failure_fails_fast() -> None:
    bad = envelope(is_error=True, api_error="authentication_failed", result="Please run /login")
    with pytest.raises(JudgeAuthError):
        make(BatchRunner([bad]), None).run(items(3))


def test_last_short_group_uses_a_single_call() -> None:
    runner = BatchRunner()
    v = make(runner, None, 2).run(items(3))
    assert runner.scoring_calls == 2 and sorted(x.batch_size for x in v.values()) == [1, 2, 2]


def test_estimate_for_batches() -> None:
    est = estimate_cli_run(50_000, 4, batch_size=20)
    assert est.n_calls == 2500 and "50000 items in batches of 20" in est.describe()
    assert estimate_cli_run(50_000, 4).n_calls == 50_000

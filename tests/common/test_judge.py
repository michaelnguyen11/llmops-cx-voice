"""Offline tests for cx_voice.common.judge (task 1.5). A fake client; no network, no real key."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message
from anthropic.types.messages import MessageBatchIndividualResponse
from pydantic import BaseModel, Field

from cx_voice.common.env import Settings, SettingsError, load_settings
from cx_voice.common.judge import (
    Judge,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Usage,
    build_params,
    cost_usd,
    count_tokens,
    estimate_cost,
    load_api_key,
    total_usage,
    verdict_from_message,
)

MODEL = "claude-opus-5-5"
SCHEMA = {
    "type": "object",
    "required": ["score", "flags"],
    "properties": {"score": {"type": "number"}, "flags": {"type": "array", "items": {}}},
    "additionalProperties": False,
}


class Out(BaseModel):
    score: float = Field(ge=0, le=1)
    flags: list[str]


def spec(**kw: Any) -> JudgeSpec:
    base: dict[str, Any] = {
        "model": MODEL,
        "system": "RUBRIC",
        "schema": SCHEMA,
        "output_model": Out,
    }
    return JudgeSpec(**{**base, **kw})


def message(
    text: str = '{"score": 0.8, "flags": []}',
    stop: str = "end_turn",
    usage: dict[str, int] | None = None,
    details: dict[str, Any] | None = None,
    blocks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": blocks or [{"type": "text", "text": text}],
        "stop_reason": stop,
        "stop_details": details,
        "stop_sequence": None,
        "usage": usage
        or {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 1000,
            "cache_creation_input_tokens": 0,
        },
    }


def entry(cid: str, result: dict[str, Any]) -> MessageBatchIndividualResponse:
    return MessageBatchIndividualResponse.model_validate({"custom_id": cid, "result": result})


def ok(cid: str, score: float = 0.8) -> MessageBatchIndividualResponse:
    msg = message(json.dumps({"score": score, "flags": []}))
    return entry(cid, {"type": "succeeded", "message": msg})


def status_error(code: int) -> anthropic.APIStatusError:
    req = httpx2.Request("POST", "https://example.invalid")
    resp = httpx2.Response(code, request=req)
    cls = anthropic.RateLimitError if code == 429 else anthropic.APIStatusError
    return cls("boom", response=resp, body=None)


class FakeBatches:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner
        self.created: list[list[dict[str, Any]]] = []
        self.polls = 0

    def create(self, *, requests: list[dict[str, Any]]) -> SimpleNamespace:
        if self.owner.create_error:
            raise self.owner.create_error
        self.created.append(requests)
        bid = f"batch_{len(self.created)}"
        self.owner.batch_requests[bid] = requests
        return SimpleNamespace(id=bid)

    def retrieve(self, bid: str) -> SimpleNamespace:
        self.polls += 1
        ended = self.polls > self.owner.polls_before_end
        return SimpleNamespace(processing_status="ended" if ended else "in_progress")

    def results(self, bid: str) -> Iterator[MessageBatchIndividualResponse]:
        if self.owner.results_error:
            raise self.owner.results_error
        reqs = self.owner.batch_requests[bid]
        out = [self.owner.respond(r["custom_id"]) for r in reqs]
        return iter(list(reversed(out)))  # the API returns results in any order


class FakeClient:
    """Stands in for anthropic.Anthropic. ``respond`` decides each request's batch result."""

    def __init__(self) -> None:
        self.create_calls: list[dict[str, Any]] = []
        self.batch_requests: dict[str, list[dict[str, Any]]] = {}
        self.polls_before_end = 0
        self.create_error: Exception | None = None
        self.results_error: Exception | None = None
        self.sync_responses: dict[str, Any] = {}
        self.messages = SimpleNamespace(
            create=self._create, batches=FakeBatches(self), count_tokens=self._count
        )
        self.overrides: dict[str, MessageBatchIndividualResponse] = {}

    @property
    def batches(self) -> FakeBatches:
        batches: FakeBatches = self.messages.batches
        return batches

    def respond(self, cid: str) -> MessageBatchIndividualResponse:
        return self.overrides.get(cid) or ok(cid)

    def _create(self, **params: Any) -> Message:
        self.create_calls.append(params)
        text = params["messages"][0]["content"]
        if isinstance(self.sync_responses.get(text), Exception):
            raise self.sync_responses[text]
        return Message.model_validate(self.sync_responses.get(text, message()))

    def _count(self, **params: Any) -> SimpleNamespace:
        return SimpleNamespace(input_tokens=len(params["messages"][0]["content"]))


def judge(client: FakeClient, store: JudgeStore | None = None, **kw: Any) -> Judge:
    return Judge(client, spec(), store=store, sleep=lambda s: None, **kw)  # type: ignore[arg-type]


def items(n: int = 3) -> list[JudgeItem]:
    return [JudgeItem(f"id{i}", f"user text {i}") for i in range(n)]


# --- request building ------------------------------------------------------------------------


def test_build_params_cache_control_schema_effort_no_sampling() -> None:
    p = build_params(spec(), JudgeItem("a", "hello"))
    assert p["system"] == [
        {"type": "text", "text": "RUBRIC", "cache_control": {"type": "ephemeral"}}
    ]
    assert p["messages"] == [{"role": "user", "content": "hello"}]
    assert p["output_config"]["effort"] == "low"
    fmt = p["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["schema"]["additionalProperties"] is False
    for banned in ("temperature", "top_p", "top_k", "thinking", "tool_choice"):
        assert banned not in p
    assert p["messages"][-1]["role"] == "user"  # no assistant prefill


def test_effort_is_a_parameter() -> None:
    assert (
        build_params(spec(effort="high"), JudgeItem("a", "x"))["output_config"]["effort"] == "high"
    )


def test_request_bytes_deterministic_and_system_independent_of_item() -> None:
    a = build_params(spec(), JudgeItem("a", "one"))
    b = build_params(spec(), JudgeItem("b", "two"))
    assert json.dumps(a["system"]) == json.dumps(b["system"])
    assert json.dumps(a["output_config"], sort_keys=False) == json.dumps(b["output_config"])
    shuffled = {k: SCHEMA[k] for k in reversed(list(SCHEMA))}
    c = build_params(spec(schema=shuffled), JudgeItem("a", "one"))
    assert json.dumps(a) == json.dumps(c)  # schema key order cannot change the cached prefix


def test_custom_id_must_be_batch_safe() -> None:
    for bad in ("", "has space", "x" * 65, "dot.dot"):
        with pytest.raises(JudgeError):
            JudgeItem(bad, "t")
    JudgeItem("a" * 64, "t")


# --- response parsing ------------------------------------------------------------------------


def parse(msg: dict[str, Any]) -> Any:
    return verdict_from_message("c", Message.model_validate(msg), Out, batch=False)


def test_parse_ok_skips_thinking_blocks_and_counts_usage() -> None:
    blocks = [
        {"type": "thinking", "thinking": "hmm", "signature": "s"},
        {"type": "text", "text": '{"score": 0.5, "flags": ["macro"]}'},
    ]
    v = parse(message(blocks=blocks))
    assert v.payload == {"score": 0.5, "flags": ["macro"]}
    assert v.usage == Usage(100, 1000, 0, 50)


def test_refusal_records_category_and_usage() -> None:
    d = {"type": "refusal", "category": "cyber", "explanation": None}
    v = parse(message(text="", stop="refusal", details=d))
    assert v.payload is None
    assert v.reason == "refusal:cyber"
    assert v.usage.output_tokens == 50
    assert not v.retryable


def test_refusal_without_category() -> None:
    d = {"type": "refusal", "category": None, "explanation": None}
    assert parse(message(text="", stop="refusal", details=d)).reason == "refusal:none"


def test_max_tokens_is_unscored_even_if_text_looks_valid() -> None:
    v = parse(message(stop="max_tokens"))
    assert (v.payload, v.reason) == (None, "max_tokens")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("not json", "invalid_json"),
        ('{"score": 7, "flags": []}', "schema_invalid"),
        ('{"score": 0.5}', "schema_invalid"),
    ],
)
def test_bad_content_is_unscored(text: str, reason: str) -> None:
    assert parse(message(text=text)).reason == reason


def test_no_text_block() -> None:
    blocks = [{"type": "thinking", "thinking": "x", "signature": "s"}]
    assert parse(message(blocks=blocks)).reason == "no_text_block"


def test_other_stop_reason_is_unscored() -> None:
    assert parse(message(stop="pause_turn")).reason == "stop_reason:pause_turn"


# --- cost ------------------------------------------------------------------------------------


def test_cost_maths_and_batch_discount() -> None:
    u = Usage(input_tokens=1_000_000, cache_read_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_usd(u, MODEL, batch=False) == pytest.approx(4 + 0.2 + 20)
    assert cost_usd(u, MODEL, batch=True) == pytest.approx((4 + 0.2 + 20) / 2)
    w = Usage(cache_creation_tokens=1_000_000)
    assert cost_usd(w, MODEL, batch=False) == pytest.approx(5.0)


def test_cost_unknown_model_is_none() -> None:
    assert cost_usd(Usage(1, 1, 1, 1), "some-other-model", batch=True) is None


def test_estimate_cost() -> None:
    est = estimate_cost(
        1000, 700, model=MODEL, system_tokens=5000, avg_output_tokens=400, cache_hit_rate=0.9
    )
    assert est.usage == Usage(700_000, 4_500_000, 500_000, 400_000)
    expected = (700_000 * 4 + 4_500_000 * 0.2 + 500_000 * 5 + 400_000 * 20) / 1e6 / 2
    assert est.usd == pytest.approx(expected)
    assert est.batch


def test_estimate_cost_below_min_cacheable_prefix_assumes_no_caching() -> None:
    est = estimate_cost(1000, 700, model=MODEL, system_tokens=1500, avg_output_tokens=400)
    assert est.usage == Usage(1000 * (700 + 1500), 0, 0, 400_000)
    expected = (2_200_000 * 4 + 400_000 * 20) / 1e6 / 2
    assert est.usd == pytest.approx(expected)


def test_total_usage_splits_sync_and_batch() -> None:
    from cx_voice.common.judge import Verdict

    vs = [
        Verdict("a", {}, usage=Usage(1, 0, 0, 1), batch=True),
        Verdict("b", {}, usage=Usage(2, 0, 0, 2), batch=False),
    ]
    sync, batch = total_usage(vs)
    assert sync.input_tokens == 2
    assert batch.input_tokens == 1


def test_count_tokens_uses_client() -> None:
    c = FakeClient()
    assert count_tokens(c, model=MODEL, system="S", user_texts=["ab", "abcd"]) == [2, 4]  # type: ignore[arg-type]


# --- sync path -------------------------------------------------------------------------------


def test_sync_run_returns_verdict_per_item_and_sends_expected_params() -> None:
    c = FakeClient()
    out = judge(c).run(items(2), mode="sync")
    assert set(out) == {"id0", "id1"}
    assert all(v.scored and not v.batch for v in out.values())
    assert [p["messages"][0]["content"] for p in c.create_calls] == ["user text 0", "user text 1"]
    assert all("temperature" not in p for p in c.create_calls)


def test_sync_errors_are_retryable_verdicts_not_crashes() -> None:
    c = FakeClient()
    c.sync_responses["user text 0"] = status_error(429)
    c.sync_responses["user text 1"] = status_error(500)
    c.sync_responses["user text 2"] = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://example.invalid")
    )
    out = judge(c).run(items(4), mode="sync")
    assert out["id0"].reason == "rate_limited"
    assert out["id1"].reason == "api_status_500"
    assert out["id2"].reason == "connection_error"
    assert all(out[k].retryable and not out[k].scored for k in ("id0", "id1", "id2"))
    assert out["id3"].scored


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(JudgeError):
        judge(FakeClient()).run([JudgeItem("a", "x"), JudgeItem("a", "y")])


# --- batch path ------------------------------------------------------------------------------


def test_batch_keyed_by_custom_id_despite_reordered_results() -> None:
    c = FakeClient()
    for i in range(3):
        c.overrides[f"id{i}"] = ok(f"id{i}", score=i / 10)
    c.polls_before_end = 2
    out = judge(c).run(items(3), mode="batch")
    assert {k: v.payload["score"] for k, v in out.items()} == {  # type: ignore[index]
        "id0": 0.0,
        "id1": 0.1,
        "id2": 0.2,
    }
    assert all(v.batch for v in out.values())
    assert c.batches.polls == 3  # polled until "ended"
    req = c.batches.created[0][0]
    assert set(req) == {"custom_id", "params"}
    assert req["params"]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_batch_result_types_are_all_handled() -> None:
    c = FakeClient()
    refusal = message(
        text="", stop="refusal", details={"type": "refusal", "category": "bio", "explanation": None}
    )
    c.overrides["id0"] = entry("id0", {"type": "succeeded", "message": refusal})
    c.overrides["id1"] = entry(
        "id1",
        {
            "type": "errored",
            "error": {"type": "error", "error": {"type": "overloaded_error", "message": "x"}},
        },
    )
    c.overrides["id2"] = entry("id2", {"type": "expired"})
    c.overrides["id3"] = entry("id3", {"type": "canceled"})
    c.overrides["id4"] = entry(
        "id4",
        {
            "type": "errored",
            "error": {"type": "error", "error": {"type": "invalid_request_error", "message": "x"}},
        },
    )
    c.overrides["id5"] = entry("id5", {"type": "succeeded", "message": message(stop="max_tokens")})
    out = judge(c).run(items(7), mode="batch")
    assert out["id0"].reason == "refusal:bio"
    assert (out["id1"].reason, out["id1"].retryable) == ("errored:overloaded_error", True)
    assert (out["id2"].reason, out["id2"].retryable) == ("expired", True)
    assert (out["id3"].reason, out["id3"].retryable) == ("canceled", True)
    assert (out["id4"].reason, out["id4"].retryable) == ("errored:invalid_request_error", False)
    assert out["id5"].reason == "max_tokens"
    assert out["id6"].scored


@pytest.mark.parametrize(
    ("etype", "retryable"),
    [
        ("invalid_request_error", False),
        ("authentication_error", False),
        ("permission_error", False),
        ("not_found_error", False),
        ("overloaded_error", True),
        ("api_error", True),
        ("rate_limit_error", True),
    ],
)
def test_errored_result_types_follow_the_sdk_retry_rule(etype: str, retryable: bool) -> None:
    c = FakeClient()
    c.overrides["id0"] = entry(
        "id0",
        {"type": "errored", "error": {"type": "error", "error": {"type": etype, "message": "x"}}},
    )
    v = judge(c).run(items(1), mode="batch")["id0"]
    assert (v.reason, v.retryable) == (f"errored:{etype}", retryable)


def test_batch_create_failure_does_not_crash() -> None:
    c = FakeClient()
    c.create_error = status_error(529)
    out = judge(c).run(items(2), mode="batch")
    assert all(v.reason == "api_status_529" and v.retryable for v in out.values())


def test_chunking_by_request_count_and_size() -> None:
    c = FakeClient()
    judge(c, max_batch_requests=2).run(items(5), mode="batch")
    assert [len(b) for b in c.batches.created] == [2, 2, 1]
    c2 = FakeClient()
    judge(c2, max_batch_bytes=1).run(items(3), mode="batch")
    assert [len(b) for b in c2.batches.created] == [1, 1, 1]


# --- resumability ----------------------------------------------------------------------------


def test_stored_verdicts_are_not_paid_for_again(tmp_path: Path) -> None:
    c = FakeClient()
    run = tmp_path / "score" / "r1"
    judge(c, JudgeStore(run, spec())).run(items(3), mode="batch")
    assert len(c.batches.created) == 1
    c2 = FakeClient()
    out = judge(c2, JudgeStore(run, spec())).run(items(3), mode="batch")
    assert c2.batches.created == []
    assert all(v.scored for v in out.values())


def test_changed_content_is_rescored(tmp_path: Path) -> None:
    run = tmp_path / "r"
    judge(FakeClient(), JudgeStore(run, spec())).run([JudgeItem("a", "old")], mode="sync")
    c = FakeClient()
    judge(c, JudgeStore(run, spec())).run([JudgeItem("a", "new")], mode="sync")
    assert len(c.create_calls) == 1


def test_crash_after_batch_created_resumes_without_new_batch(tmp_path: Path) -> None:
    run = tmp_path / "r"
    c = FakeClient()
    c.results_error = status_error(500)  # collection fails after the batch was registered
    first = judge(c, JudgeStore(run, spec())).run(items(3), mode="batch")
    assert len(c.batches.created) == 1
    assert all(v.retryable for v in first.values())
    assert list(JudgeStore(run, spec()).open_batches()) == ["batch_1"]
    # new process: same batch is collected, nothing new is created (nothing re-paid)
    c.results_error = None
    out = judge(c, JudgeStore(run, spec())).run(items(3), mode="batch")
    assert len(c.batches.created) == 1
    assert all(v.scored for v in out.values())
    assert JudgeStore(run, spec()).open_batches() == {}


def test_batch_pending_is_not_resubmitted(tmp_path: Path) -> None:
    run = tmp_path / "r"
    c = FakeClient()
    c.results_error = status_error(500)
    judge(c, JudgeStore(run, spec())).run(items(2), mode="batch")
    out = judge(c, JudgeStore(run, spec())).run(items(2), mode="batch")
    assert len(c.batches.created) == 1
    assert {v.reason for v in out.values()} == {"batch_pending"}


def test_expired_items_are_retried_in_a_new_batch_next_run(tmp_path: Path) -> None:
    run = tmp_path / "r"
    c = FakeClient()
    c.overrides["id1"] = entry("id1", {"type": "expired"})
    judge(c, JudgeStore(run, spec())).run(items(3), mode="batch")
    c.overrides.clear()
    out = judge(c, JudgeStore(run, spec())).run(items(3), mode="batch")
    assert [len(b) for b in c.batches.created] == [3, 1]
    assert all(v.scored for v in out.values())


def test_refusal_is_persisted_and_not_retried(tmp_path: Path) -> None:
    run = tmp_path / "r"
    c = FakeClient()
    c.sync_responses["user text 0"] = message(
        text="", stop="refusal", details={"type": "refusal", "category": None, "explanation": None}
    )
    judge(c, JudgeStore(run, spec())).run(items(1), mode="sync")
    out = judge(c, JudgeStore(run, spec())).run(items(1), mode="sync")
    assert len(c.create_calls) == 1
    assert out["id0"].reason == "refusal:none"


def test_store_refuses_a_different_rubric(tmp_path: Path) -> None:
    JudgeStore(tmp_path, spec())
    with pytest.raises(JudgeError, match="new run name"):
        JudgeStore(tmp_path, spec(system="OTHER RUBRIC"))
    with pytest.raises(JudgeError):
        JudgeStore(tmp_path, spec(effort="high"))


def test_store_corruption_is_an_error_not_a_silent_reset(tmp_path: Path) -> None:
    JudgeStore(tmp_path, spec())
    (tmp_path / "batches.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(JudgeError):
        JudgeStore(tmp_path, spec())


def _three_verdicts(run: Path) -> Path:
    judge(FakeClient(), JudgeStore(run, spec())).run(items(3), mode="batch")
    path = run / "verdicts.jsonl"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    return path


def test_truncated_last_verdict_line_is_skipped_counted_and_cut(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _three_verdicts(tmp_path)
    good = path.read_bytes()
    last = good.rstrip(b"\n").rsplit(b"\n", 1)[1]
    torn = good[: len(good) - len(last) // 2 - 1]  # SIGKILL half way through the last append
    path.write_bytes(torn)
    caplog.set_level(logging.WARNING, logger="cx_voice.common.judge")
    store = JudgeStore(tmp_path, spec())
    assert store.torn_lines == 1
    assert "truncated last line" in caplog.text and "user text" not in caplog.text
    kept = [it for it in items(3) if store.get(it) is not None]
    assert len(kept) == 2  # the torn one is scored again
    assert json.loads(last)["id"] not in {it.custom_id for it in kept}
    assert path.read_bytes() == good[: len(good) - len(last) - 1]  # the torn bytes are cut
    # the next append starts on a clean line, and the store reloads without loss
    c = FakeClient()
    out = judge(c, JudgeStore(tmp_path, spec())).run(items(3), mode="batch")
    assert all(v.scored for v in out.values())
    again = JudgeStore(tmp_path, spec())
    assert again.torn_lines == 0
    assert all(again.get(it) is not None for it in items(3))


def test_torn_multibyte_tail_is_also_skipped(tmp_path: Path) -> None:
    path = _three_verdicts(tmp_path)
    with path.open("ab") as f:
        f.write('{"id": "x", "reason": "café'.encode()[:-1])  # cut inside a UTF-8 char
    assert JudgeStore(tmp_path, spec()).torn_lines == 1


def test_bad_line_in_the_middle_still_raises(tmp_path: Path) -> None:
    path = _three_verdicts(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1][: len(lines[1]) // 2]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(JudgeError, match="corrupt verdicts.jsonl"):
        JudgeStore(tmp_path, spec())
    assert path.read_text(encoding="utf-8").splitlines() == lines  # nothing was cut


def test_store_never_holds_prompts(tmp_path: Path) -> None:
    c = FakeClient()
    judge(c, JudgeStore(tmp_path, spec())).run([JudgeItem("a", "SECRET PROMPT TEXT")], mode="batch")
    blob = "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())
    assert "SECRET PROMPT TEXT" not in blob


# --- logging and keys ------------------------------------------------------------------------


def test_logs_have_counts_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="cx_voice.common.judge")
    judge(FakeClient()).run([JudgeItem("a", "PRIVATE CUSTOMER TEXT")], mode="batch")
    assert "PRIVATE CUSTOMER TEXT" not in caplog.text
    assert "RUBRIC" not in caplog.text
    assert caplog.text


BASE_ENV = {"HF_TOKEN": "t", "HF_ORG": "o", "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000"}


def test_load_api_key_env_wins_then_dotenv(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("ANTHROPIC_API_KEY=from-file\n", encoding="utf-8")
    f.chmod(0o600)
    env = {**BASE_ENV, "ANTHROPIC_API_KEY": "from-env"}
    assert load_api_key(load_settings(f, env)) == "from-env"
    assert load_api_key(load_settings(f, BASE_ENV)) == "from-file"


def test_load_api_key_honours_cxv_env_file_and_job_guard(tmp_path: Path) -> None:
    f = tmp_path / "custom.env"
    f.write_text("ANTHROPIC_API_KEY=from-custom\n", encoding="utf-8")
    f.chmod(0o600)
    assert load_api_key(load_settings(None, {**BASE_ENV, "CXV_ENV_FILE": str(f)})) == "from-custom"
    in_job = {**BASE_ENV, "CXV_ENV_FILE": str(f), "CXV_JOB_ID": "j1"}
    with pytest.raises(JudgeError, match="ANTHROPIC_API_KEY"):
        load_api_key(load_settings(None, in_job))  # a queue job never reads a .env


def test_api_key_is_a_secret_and_errors_name_the_variable_not_a_value(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("ANTHROPIC_API_KEY=sk-ant-supersecret\n", encoding="utf-8")
    f.chmod(0o644)
    with pytest.raises(SettingsError) as e1:
        load_settings(f, BASE_ENV)
    assert "supersecret" not in str(e1.value)
    settings = load_settings(
        None, {**BASE_ENV, "ANTHROPIC_API_KEY": "sk-ant-supersecret", "CXV_JOB_ID": "j"}
    )
    assert "supersecret" not in repr(settings)
    with pytest.raises(JudgeError, match="ANTHROPIC_API_KEY") as e2:
        load_api_key(
            Settings.model_validate(
                {**{"hf_token": "t", "hf_org": "o"}, "mlflow_tracking_uri": "x"}
            )
        )
    assert "sk-" not in str(e2.value)


# --- config errors fail fast -----------------------------------------------------------------


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_config_errors_raise_in_sync(code: int) -> None:
    c = FakeClient()
    c.sync_responses["user text 0"] = status_error(code)
    with pytest.raises(JudgeError, match=str(code)):
        judge(c).run(items(1), mode="sync")


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_config_errors_raise_on_batch_create(code: int) -> None:
    c = FakeClient()
    c.create_error = status_error(code)
    with pytest.raises(JudgeError, match=str(code)):
        judge(c).run(items(2), mode="batch")


def test_config_error_while_collecting_raises() -> None:
    c = FakeClient()
    c.results_error = status_error(401)
    with pytest.raises(JudgeError, match="401"):
        judge(c).run(items(2), mode="batch")


def test_5xx_and_rate_limit_stay_retryable() -> None:
    for code, reason in ((429, "rate_limited"), (500, "api_status_500"), (503, "api_status_503")):
        c = FakeClient()
        c.create_error = status_error(code)
        out = judge(c).run(items(1), mode="batch")
        assert (out["id0"].reason, out["id0"].retryable) == (reason, True)


# --- resume: stale content and vanished batches ----------------------------------------------


def test_changed_item_in_open_batch_is_rescored_not_reused(tmp_path: Path) -> None:
    run = tmp_path / "r"
    c = FakeClient()
    c.results_error = status_error(500)
    judge(c, JudgeStore(run, spec())).run([JudgeItem("a", "old text")], mode="batch")
    c.results_error = None
    out = judge(c, JudgeStore(run, spec())).run([JudgeItem("a", "new text")], mode="batch")
    assert out["a"].scored
    assert [r["params"]["messages"][0]["content"] for b in c.batches.created for r in b] == [
        "old text",
        "new text",
    ]


def test_vanished_batch_is_failed_and_items_resubmitted(tmp_path: Path) -> None:
    run = tmp_path / "r"
    c = FakeClient()
    c.results_error = status_error(500)
    judge(c, JudgeStore(run, spec())).run(items(2), mode="batch")
    c.results_error = None

    def gone(bid: str) -> Any:
        if bid == "batch_1":
            raise status_404()
        return SimpleNamespace(processing_status="ended")

    c.messages.batches.retrieve = gone  # type: ignore[method-assign]
    out = judge(c, JudgeStore(run, spec())).run(items(2), mode="batch")
    assert all(v.scored for v in out.values())
    assert len(c.batches.created) == 2  # a fresh batch replaced the vanished one
    assert JudgeStore(run, spec()).open_batches() == {}


def status_404() -> anthropic.NotFoundError:
    req = httpx2.Request("GET", "https://example.invalid")
    return anthropic.NotFoundError("gone", response=httpx2.Response(404, request=req), body=None)

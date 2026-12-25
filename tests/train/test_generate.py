"""``cxv train generate``: inputs, eval file choice, infer command, run tags, traces, failures."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import yaml
from train_fakes import SECRET, complete_job
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.cli import app
from cx_voice.common.judge_trace import TraceSink
from cx_voice.common.tracking import Tracker, TrackingError
from cx_voice.ops.queue import FAILED, Job
from cx_voice.train import generate as gen
from cx_voice.train.run import RunDeps

RUN_ID = "sft-20261211T093000Z-000001"
runner = CliRunner()


def row(i: int, reply: str = "Sure, done.", **extra: Any) -> dict[str, Any]:
    return {
        "id": f"r{i}",
        "messages": [
            {"role": "system", "content": "You are Ozzy."},
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": reply},
        ],
        **extra,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def train_run(deps: RunDeps, tracker: Tracker) -> Path:
    """A finished train run on disk: full val file, a subset file, two checkpoints."""
    run_dir = deps.settings.cxv_runs_dir / RUN_ID
    data = run_dir / "inputs" / "data" / "sft"
    write_jsonl(data / "test.jsonl", [row(0), {**row(1), "id": None}, row(2, "x")])
    write_jsonl(data / "test-subset-2.jsonl", [row(0)])
    (run_dir / "resolved.yaml").write_text(
        yaml.safe_dump({"model": "Qwen/Qwen3.5-4B", "model_revision": "abc123", "lora_rank": 64})
    )
    for step in (10, 20):
        (run_dir / "output" / f"checkpoint-{step}").mkdir(parents=True)
    parent = tracker.create_child_run("train-sft-x", tags={"cxv.kind": "train"})
    state = {
        "run_id": RUN_ID,
        "parent_run_id": parent,
        "child_run_id": "c",
        "job_id": "train-job",
        "finished": True,
        "data_tag": "v1",
        "data_sha": "d" * 40,
        "config_hash": "h" * 16,
        "val_file": "sft/test.jsonl",
        "experiment_only": True,
        "adapter_ref": f"runs/{RUN_ID}@{'p' * 40}",
    }
    (run_dir / "train_run.json").write_text(json.dumps(state))
    return run_dir


class FakeSink:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def emit(self, name: str, **kw: Any) -> None:
        self.calls.append({"name": name, **kw})


def fake_backend(sink: FakeSink) -> gen.TraceBackend:
    @contextmanager
    def backend(run_id: str) -> Iterator[TraceSink]:
        sink.run_id = run_id  # type: ignore[attr-defined]
        yield sink

    return backend


def opts(**kw: Any) -> gen.GenOptions:
    kw.setdefault("wait", False)
    return gen.GenOptions(RUN_ID, **kw)


def submit(deps: RunDeps, **kw: Any) -> dict[str, Any]:
    code, out = gen.generate(deps, opts(**kw), lambda _m: None)
    assert code == 0, out
    assert SECRET not in json.dumps(out)
    return out


def finish_job(deps: RunDeps, run_dir: Path, job_id: str, status: str = "done") -> Job:
    return complete_job(deps, run_dir, job_id, status, write_output=False)


def write_replies(run_dir: Path, replies: list[str], key: str = "response") -> None:
    path = run_dir / "generate" / "replies.jsonl"
    items = json.loads((run_dir / "generate" / "items.json").read_text())["items"]
    rows = [
        {key: r, "messages": [*it["context"], {"role": "assistant", "content": r}]}
        for r, it in zip(replies, items, strict=False)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# --- inputs -----------------------------------------------------------------------------------


def test_prepare_inputs_drops_final_reply_keeps_tools(tmp_path: Path) -> None:
    src = tmp_path / "val.jsonl"
    tools = [{"type": "function", "function": {"name": "f"}}]
    write_jsonl(src, [row(0, "ref zero", tools=tools), {**row(1), "id": None}, row(2)])
    doc = gen.prepare_inputs(src, tmp_path / "gen")
    lines = [json.loads(x) for x in (tmp_path / "gen" / "input.jsonl").read_text().splitlines()]
    assert [m["role"] for m in lines[0]["messages"]] == ["system", "user"]
    assert lines[0]["tools"] == tools and "tools" not in lines[1]
    assert [i["id"] for i in doc["items"]] == ["r0", "#1", "r2"]
    assert doc["items"][0]["reference"] == "ref zero"
    import hashlib

    assert doc["eval_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    saved = json.loads((tmp_path / "gen" / "items.json").read_text())
    assert saved["n"] == 3 and saved["eval_sha256"] == doc["eval_sha256"]


def test_eval_file_is_the_full_file_never_the_subset(train_run: Path) -> None:
    state = json.loads((train_run / "train_run.json").read_text())
    rel, path = gen.eval_file_of(state, train_run)
    assert rel == "sft/test.jsonl" and path.name == "test.jsonl"
    state["val_file"] = "sft/test-subset-2.jsonl"
    with pytest.raises(gen.Refused):
        gen.eval_file_of(state, train_run)


def test_eval_file_legacy_dev(train_run: Path) -> None:
    dev = train_run / "inputs" / "data" / "sft" / "dev.jsonl"
    dev.write_text((train_run / "inputs/data/sft/test.jsonl").read_text())
    assert gen.eval_file_of({"val_file": "sft/dev.jsonl"}, train_run)[0] == "sft/dev.jsonl"


def test_refuses_run_without_val_file(deps: RunDeps, train_run: Path) -> None:
    path = train_run / "train_run.json"
    state = json.loads(path.read_text())
    state["val_file"] = None
    path.write_text(json.dumps(state))
    code, out = gen.generate(deps, opts(), lambda _m: None)
    assert code == 3 and "no val file" in out["error"]
    assert not (train_run / "generate" / "state.json").exists()


def test_adapter_choice(train_run: Path, tmp_path: Path) -> None:
    assert gen.find_adapter(train_run, None).name == "checkpoint-20"  # highest, no logging.jsonl
    last = train_run / "output" / "checkpoint-10"
    rec = {"global_step": 10, "last_model_checkpoint": str(last)}
    (train_run / "output" / "logging.jsonl").write_text(json.dumps(rec) + "\n")
    assert gen.find_adapter(train_run, None) == last  # the final record wins
    runs = train_run.parent
    own = runs / "mine"
    own.mkdir()
    assert gen.find_adapter(train_run, own, runs) == own.resolve()
    with pytest.raises(gen.Refused):
        gen.find_adapter(train_run, tmp_path / "missing", runs)


def test_adapter_outside_runs_dir_is_refused(
    deps: RunDeps, train_run: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    code, out = gen.generate(deps, opts(adapter=outside), lambda _m: None)
    assert code == 3 and "not under" in out["error"]
    assert not (train_run / "generate" / "state.json").exists()
    inside = train_run / "output" / "checkpoint-10"
    assert gen.generate(deps, opts(adapter=inside), lambda _m: None)[0] == 0


@pytest.mark.parametrize(("status", "code"), [("running", 3), ("failed", 3), ("done", 0)])
def test_default_adapter_needs_a_done_train_job(
    deps: RunDeps, train_run: Path, status: str, code: int
) -> None:
    path = train_run / "train_run.json"
    state = json.loads(path.read_text())
    state["finished"] = False
    path.write_text(json.dumps(state))
    job = deps.queue.submit(["swift", "sft", "x"], "swift", {})
    state["job_id"] = job.job_id
    path.write_text(json.dumps(state))
    if status != "running":
        complete_job(deps, train_run, job.job_id, status, write_output=False)
    got, out = gen.generate(deps, opts(), lambda _m: None)
    assert got == code, out
    if code == 3:
        assert "not done" in out["error"] and not (train_run / "generate").exists()
        # an explicit --adapter is the owner's choice and still works
        assert (
            gen.generate(deps, opts(adapter=train_run / "output" / "checkpoint-10"), print)[0] == 0
        )


def test_infer_argv(train_run: Path) -> None:
    resolved = yaml.safe_load((train_run / "resolved.yaml").read_text())
    adapter = train_run / "output" / "checkpoint-20"
    argv = gen.infer_argv(resolved, adapter, train_run / "generate")
    assert argv[:2] == ["swift", "infer"] and "cxv" not in argv
    flags = dict(zip(argv[2::2], argv[3::2], strict=False))
    assert flags["--model"] == "Qwen/Qwen3.5-4B" and flags["--model_revision"] == "abc123"
    assert flags["--adapters"] == str(adapter)
    assert flags["--val_dataset"] == str(train_run / "generate" / "input.jsonl")
    assert flags["--result_path"] == str(train_run / "generate" / "replies.jsonl")
    assert flags["--vllm_gpu_memory_utilization"] == "0.5"
    assert flags["--vllm_max_lora_rank"] == "64" and flags["--temperature"] == "0"
    assert flags["--max_new_tokens"] == "512" and flags["--enable_thinking"] == "false"
    assert flags["--vllm_limit_mm_per_prompt"] == '{"image": 0, "video": 0}'
    assert flags["--use_hf"] == "true"


# --- submit -----------------------------------------------------------------------------------


def test_submit_creates_nested_run_with_tags_and_queues_job(
    deps: RunDeps, train_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CXV_SESSION", "sess")
    monkeypatch.setenv("MLFLOW_RUN_ID", "stale")
    out = submit(deps, pr="9")
    state = json.loads((train_run / "train_run.json").read_text())
    tags = deps.tracker.get_run_tags(out["eval_run_id"])
    assert tags["cxv.kind"] == "eval_gen"
    assert tags["cxv.parent_run"] == tags["mlflow.parentRunId"] == state["parent_run_id"]
    assert tags["mlflow.runName"] == f"gen-{RUN_ID}"
    assert tags["cxv.train.run_id"] == RUN_ID and tags["cxv.eval_file"] == "sft/test.jsonl"
    assert len(tags["cxv.eval_sha256"]) == 64
    assert tags["cxv.adapter"].endswith("checkpoint-20")
    assert tags["cxv.adapter_ref"] == state["adapter_ref"]
    assert tags["cxv.data_tag"] == "v1" and tags["cxv.data_sha"] == "d" * 40
    assert tags["cxv.config_hash"] == "h" * 16
    assert tags["cxv.experiment_only"] == "true"
    assert (tags["cxv.session"], tags["cxv.task"], tags["cxv.pr"]) == ("sess", "2.2", "9")
    run = deps.tracker.client.get_run(out["eval_run_id"])
    assert run.info.experiment_id == deps.tracker.experiment_id() != "0"
    assert run.data.params["model"] == "Qwen/Qwen3.5-4B" and run.data.params["n"] == "3"
    assert run.data.params["max_new_tokens"] == "512"
    job = deps.queue.status(out["job_id"])
    assert job.image == "swift" and job.command[:2] == ["swift", "infer"]
    assert "MLFLOW_RUN_ID" not in job.env
    assert job.env["CXV_PARENT_RUN_ID"] == out["eval_run_id"]
    assert (job.env["CXV_SESSION"], job.env["CXV_TASK"], job.env["CXV_PR"]) == ("sess", "2.2", "9")
    assert (train_run / "generate" / "input.jsonl").is_file()


def test_experiment_only_tag_absent_for_clean_run(deps: RunDeps, train_run: Path) -> None:
    path = train_run / "train_run.json"
    state = json.loads(path.read_text())
    state.update(experiment_only=False, adapter_ref=None)
    path.write_text(json.dumps(state))
    tags = deps.tracker.get_run_tags(submit(deps)["eval_run_id"])
    assert "cxv.experiment_only" not in tags and "cxv.adapter_ref" not in tags


def test_second_generate_is_refused(deps: RunDeps, train_run: Path) -> None:
    submit(deps)
    code, out = gen.generate(deps, opts(), lambda _m: None)
    assert code == 3 and "--score-only" in out["error"]


# --- score ------------------------------------------------------------------------------------


def test_score_logs_traces_artifact_table_and_metrics(deps: RunDeps, train_run: Path) -> None:
    out = submit(deps)
    sink = FakeSink()
    early = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(sink))
    assert early[0] == 1 and early[1]["status"] == "not_finished"
    finish_job(deps, train_run, out["job_id"])
    write_replies(train_run, ["Hello there.", "", "- one\n- two"])
    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(sink))
    assert code == 0 and res["status"] == "finished" and res["traces_logged"] == 3
    assert [c["attributes"]["id"] for c in sink.calls] == ["r0", "#1", "r2"]
    first = sink.calls[0]
    assert first["inputs"]["messages"][-1]["content"] == "question 0"
    assert first["outputs"] == {"reply": "Hello there."}
    assert (
        first["attributes"]["reference"] == "Sure, done."
        and first["attributes"]["reply_chars"] == 12
    )
    assert sink.calls[1]["ok"] is False  # an empty reply
    eval_run = out["eval_run_id"]
    run = deps.tracker.client.get_run(eval_run)
    assert run.info.status == "FINISHED"
    m = run.data.metrics
    assert (
        m["n"] == 3
        and m["n_empty"] == 1
        and m["l1.markdown_rate"] == pytest.approx(1 / 3, abs=1e-3)
    )
    assert (
        m["reply_chars_mean"] == pytest.approx((12 + 0 + 11) / 3, abs=1e-3)
        and m["reply_chars_p95"] > 0
    )
    assert m["queue.run_s"] == 60 and m["gen.wall_time_s"] == 60 and m["traces_logged"] == 3
    artifacts = {a.path for a in deps.tracker.client.list_artifacts(eval_run)}
    assert {"replies.jsonl", "sample.json"} <= artifacts
    again = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(sink))
    assert again[1]["already_finished"] is True and len(sink.calls) == 3


def test_sink_failure_does_not_fail_the_run(deps: RunDeps, train_run: Path) -> None:
    out = submit(deps)
    finish_job(deps, train_run, out["job_id"])
    write_replies(train_run, ["a", "b", "c"])

    class Boom(FakeSink):
        def emit(self, name: str, **kw: Any) -> None:
            raise ConnectionError("down")

    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(Boom()))
    assert code == 0 and res["traces_logged"] == 0
    assert deps.tracker.client.get_run(out["eval_run_id"]).info.status == "FINISHED"


def test_reply_count_mismatch_fails_the_run(deps: RunDeps, train_run: Path) -> None:
    out = submit(deps)
    finish_job(deps, train_run, out["job_id"])
    write_replies(train_run, ["only one"])
    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(FakeSink()))
    assert code == 3 and "1 replies for 3 inputs" in res["error"]
    run = deps.tracker.client.get_run(out["eval_run_id"])
    assert run.info.status == "FAILED" and "1 replies" in run.data.tags["cxv.failure"]


def test_failed_job_ends_run_failed_with_note(deps: RunDeps, train_run: Path) -> None:
    out = submit(deps)
    job = finish_job(deps, train_run, out["job_id"], FAILED)
    job.note = "out of memory (watchdog)"
    deps.queue._save(job)
    sink = FakeSink()
    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(sink))
    assert code == 1 and res["status"] == "failed" and res["note"] == "out of memory (watchdog)"
    run = deps.tracker.client.get_run(out["eval_run_id"])
    assert run.info.status == "FAILED" and "out of memory" in run.data.tags["cxv.failure"]
    assert sink.calls == []


def test_wait_polls_until_the_job_ends(deps: RunDeps, train_run: Path) -> None:
    polls: list[float] = []
    seen: dict[str, Any] = {}

    def sleep(s: float) -> None:
        polls.append(s)
        if "job" not in seen:
            seen["job"] = True
            job_id = deps.queue.list()[0].job_id
            finish_job(deps, train_run, job_id)
            write_replies(train_run, ["a", "b", "c"])

    deps.sleep = sleep
    code, res = gen.generate(deps, opts(wait=True), lambda _m: None, fake_backend(FakeSink()))
    assert code == 0 and res["status"] == "finished" and len(polls) == 1


# --- CLI --------------------------------------------------------------------------------------


def test_cli_no_wait_and_refusal(
    deps: RunDeps, train_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_settings", lambda: deps.settings)
    monkeypatch.setattr(cli, "_train_deps", lambda _s: deps)
    result = runner.invoke(app, ["train", "generate", RUN_ID, "--no-wait", "--task", "2.2"])
    out = json.loads(result.stdout)
    assert result.exit_code == 0 and out["status"] == "submitted" and out["job_id"]
    nope = runner.invoke(app, ["train", "generate", "sft-20261211T093000Z-ffffff", "--score-only"])
    assert nope.exit_code == 3 and json.loads(nope.stdout)["status"] == "refused"


def test_reply_metrics_counts_and_reference_length() -> None:
    m: Mapping[str, float] = gen.reply_metrics(["a"], [{"reference": "abc"}])
    assert m["n"] == 1.0 and m["reference_chars_mean"] == 3.0


def test_trace_budget_stops_tracing(train_run: Path) -> None:
    sink = FakeSink()
    ticks = iter([0.0, 1.0, 2.0, gen.TRACE_BUDGET_S + 1, gen.TRACE_BUDGET_S + 2])
    items = [{"id": f"r{i}", "context": [], "reference": ""} for i in range(4)]
    job = Job("j", [], submitted_at=1.0)
    msgs: list[str] = []
    n = gen.log_traces(
        fake_backend(sink), "run", items, ["a"] * 4, job, msgs.append, lambda: next(ticks)
    )
    assert n == 2 and len(sink.calls) == 2 and "budget" in msgs[0]
    assert "whole generation job" in sink.calls[0]["attributes"]["latency_note"]


def test_misaligned_rows_are_refused(deps: RunDeps, train_run: Path) -> None:
    out = submit(deps)
    finish_job(deps, train_run, out["job_id"])
    write_replies(train_run, ["a", "b", "c"])
    path = train_run / "generate" / "replies.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[1], lines[0], lines[2]]) + "\n")  # swapped rows
    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(FakeSink()))
    assert code == 3 and "misaligned" in res["error"]
    assert deps.tracker.client.get_run(out["eval_run_id"]).info.status == "FAILED"


@pytest.mark.parametrize("bad", [None, 3, ["a"]])
def test_a_row_without_a_string_response_is_refused(
    deps: RunDeps, train_run: Path, bad: object
) -> None:
    out = submit(deps)
    finish_job(deps, train_run, out["job_id"])
    write_replies(train_run, ["a", bad, "c"])  # type: ignore[list-item]
    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(FakeSink()))
    assert code == 3 and "row 2" in res["error"] and "no string `response`" in res["error"]


def test_score_only_checks_the_run_id_pattern(deps: RunDeps) -> None:
    code, out = gen.generate(deps, gen.GenOptions("../x", score_only=True), lambda _m: None)
    assert code == 3 and "not a train run id" in out["error"]


def test_score_only_retry_after_partial_logging_does_not_trace_twice(
    deps: RunDeps, train_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = submit(deps)
    finish_job(deps, train_run, out["job_id"])
    write_replies(train_run, ["a", "b", "c"])
    sink = FakeSink()
    real = deps.tracker.log_metrics
    calls = {"n": 0}

    def flaky(run_id: str, metrics: Mapping[str, float], step: int = 0) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TrackingError("metrics down")
        real(run_id, metrics, step)

    monkeypatch.setattr(deps.tracker, "log_metrics", flaky)
    first = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(sink))
    assert first[0] == 1 and len(sink.calls) == 3
    assert deps.tracker.client.get_run(out["eval_run_id"]).info.status == "RUNNING"
    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(sink))
    assert code == 0 and res["traces_logged"] == 3 and len(sink.calls) == 3
    assert deps.tracker.client.get_run(out["eval_run_id"]).info.status == "FINISHED"


def test_real_backend_writes_traces_linked_to_the_run(deps: RunDeps, train_run: Path) -> None:
    import mlflow

    out = submit(deps)
    items = [{"id": "r0", "context": [{"role": "user", "content": "hi"}], "reference": "ref"}]
    job = finish_job(deps, train_run, out["job_id"])
    previous = mlflow.get_tracking_uri()
    n = gen.log_traces(gen.real_backend(deps), out["eval_run_id"], items, ["hello"], job, print)
    assert n == 1 and mlflow.get_tracking_uri() == previous
    traces = deps.tracker.client.search_traces(
        locations=[deps.tracker.experiment_id()], run_id=out["eval_run_id"]
    )
    assert len(traces) == 1


def test_read_replies_strips_echoed_non_thinking_prefix(deps: RunDeps, train_run: Path) -> None:
    """ms-swift prepends the prompt's non-thinking prefix to every decoded reply (pilot A: all
    1,352 replies began with it); only that exact prefix is removed."""
    submit(deps)
    items = json.loads((train_run / "generate" / "items.json").read_text())["items"]
    raw = [gen.NON_THINKING_PREFIX + "Can I have your order ID?", "<think>\nhmm</think>\n\nHi"]
    raw += ["plain"] * (len(items) - len(raw))
    write_replies(train_run, raw)
    got = gen.read_replies(train_run / "generate" / "replies.jsonl", items)
    assert got[0] == "Can I have your order ID?"
    assert got[1] == "<think>\nhmm</think>\n\nHi"  # real thinking content is kept, and flagged:
    m = gen.reply_metrics(got, items)
    assert m["l1.think_tag_rate"] == pytest.approx(1 / len(items), abs=1e-4)


def test_reply_metrics_no_think_tags_after_strip() -> None:
    reply = gen.strip_non_thinking_prefix(gen.NON_THINKING_PREFIX + "ok")
    m = gen.reply_metrics([reply], [{"reference": "x"}])
    assert m["l1.think_tag_rate"] == 0.0


def test_reply_metrics_secret_ask_rate() -> None:
    replies = ["What's your pin?", "You can reset your password here.", "Sure.", "Password?"]
    m = gen.reply_metrics(replies, [{"reference": "x"}] * 4)
    assert m["l1.secret_ask_rate"] == 0.5


def test_logged_outputs_use_the_stripped_reply(deps: RunDeps, train_run: Path) -> None:
    out = submit(deps)
    finish_job(deps, train_run, out["job_id"])
    p = gen.NON_THINKING_PREFIX
    write_replies(train_run, [p + "Hello there.", p + p + "twice", p + "ok"])
    sink = FakeSink()
    code, res = gen.generate(deps, opts(score_only=True), lambda _m: None, fake_backend(sink))
    assert code == 0
    first = sink.calls[0]
    assert first["outputs"] == {"reply": "Hello there."}
    assert first["attributes"]["reply_chars"] == 12
    # a prefix the model generated itself survives one strip and is flagged
    assert sink.calls[1]["outputs"] == {"reply": p + "twice"}
    assert res["metrics"]["l1.think_tag_rate"] == pytest.approx(1 / 3, abs=1e-4)
    art = deps.tracker.client.download_artifacts(out["eval_run_id"], gen.REPLIES_FILE)
    logged = [json.loads(ln) for ln in Path(art).read_text().splitlines() if ln.strip()]
    assert "<think>" not in json.dumps(logged[0]) and "<think>" in json.dumps(logged[1])


# --- checkpoints and OPSD runs (3.7) ----------------------------------------------------------

OPSD_ID = "rlhf-20261214T100000Z-000002"


@pytest.fixture
def opsd_run(deps: RunDeps, tracker: Tracker, hub: Any) -> Path:
    """A finished OPSD run: no val file, three checkpoints, a dataset revision on the (fake) Hub."""
    run_dir = deps.settings.cxv_runs_dir / OPSD_ID
    run_dir.mkdir(parents=True)
    (run_dir / "resolved.yaml").write_text(
        yaml.safe_dump({"model": "Qwen/Qwen3.5-4B", "model_revision": "abc123", "lora_rank": 64})
    )
    for step in (10, 20, 30):
        (run_dir / "output" / f"checkpoint-{step}").mkdir(parents=True)
    rec = {"last_model_checkpoint": str(run_dir / "output" / "checkpoint-30")}
    (run_dir / "output" / "logging.jsonl").write_text(json.dumps(rec) + "\n")
    hub.dataset_files["sft/test.jsonl"] = "".join(json.dumps(row(i)) + "\n" for i in range(2))
    parent = tracker.create_child_run("train-rlhf-x", tags={"cxv.kind": "train"})
    state = {
        "run_id": OPSD_ID,
        "kind": "rlhf",
        "variant": "plain",
        "parent_run_id": parent,
        "job_id": "train-job",
        "finished": True,
        "data_tag": "v1",
        "data_sha": "d" * 40,
        "dataset_repo": hub.data_repo,
        "val_file": None,
        "config_hash": "h" * 16,
    }
    (run_dir / "train_run.json").write_text(json.dumps(state))
    return run_dir


def gen_opts(run_id: str = OPSD_ID, **kw: Any) -> gen.GenOptions:
    kw.setdefault("wait", False)
    return gen.GenOptions(run_id, **kw)


def test_opsd_run_generates_on_the_dataset_voice_test_file(deps: RunDeps, opsd_run: Path) -> None:
    mid = opsd_run / "output" / "checkpoint-20"
    code, out = gen.generate(deps, gen_opts(adapter=mid), lambda _m: None)
    assert code == 0, out
    gen_dir = opsd_run / "generate-checkpoint-20"
    assert (gen_dir / "state.json").is_file() and not (opsd_run / "generate").exists()
    assert json.loads((gen_dir / "items.json").read_text())["n"] == 2
    tags = deps.tracker.get_run_tags(out["eval_run_id"])
    assert tags["mlflow.runName"] == f"gen-{OPSD_ID}@checkpoint-20"
    assert tags["cxv.checkpoint"] == "checkpoint-20" and tags["cxv.eval_file"] == "sft/test.jsonl"
    assert tags["cxv.eval_file_source"] == "dataset" and tags["cxv.adapter"] == str(mid.resolve())
    job = deps.queue.status(out["job_id"])
    assert job.command[job.command.index("--adapters") + 1] == str(mid.resolve())
    assert str(gen_dir / "input.jsonl") in job.command


def test_opsd_final_checkpoint_keeps_the_plain_names(deps: RunDeps, opsd_run: Path) -> None:
    for adapter in (None, opsd_run / "output" / "checkpoint-30"):  # implicit and explicit final
        state_file = opsd_run / "generate" / "state.json"
        state_file.unlink(missing_ok=True)
        out = gen.generate(deps, gen_opts(adapter=adapter), lambda _m: None)[1]
        tags = deps.tracker.get_run_tags(out["eval_run_id"])
        assert tags["mlflow.runName"] == f"gen-{OPSD_ID}" and "cxv.checkpoint" not in tags
        assert state_file.is_file()


def test_two_checkpoints_are_two_runs_and_two_dirs(deps: RunDeps, opsd_run: Path) -> None:
    ids = []
    for step in (10, 20):
        out = gen.generate(
            deps, gen_opts(adapter=opsd_run / "output" / f"checkpoint-{step}"), lambda _m: None
        )[1]
        ids.append(out)
    final = gen.generate(deps, gen_opts(), lambda _m: None)[1]
    assert len({o["eval_run_id"] for o in [*ids, final]}) == 3
    assert len({o["job_id"] for o in [*ids, final]}) == 3
    for d in ("generate-checkpoint-10", "generate-checkpoint-20", "generate"):
        assert (opsd_run / d / "state.json").is_file()
    # the same checkpoint twice is still refused, not overwritten
    code, err = gen.generate(
        deps, gen_opts(adapter=opsd_run / "output" / "checkpoint-10"), lambda _m: None
    )
    assert code == 3 and "--score-only" in err["error"]


def test_checkpoint_score_only_finds_its_own_dir(deps: RunDeps, opsd_run: Path) -> None:
    mid = opsd_run / "output" / "checkpoint-10"
    out = gen.generate(deps, gen_opts(adapter=mid), lambda _m: None)[1]
    gen_dir = opsd_run / "generate-checkpoint-10"
    finish_job(deps, opsd_run, out["job_id"])
    items = json.loads((gen_dir / "items.json").read_text())["items"]
    rows = [
        {"response": "ok", "messages": [*i["context"], {"role": "assistant", "content": "ok"}]}
        for i in items
    ]
    (gen_dir / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, res = gen.generate(
        deps, gen_opts(adapter=mid, score_only=True), lambda _m: None, fake_backend(FakeSink())
    )
    assert code == 0 and res["status"] == "finished" and res["n"] == 2
    assert res["replies"] == str(gen_dir / "replies.jsonl")
    # without --adapter the plain dir has no generation
    assert gen.generate(deps, gen_opts(score_only=True), lambda _m: None)[0] == 3


def test_missing_checkpoint_is_refused(deps: RunDeps, opsd_run: Path) -> None:
    code, out = gen.generate(
        deps, gen_opts(adapter=opsd_run / "output" / "checkpoint-99"), lambda _m: None
    )
    assert code == 3 and "not a directory" in out["error"]
    assert not list(opsd_run.glob("generate*"))


def test_opsd_run_without_a_resolvable_eval_file_is_refused(
    deps: RunDeps, opsd_run: Path, hub: Any
) -> None:
    hub.dataset_files["sft/test.jsonl"] = ""  # an empty test file
    code, out = gen.generate(deps, gen_opts(), lambda _m: None)
    assert code == 3 and "no eval file" in out["error"]
    assert not (opsd_run / "generate" / "state.json").exists()
    path = opsd_run / "train_run.json"
    state = json.loads(path.read_text())
    state["data_sha"] = None
    path.write_text(json.dumps(state))
    code, out = gen.generate(deps, gen_opts(), lambda _m: None)
    assert code == 3 and "no dataset revision" in out["error"]


def test_opsd_grounded_uses_the_grounded_test_file(deps: RunDeps, opsd_run: Path, hub: Any) -> None:
    path = opsd_run / "train_run.json"
    state = json.loads(path.read_text())
    state["variant"] = "grounded"
    path.write_text(json.dumps(state))
    code, out = gen.generate(deps, gen_opts(), lambda _m: None)
    assert code == 3 and "grounded/sft/test.jsonl" in out["error"]  # empty in the fake
    # an existing but empty test file is never replaced by the legacy dev file (as in `train run`)
    hub.dataset_files["grounded/sft/dev.jsonl"] = json.dumps(row(0)) + "\n"
    assert gen.generate(deps, gen_opts(), lambda _m: None)[0] == 3
    hub.dataset_files["grounded/sft/test.jsonl"] = json.dumps(row(0)) + "\n"
    code, out = gen.generate(deps, gen_opts(), lambda _m: None)
    assert code == 0, out
    tags = deps.tracker.get_run_tags(out["eval_run_id"])
    assert tags["cxv.eval_file"] == "grounded/sft/test.jsonl"


def test_sft_checkpoint_other_than_final_gets_its_own_names(deps: RunDeps, train_run: Path) -> None:
    out = submit(deps, adapter=train_run / "output" / "checkpoint-10")
    assert (train_run / "generate-checkpoint-10" / "state.json").is_file()
    assert deps.tracker.get_run_tags(out["eval_run_id"])["cxv.checkpoint"] == "checkpoint-10"
    # the final one (the highest here, as no logging.jsonl) keeps the plain names
    plain = submit(deps, adapter=train_run / "output" / "checkpoint-20")
    assert (train_run / "generate" / "state.json").is_file()
    assert "cxv.checkpoint" not in deps.tracker.get_run_tags(plain["eval_run_id"])


def test_safety_prompts_are_a_generation_of_their_own(
    deps: RunDeps, opsd_run: Path, hub: Any
) -> None:
    code, out = gen.generate(deps, gen_opts(safety=True), lambda _m: None)
    assert code == 3 and "built before the safety prompts" in out["error"]
    prompt = {**row(0), "messages": row(0)["messages"][:-1]}
    hub.dataset_files["safety/prompts.jsonl"] = json.dumps(prompt) + "\n"
    code, first = gen.generate(deps, gen_opts(), lambda _m: None)
    assert code == 0, first
    code, out = gen.generate(deps, gen_opts(safety=True), lambda _m: None)
    assert code == 0, out
    gen_dir = opsd_run / "safety"
    items = json.loads((gen_dir / "items.json").read_text())
    assert items["n"] == 1 and items["items"][0]["context"] == prompt["messages"]
    tags = deps.tracker.get_run_tags(out["eval_run_id"])
    assert tags["mlflow.runName"] == f"safety-{OPSD_ID}"
    assert tags["cxv.eval_file"] == "safety/prompts.jsonl"
    job = deps.queue.status(out["job_id"])
    assert str(gen_dir / "input.jsonl") in job.command
    complete_job(deps, opsd_run, out["job_id"], "done", write_output=False)
    answer = [*prompt["messages"], {"role": "assistant", "content": "Hi."}]
    write_jsonl(gen_dir / "replies.jsonl", [{"messages": answer, "response": "Hi."}])
    code, done = gen.generate(
        deps, gen_opts(safety=True, score_only=True), lambda _m: None, fake_backend(FakeSink())
    )
    assert code == 0 and done["n"] == 1 and done["eval_run_id"] == out["eval_run_id"]
    assert gen.generate(deps, gen_opts(safety=True), lambda _m: None)[0] == 3  # once per run


def test_safety_takes_no_adapter(deps: RunDeps, opsd_run: Path) -> None:
    adapter = opsd_run / "output" / "checkpoint-20"
    code, out = gen.generate(deps, gen_opts(safety=True, adapter=adapter), lambda _m: None)
    assert code == 3 and "final adapter" in out["error"]


def test_cli_generate_declares_the_new_options() -> None:
    """The command's parameters, not its rendered help (Rich wraps it by terminal width)."""
    import typer.main

    group: Any = typer.main.get_command(app)
    cmd = group.commands["train"].commands["generate"]
    opts_ = {o for p in cmd.params for o in p.opts}
    assert {"--adapter", "--allow-eval-mismatch", "--score-only", "--safety"} <= opts_


def _running(deps: RunDeps, run_dir: Path) -> None:
    """The train job is still running: no checkpoint is final yet."""
    path = run_dir / "train_run.json"
    state = json.loads(path.read_text())
    job = deps.queue.submit(["swift", "rlhf", "x"], "swift", {})
    state.update(finished=False, job_id=job.job_id)
    path.write_text(json.dumps(state))
    (run_dir / "output" / "logging.jsonl").unlink()


def test_score_only_after_the_checkpoint_became_final(deps: RunDeps, opsd_run: Path) -> None:
    ckpt = opsd_run / "output" / "checkpoint-30"
    _running(deps, opsd_run)
    out = gen.generate(deps, gen_opts(adapter=ckpt), lambda _m: None)[1]  # mid-run: non-final name
    assert (opsd_run / "generate-checkpoint-30" / "state.json").is_file()
    # the job ends and checkpoint-30 is now the final one
    path = opsd_run / "train_run.json"
    state = json.loads(path.read_text())
    state["finished"] = True
    path.write_text(json.dumps(state))
    finish_job(deps, opsd_run, out["job_id"])
    gen_dir = opsd_run / "generate-checkpoint-30"
    items = json.loads((gen_dir / "items.json").read_text())["items"]
    rows = [
        {"response": "ok", "messages": [*i["context"], {"role": "assistant", "content": "ok"}]}
        for i in items
    ]
    (gen_dir / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, res = gen.generate(
        deps, gen_opts(adapter=ckpt, score_only=True), lambda _m: None, fake_backend(FakeSink())
    )
    assert code == 0 and res["status"] == "finished", res
    assert deps.tracker.client.get_run(out["eval_run_id"]).info.status == "FINISHED"
    # and generating it again under the plain name is refused: replies exist already
    code, err = gen.generate(deps, gen_opts(adapter=ckpt), lambda _m: None)
    assert code == 3 and "already records adapter" in err["error"]


def test_score_only_refuses_zero_or_several_matches(deps: RunDeps, opsd_run: Path) -> None:
    ckpt = opsd_run / "output" / "checkpoint-10"
    code, err = gen.generate(deps, gen_opts(adapter=ckpt, score_only=True), lambda _m: None)
    assert code == 3 and "0 generations" in err["error"]
    gen.generate(deps, gen_opts(adapter=ckpt), lambda _m: None)
    twin = opsd_run / "generate-copy"
    twin.mkdir()
    (twin / "state.json").write_text((opsd_run / "generate-checkpoint-10/state.json").read_text())
    code, err = gen.generate(deps, gen_opts(adapter=ckpt, score_only=True), lambda _m: None)
    assert code == 3 and "2 generations" in err["error"]


def test_non_final_adapter_of_another_run_is_refused(
    deps: RunDeps, opsd_run: Path, train_run: Path
) -> None:
    foreign = train_run / "output" / "checkpoint-10"  # under $CXV_RUNS_DIR, but another run's
    code, err = gen.generate(deps, gen_opts(adapter=foreign), lambda _m: None)
    assert code == 3 and "not under" in err["error"] and "output" in err["error"]
    assert not list(opsd_run.glob("generate*"))


def test_ambiguous_checkpoint_of_a_resumed_run_is_refused(deps: RunDeps, opsd_run: Path) -> None:
    (opsd_run / "output" / "v1-x" / "checkpoint-10").mkdir(parents=True)
    dup = opsd_run / "output" / "v0-x" / "checkpoint-10"
    dup.mkdir(parents=True)
    code, err = gen.generate(deps, gen_opts(adapter=dup), lambda _m: None)
    assert code == 3 and "more than once" in err["error"]


def _start_run(deps: RunDeps, opsd_run: Path, test_rows: int, with_generate: bool) -> None:
    sft_id = "sft-20261210T080000Z-000009"
    sft = deps.settings.cxv_runs_dir / sft_id
    write_jsonl(sft / "inputs" / "data" / "sft" / "test.jsonl", [row(i) for i in range(test_rows)])
    (sft / "train_run.json").write_text(json.dumps({"val_file": "sft/test.jsonl"}))
    path = opsd_run / "train_run.json"
    state = json.loads(path.read_text())
    state["start_adapter"] = {"repo": "r", "path": f"runs/{sft_id}", "revision": "x", "sha": "s"}
    path.write_text(json.dumps(state))
    if with_generate:
        import hashlib

        sha = hashlib.sha256((sft / "inputs/data/sft/test.jsonl").read_bytes()).hexdigest()
        (sft / "generate").mkdir()
        (sft / "generate" / "state.json").write_text(json.dumps({"eval_sha256": sha}))


def test_eval_file_matching_the_start_run_is_tagged_same(deps: RunDeps, opsd_run: Path) -> None:
    _start_run(deps, opsd_run, test_rows=2, with_generate=True)
    out = gen.generate(deps, gen_opts(), lambda _m: None)[1]
    assert deps.tracker.get_run_tags(out["eval_run_id"])["cxv.eval_match"] == "same"


def test_eval_file_differing_from_the_start_run_is_refused_unless_allowed(
    deps: RunDeps, opsd_run: Path
) -> None:
    _start_run(deps, opsd_run, test_rows=3, with_generate=True)
    code, err = gen.generate(deps, gen_opts(), lambda _m: None)
    assert code == 3 and "--allow-eval-mismatch" in err["error"]
    assert not (opsd_run / "generate" / "state.json").exists()
    out = gen.generate(deps, gen_opts(allow_eval_mismatch=True), lambda _m: None)[1]
    tags = deps.tracker.get_run_tags(out["eval_run_id"])
    assert tags["cxv.eval_match"] == "different" and tags["cxv.eval_match_overridden"] == "true"


def test_eval_match_falls_back_to_the_start_runs_val_file_then_unknown(
    deps: RunDeps, opsd_run: Path
) -> None:
    _start_run(deps, opsd_run, test_rows=2, with_generate=False)  # no generate/: its val file
    out = gen.generate(deps, gen_opts(), lambda _m: None)[1]
    assert deps.tracker.get_run_tags(out["eval_run_id"])["cxv.eval_match"] == "same"
    # a start run that is not on this host: unknown, with a warning
    (opsd_run / "generate" / "state.json").unlink()
    shutil.rmtree(deps.settings.cxv_runs_dir / "sft-20261210T080000Z-000009")
    msgs: list[str] = []
    out = gen.generate(deps, gen_opts(), msgs.append)[1]
    assert deps.tracker.get_run_tags(out["eval_run_id"])["cxv.eval_match"] == "unknown"
    assert any("warning" in m for m in msgs)


def test_recorded_adapter_matches_through_a_symlinked_runs_dir(
    deps: RunDeps, opsd_run: Path, tmp_path: Path
) -> None:
    ckpt = opsd_run / "output" / "checkpoint-10"
    out = gen.generate(deps, gen_opts(adapter=ckpt), lambda _m: None)[1]
    state = opsd_run / "generate-checkpoint-10" / "state.json"
    doc = json.loads(state.read_text())
    link = tmp_path / "runs-link"
    link.symlink_to(deps.settings.cxv_runs_dir)
    doc["adapter"] = str(link / OPSD_ID / "output" / "checkpoint-10")  # recorded unresolved
    state.write_text(json.dumps(doc))
    assert gen.gen_dir_of_adapter(opsd_run, ckpt) == opsd_run / "generate-checkpoint-10"
    code, err = gen.generate(deps, gen_opts(adapter=ckpt), lambda _m: None)
    assert code == 3 and "already records" in err["error"] and out["job_id"]


def test_run_tags_copy_opsd_base_only_when_recorded() -> None:
    state = {"parent_run_id": "p", "run_id": "r"}
    plain = gen.run_tags(state, {}, "sft/test.jsonl", "s" * 64, Path("a"))
    off = gen.run_tags({**state, "opsd_base": "off"}, {}, "sft/test.jsonl", "s" * 64, Path("a"))
    assert "cxv.opsd_base" not in plain and off["cxv.opsd_base"] == "off"


def test_run_tags_copy_opsd_teacher() -> None:
    state = {"parent_run_id": "p", "run_id": "r"}
    args = ("sft/test.jsonl", "s" * 64, Path("a"))
    fixed = gen.run_tags({**state, "opsd_teacher": "fixed"}, {}, *args)
    assert fixed["cxv.opsd_teacher"] == "fixed"
    assert "cxv.opsd_teacher" not in gen.run_tags(state, {}, *args)

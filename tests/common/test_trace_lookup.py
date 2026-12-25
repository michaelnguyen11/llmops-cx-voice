"""``MlflowTraceSink.on_server``: a trace counts only when the tracking server has it (4.3)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import pytest

from cx_voice.common import judge_trace


@pytest.fixture
def sink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[judge_trace.MlflowTraceSink]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(judge_trace, "LOOKUP_DELAYS_S", (0.0, 0.0, 0.0))
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    client = mlflow.MlflowClient()
    exp = client.create_experiment("t", artifact_location=str(tmp_path / "artifacts"))
    yield judge_trace.MlflowTraceSink(exp, client.create_run(exp).info.run_id)
    mlflow.flush_trace_async_logging()
    mlflow.set_tracking_uri(previous)


def emit(sink: judge_trace.MlflowTraceSink, cid: str) -> str:
    return sink.emit(
        "judge.x", inputs={"custom_id": cid}, outputs={"winner": "A"}, attributes={}, tags={},
        start_ns=1_000, end_ns=2_000, ok=True,
    )  # fmt: skip


def test_every_page_is_read(
    sink: judge_trace.MlflowTraceSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge_trace, "LOOKUP_PAGE", 2)
    ids = {f"c{i}": emit(sink, f"c{i}") for i in range(5)}
    assert sink.on_server(ids) == set(ids)
    assert sink.on_server({**ids, "gone": "tr-unknown"}) == set(ids)


def test_a_trace_of_another_run_or_item_does_not_count(sink: judge_trace.MlflowTraceSink) -> None:
    client = mlflow.MlflowClient()
    exp = client.get_run(str(sink._run_id)).info.experiment_id
    other = judge_trace.MlflowTraceSink(exp, client.create_run(exp).info.run_id)
    assert sink.on_server({"c1": emit(other, "c1")}) == set()
    assert sink.on_server({"c2": emit(sink, "c1")}) == set()


def test_an_unfinished_trace_does_not_count(sink: judge_trace.MlflowTraceSink) -> None:
    span = sink._client.start_trace(
        "open", inputs={"custom_id": "c1"}, experiment_id=sink._experiment_id, run_id=sink._run_id
    )
    assert sink.on_server({"c1": span.trace_id}) == set()
    sink._client.end_trace(span.trace_id)
    assert sink.on_server({"c1": span.trace_id}) == {"c1"}


def test_late_traces_are_waited_for_and_errors_find_nothing(
    sink: judge_trace.MlflowTraceSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = {"c1": emit(sink, "c1")}
    real, calls = sink._client.search_traces, 0

    def flaky(**kw: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError("down")
        return real(**kw)

    monkeypatch.setattr(sink._client, "search_traces", flaky)
    assert sink.on_server(ids) == {"c1"} and calls == 3

    def down(**_kw: Any) -> Any:
        nonlocal calls
        calls += 1
        raise ConnectionError("down")

    calls = 0
    monkeypatch.setattr(sink._client, "search_traces", down)
    assert sink.on_server(ids) == set() and calls == 3  # bounded


def test_a_failing_page_keeps_the_pages_already_read(
    sink: judge_trace.MlflowTraceSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge_trace, "LOOKUP_PAGE", 2)
    ids = {f"c{i}": emit(sink, f"c{i}") for i in range(5)}
    real = sink._client.search_traces

    def page_two_fails(**kw: Any) -> Any:
        if kw["page_token"]:
            raise ConnectionError("down")
        return real(**kw)

    monkeypatch.setattr(sink._client, "search_traces", page_two_fails)
    assert len(sink.on_server(ids)) == 2
    monkeypatch.setattr(sink._client, "search_traces", real)
    assert sink.on_server(ids) == set(ids)

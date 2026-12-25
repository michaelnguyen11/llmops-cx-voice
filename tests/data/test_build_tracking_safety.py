"""Build tracking under stress (task 1.7): signals, privacy canary, a dead server, alias rules."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any

import pytest
from build_helpers import write_config
from pydantic import SecretStr
from redact_helpers import find_all
from test_build_tracking import (  # type: ignore[import-not-found]
    GIT,
    TracedStub,
    build,
    opts,
    runs,
    traces,
)
from test_publish import FakeHub  # type: ignore[import-not-found]

from cx_voice.common.env import Settings
from cx_voice.common.schemas import Conversation
from cx_voice.common.tracking import Tracker, TrackingError
from cx_voice.data import build as build_mod
from cx_voice.data import build_tracking as bt
from cx_voice.data import cli_ops
from cx_voice.data import redact as R

CANARY_NAME = "Zelda Quillfeather"
CANARY_EMAIL = "zelda.quillfeather@quill-support.net"  # not example.*: kept in technical text


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    from build_helpers import patch_loaders

    patch_loaders(monkeypatch)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: GIT)


def canary_conv() -> Conversation:
    turns = [
        ("customer", f"Hi, I am {CANARY_NAME} and my email is {CANARY_EMAIL}."),
        ("agent", f"Thanks {CANARY_NAME}, I will write to {CANARY_EMAIL} now."),
        ("customer", "ok thank you"),
        ("agent", "You are welcome, is there anything else I can do?"),
    ]
    return Conversation.model_validate(
        {
            "conversation_id": "jira:9001",
            "language": "en",
            "license": "MIT",
            "source": "jira",
            "turns": [{"role": r, "text": t} for r, t in turns],
        }
    )


def catch_canary(text: str) -> list[R.Span]:
    return find_all(text, {CANARY_NAME: R.PERSON, CANARY_EMAIL: R.EMAIL})


def add_canary(monkeypatch: pytest.MonkeyPatch) -> None:
    real = build_mod.load_source

    def load(name: str, src: Any, limit: int | None = None) -> Any:
        rows = list(real(name, src, limit=limit))
        return [*rows, canary_conv()] if name == "jira" else rows

    monkeypatch.setattr(build_mod, "load_source", load)


def everything_in_mlflow(tracker: Tracker, run_id: str) -> str:
    """Tags, params, metric names, artifact text and every trace of the run, as one string."""
    run = tracker.client.get_run(run_id)
    parts = [json.dumps(dict(run.data.tags)), json.dumps(dict(run.data.params))]
    parts.append(json.dumps(sorted(run.data.metrics)))
    for a in tracker.client.list_artifacts(run_id):
        parts.append(Path(tracker.client.download_artifacts(run_id, a.path)).read_text())
    for tr in traces(tracker):
        parts.append(json.dumps(tr.to_dict(), default=str))
    return "\n".join(parts)


# --- privacy ---------------------------------------------------------------------------------


def test_canary_never_reaches_mlflow(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_canary(monkeypatch)
    sampled = settings.model_copy(update={"cxv_trace_sample": 1.0})
    stub = TracedStub()
    seen: list[str] = []
    code, _ = cli_ops.run_build(
        sampled, opts(tmp_path), seen.append, tracker=tracker, scorer=stub, analyzer=catch_canary
    )
    assert code == 0
    (run,) = runs(tracker)
    # coverage: the canary conversation was scored, so it is in the table and was sent to the judge
    table = Path(tracker.client.download_artifacts(run.info.run_id, "review_sample.json"))
    assert "jira:9001" in table.read_text()
    assert len(traces(tracker)) > 0 and any(i.custom_id for i in stub.seen)
    blob = everything_in_mlflow(tracker, run.info.run_id)
    for secret in (CANARY_NAME, CANARY_EMAIL, "Quillfeather", "zelda.quill", "hf_secret_token"):
        assert secret not in blob
    assert all(CANARY_EMAIL not in m for m in seen)


def test_loader_validation_error_leaves_no_row_text_in_tags(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bad_loader(name: str, src: Any, limit: int | None = None) -> Any:
        return [
            Conversation.model_validate(
                {
                    "conversation_id": "jira:1",
                    "language": "en",
                    "license": "MIT",
                    "source": "jira",
                    "turns": [
                        {"role": "customer", "text": CANARY_EMAIL},
                        {"role": f"robot {CANARY_EMAIL}", "text": "x"},
                    ],
                }
            )
        ]

    monkeypatch.setattr(build_mod, "load_source", bad_loader)
    code, out, _ = build(settings, tracker, opts(tmp_path, no_score=True), None)
    assert code == 1 and CANARY_EMAIL in out["error"]  # the full message stays on stdout
    (run,) = runs(tracker)
    assert run.info.status == "FAILED" and run.data.tags["cxv.error_type"] == "ValidationError"
    assert CANARY_EMAIL not in everything_in_mlflow(tracker, run.info.run_id)


# --- signals ---------------------------------------------------------------------------------


def test_sigterm_outside_scoring_ends_the_run_killed(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def term(name: str, src: Any, limit: int | None = None) -> Any:
        os.kill(os.getpid(), signal.SIGTERM)  # during the load stage
        time.sleep(1)
        return []

    monkeypatch.setattr(build_mod, "load_source", term)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt):
        build(settings, tracker, opts(tmp_path, no_score=True), None)
    assert signal.getsignal(signal.SIGTERM) == before  # handler restored
    (run,) = runs(tracker)
    assert run.info.status == "KILLED" and run.data.tags["cxv.status"] == "interrupted"


def test_sigterm_during_redaction_is_killed_not_failed(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    def term_analyzer(text: str) -> list[R.Span]:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(1)
        return []

    with pytest.raises((KeyboardInterrupt, SystemExit)):
        cli_ops.run_build(
            settings,
            opts(tmp_path, no_score=True),
            lambda m: None,
            tracker=tracker,
            analyzer=term_analyzer,
        )
    (run,) = runs(tracker)
    assert run.info.status == "KILLED" and run.data.tags["cxv.status"] == "interrupted"


def test_second_ctrl_c_still_ends_the_run_and_clears_the_env(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = settings.model_copy(
        update={
            "mlflow_tracking_username": SecretStr("u"),
            "mlflow_tracking_password": SecretStr("pw-secret"),
        }
    )
    tr = Tracker(secret, artifact_location=str(tmp_path / "art"))
    rec = bt.BuildRecorder(lambda m: None, system_metrics=False)
    cfg = cli_ops.load_data_config(
        write_config(tmp_path), env=cli_ops.config_env(settings, no_score=True)
    )
    rec.begin(secret, tr, cfg, "h", {}, GIT, publish=False)
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "pw-secret"

    def boom(*a: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(rec, "_log_final", boom)
    with pytest.raises(KeyboardInterrupt):
        rec.interrupted()
    assert "MLFLOW_TRACKING_PASSWORD" not in os.environ
    assert rec.run_id is not None
    assert tr.client.get_run(rec.run_id).info.status == "KILLED"


# --- a server that goes away -----------------------------------------------------------------


def test_mlflow_dying_mid_build_does_not_hang_the_end(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flushed: list[int] = []
    monkeypatch.setattr("mlflow.flush_trace_async_logging", lambda *a, **k: flushed.append(1))

    def down(self: Tracker, *a: Any, **k: Any) -> None:
        raise TrackingError("MLflow log_metrics failed: ConnectionError")

    monkeypatch.setattr(Tracker, "log_metrics", down)
    sampled = settings.model_copy(update={"cxv_trace_sample": 1.0})
    stub = TracedStub()
    started = time.monotonic()
    code, _ = cli_ops.run_build(
        sampled, opts(tmp_path), lambda m: None, tracker=tracker, scorer=stub, analyzer=lambda t: []
    )
    assert code == 0 and time.monotonic() - started < 60
    assert flushed == []  # degraded: no flush, and tracing was switched off
    assert stub.observer is not None and stub.observer.sink is None  # type: ignore[attr-defined]


def test_a_hung_trace_flush_is_bounded(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bt, "FLUSH_SECONDS", 0.5)
    monkeypatch.setattr("mlflow.flush_trace_async_logging", lambda *a, **k: time.sleep(8))
    sampled = settings.model_copy(update={"cxv_trace_sample": 1.0})
    started = time.monotonic()
    code, _, _ = build(sampled, tracker, opts(tmp_path), TracedStub())
    assert code == 0 and time.monotonic() - started < 6
    assert runs(tracker)[0].info.status == "FINISHED"


def test_queued_traces_to_an_unreachable_server_do_not_block() -> None:
    import mlflow

    from cx_voice.common.judge_trace import MlflowTraceSink

    s = Settings.model_validate(
        {"hf_token": "x", "hf_org": "a", "mlflow_tracking_uri": "http://127.0.0.1:9"}
    )
    started = time.monotonic()
    previous = mlflow.get_tracking_uri()
    with Tracker(s).credentials_in_env():
        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        try:
            sink = MlflowTraceSink("1", None)
            for _ in range(5):
                try:
                    sink.emit(
                        "t",
                        inputs={},
                        outputs={},
                        attributes={},
                        tags={},
                        start_ns=1,
                        end_ns=2,
                        ok=True,
                    )
                except Exception:  # the observer swallows this; only the time matters here
                    break
            mlflow.flush_trace_async_logging()
        finally:
            mlflow.set_tracking_uri(previous)
    assert time.monotonic() - started < 60


# --- prompt alias rules in a build -------------------------------------------------------------


def test_dirty_no_publish_build_registers_no_prompt_version(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: ("c" * 40, True))
    build(settings, tracker, opts(tmp_path, no_score=True), None)
    (run,) = runs(tracker)
    tags = {k: v for k, v in run.data.tags.items() if k.startswith("cxv.prompt.")}
    assert tags and set(tags.values()) == {"unregistered"}
    assert tracker.client.get_prompt("cx-voice-student-system") is None


def test_alias_in_use_moves_only_on_a_clean_publish(
    settings: Settings, tracker: Tracker, tmp_path: Path
) -> None:
    from mlflow.exceptions import MlflowException

    build(settings, tracker, opts(tmp_path, no_score=True), None)  # clean, no publish
    assert tracker.client.get_prompt_version("cx-voice-student-system", 1) is not None
    with pytest.raises(MlflowException):
        tracker.client.get_prompt_version_by_alias("cx-voice-student-system", "in-use")
    o = cli_ops.BuildOptions(write_config(tmp_path), no_score=True, freeze_unscored_eval=True)
    code, _, _ = build(settings, tracker, o, None, hub=FakeHub())
    assert code == 0
    v = tracker.client.get_prompt_version_by_alias("cx-voice-student-system", "in-use")
    assert v.version == 1

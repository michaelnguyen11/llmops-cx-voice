"""A dead MLflow server must not hold the process exit (MLflow drains its trace queue at exit)."""

from __future__ import annotations

import socket
import subprocess
import sys
import textwrap
import threading
import time

SCRIPT = textwrap.dedent(
    """
    import mlflow
    NTRACES = __N__
    from mlflow.tracing.export.async_export_queue import AsyncTraceExportQueue  # noqa: F401
    from cx_voice.common.env import Settings
    from cx_voice.common.judge_trace import MlflowTraceSink
    from cx_voice.common.tracking import Tracker

    s = Settings.model_validate(
        {"hf_token": "x", "hf_org": "a", "mlflow_tracking_uri": "http://127.0.0.1:__PORT__"}
    )
    queued = 0
    with Tracker(s).credentials_in_env():
        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        sink = MlflowTraceSink("1", None)
        for _ in range(NTRACES):
            try:
                sink.emit("t", inputs={}, outputs={}, attributes={}, tags={},
                          start_ns=1, end_ns=2, ok=True)
                queued += 1
            except Exception:
                pass
    print("queued", queued, flush=True)
    # leave: the atexit drain of MLflow's trace queue runs now, outside the with-block
    """
)


def blackhole() -> tuple[socket.socket, int]:
    """A server that accepts connections and never answers: requests only end by timeout."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    held: list[socket.socket] = []

    def accept() -> None:
        while True:
            try:
                held.append(srv.accept()[0])
            except OSError:
                return

    threading.Thread(target=accept, daemon=True).start()
    return srv, int(srv.getsockname()[1])


def run_script(n: int) -> tuple[subprocess.CompletedProcess[str], float]:
    srv, port = blackhole()
    code = SCRIPT.replace("__PORT__", str(port)).replace("__N__", str(n))
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=200, check=False
        )
    finally:
        srv.close()
    return proc, time.monotonic() - started


def test_process_exit_is_bounded_with_fast_fail_alone() -> None:
    """The exit hook drains a few queued traces against a server that never answers."""
    proc, elapsed = run_script(n=4)
    assert proc.returncode == 0, proc.stderr[-500:]
    assert "queued" in proc.stdout
    assert elapsed < 60, f"exit took {elapsed:.0f} s"


def test_fast_fail_env_outlives_the_credentials_scope(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import os

    from pydantic import SecretStr

    from cx_voice.common.env import Settings
    from cx_voice.common.tracking import FAST_FAIL_ENV, Tracker, default_http_retries

    for k in (*FAST_FAIL_ENV, "MLFLOW_TRACKING_PASSWORD", "MLFLOW_TRACKING_USERNAME"):
        monkeypatch.setenv(k, "tmp")  # so monkeypatch removes what the code sets, at teardown
        monkeypatch.delenv(k)
    s = Settings.model_validate(
        {
            "hf_token": "x",
            "hf_org": "a",
            "mlflow_tracking_uri": "http://127.0.0.1:9",
            "mlflow_tracking_username": SecretStr("u"),
            "mlflow_tracking_password": SecretStr("p"),
        }
    )
    with Tracker(s).credentials_in_env():
        assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "p"
    assert "MLFLOW_TRACKING_PASSWORD" not in os.environ  # the login is restored (removed)
    assert all(os.environ[k] == v for k, v in FAST_FAIL_ENV.items())  # fast-fail stays
    with default_http_retries():
        assert not any(k in os.environ for k in FAST_FAIL_ENV)
    assert all(os.environ[k] == v for k, v in FAST_FAIL_ENV.items())

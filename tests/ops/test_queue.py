import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cx_voice.cli import app
from cx_voice.common.env import cache_dir
from cx_voice.ops.queue import (
    CANCELLED,
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    UAT_MANIFEST,
    ComposeControl,
    JobQueue,
    kill_job_containers,
    ollama_answers,
    ollama_has_uat_model,
    ollama_models_dir,
    ollama_url,
    proc_start_ticks,
)
from cx_voice.ops.watchdog import MemoryWatchdog


class FakeServices:
    def __init__(self, fail_stop: bool = False) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail_stop = fail_stop

    def stop(self, name: str) -> None:
        if self.fail_stop:
            raise RuntimeError("denied")
        self.calls.append(("stop", name))

    def start(self, name: str) -> None:
        self.calls.append(("start", name))


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def healthy_meminfo(tmp_path: Path) -> Path:
    f = tmp_path / "meminfo"
    f.write_text("MemAvailable: 83886080 kB\n")  # 80 GiB
    return f


def factory(meminfo: Path) -> Callable[[int], MemoryWatchdog]:
    def make(pgid: int) -> MemoryWatchdog:
        return MemoryWatchdog(pgid, floor_gb=18, poll_ms=20, meminfo=meminfo)

    return make


def test_fifo_order_and_ollama_lifecycle(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    a = q.submit(py("print('a')"))
    b = q.submit(py("import sys; sys.exit(3)"))
    svc = FakeServices()
    q.worker(
        svc, uat_exists=lambda: True, once=True, watchdog_factory=factory(healthy_meminfo(tmp_path))
    )
    ja, jb = q.status(a), q.status(b)
    assert (ja.status, ja.exit_code) == (DONE, 0)
    assert (jb.status, jb.exit_code) == (FAILED, 3)
    assert ja.finished_at is not None and jb.started_at is not None
    assert ja.finished_at <= jb.started_at
    assert "a" in q.log_path(a).read_text()
    assert svc.calls == [("stop", "ollama"), ("start", "ollama")] * 2


def test_ollama_not_restarted_without_uat(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    q.submit(py("pass"))
    svc = FakeServices()
    q.worker(
        svc,
        uat_exists=lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert svc.calls == [("stop", "ollama")]


def test_job_refused_if_ollama_cannot_stop(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    marker = tmp_path / "ran"
    jid = q.submit(py(f"open({str(marker)!r}, 'w')"))
    q.worker(FakeServices(fail_stop=True), uat_exists=lambda: True, once=True)
    job = q.status(jid)
    assert job.status == FAILED and job.exit_code == 3 and "refused" in job.note
    assert not marker.exists()


def test_watchdog_kill_recorded(tmp_path: Path) -> None:
    low = tmp_path / "meminfo"
    low.write_text("MemAvailable: 1048576 kB\n")  # 1 GiB
    q = JobQueue(tmp_path)
    jid = q.submit(py("import time; time.sleep(60)"))
    q.worker(FakeServices(), uat_exists=lambda: False, once=True, watchdog_factory=factory(low))
    job = q.status(jid)
    assert job.killed_by_watchdog and job.status == FAILED
    assert job.exit_code != 0 and "watchdog" in job.note


def test_second_worker_is_refused(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    with q.worker_lock(), pytest.raises(RuntimeError):
        JobQueue(tmp_path).worker(FakeServices(), once=True)


def test_cancel_queued(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    a, b = q.submit(py("pass")), q.submit(py("pass"))
    assert q.cancel(a).status == CANCELLED
    assert q.status(b).status == QUEUED
    svc = FakeServices()
    q.worker(
        svc,
        uat_exists=lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert q.status(a).status == CANCELLED and q.status(b).status == DONE


def test_unknown_job_and_empty_command(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    with pytest.raises(KeyError):
        q.status("nope")
    with pytest.raises(ValueError):
        q.submit([])


def test_cli_submit_list_status_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CXV_CACHE_DIR", str(tmp_path))
    r = CliRunner()
    res = r.invoke(app, ["queue", "submit", "--", "python", "-c", "print(1)"])
    assert res.exit_code == 0
    job_id = res.output.strip()
    assert job_id in r.invoke(app, ["queue", "list"]).output
    assert "queued" in r.invoke(app, ["queue", "status", job_id]).output
    assert "cancelled" in r.invoke(app, ["queue", "cancel", job_id]).output
    assert r.invoke(app, ["queue", "status", "nope"]).exit_code == 1


def test_cache_dir_default_is_user_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("CXV_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cache_dir() == tmp_path / ".cache" / "cx-voice"
    monkeypatch.setenv("CXV_CACHE_DIR", "~/x")
    assert cache_dir() == tmp_path / "x"


def run_in_thread(fn: Callable[[], object]) -> threading.Thread:
    t = threading.Thread(target=fn)
    t.start()
    return t


def wait_for(cond: Callable[[], bool], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def test_cancel_running_job(tmp_path: Path) -> None:
    q = JobQueue(tmp_path, grace_s=2)
    jid = q.submit(py("import time; time.sleep(60)"))
    svc = FakeServices()
    t = run_in_thread(lambda: q.run_next(svc, lambda: False, factory(healthy_meminfo(tmp_path))))
    wait_for(lambda: q.status(jid).pid is not None)
    assert q.status(jid).owns_process()
    assert q.cancel(jid).cancel_requested
    t.join(15)
    job = q.status(jid)
    assert job.status == CANCELLED and job.pgid is None
    assert svc.calls == [("stop", "ollama")]


def test_cancel_does_not_signal_unowned_pgid(tmp_path: Path) -> None:
    """A recorded pgid whose process start time differs (pid reuse) must not be signalled."""
    q = JobQueue(tmp_path)
    victim = subprocess.Popen(py("import time; time.sleep(60)"), start_new_session=True)
    try:
        jid = q.submit(py("pass"))
        job = q.status(jid)
        job.status, job.pid, job.pgid, job.proc_start = RUNNING, victim.pid, victim.pid, "1"
        q._save(job)
        (q._claim_path(jid)).touch()
        q.cancel(jid)
        time.sleep(0.2)
        assert victim.poll() is None
    finally:
        victim.kill()
        victim.wait()


def test_reconcile_stale_running_job(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    orphan = subprocess.Popen(py("import time; time.sleep(60)"), start_new_session=True)
    try:
        stale = q.submit(py("pass"))
        job = q.status(stale)
        job.status, job.pid, job.pgid = RUNNING, orphan.pid, orphan.pid
        job.proc_start = proc_start_ticks(orphan.pid)
        q._save(job)
        q._claim_path(stale).touch()
        nxt = q.submit(py("pass"))
        q.worker(
            FakeServices(),
            lambda: False,
            once=True,
            watchdog_factory=factory(healthy_meminfo(tmp_path)),
        )
        j = q.status(stale)
        assert j.status == FAILED and j.note == "worker died" and j.pgid is None
        assert orphan.wait(timeout=10) == -9  # orphaned group was killed
        assert q.status(nxt).status == DONE
    finally:
        if orphan.poll() is None:
            orphan.kill()


def test_worker_sigterm_stops_job_and_restores_ollama(tmp_path: Path) -> None:
    q = JobQueue(tmp_path, grace_s=2)
    jid = q.submit(py("import time; time.sleep(60)"))
    svc = FakeServices()

    def kill_when_running() -> None:
        wait_for(lambda: q.status(jid).pid is not None)
        os.kill(os.getpid(), signal.SIGTERM)

    t = run_in_thread(kill_when_running)
    q.worker(svc, lambda: True, poll_s=0.05, watchdog_factory=factory(healthy_meminfo(tmp_path)))
    t.join(15)
    job = q.status(jid)
    assert job.status == FAILED and "shutdown" in job.note
    assert svc.calls == [("stop", "ollama"), ("start", "ollama")]
    JobQueue(tmp_path).worker(FakeServices(), lambda: False, once=True)  # lock was released


def test_claim_race_cancel_wins(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    jid = q.submit(py("pass"))
    assert q._try_claim(jid)  # worker claims...
    assert not q._try_claim(jid)  # ...nobody else can
    q._cancel_path(jid).touch()  # cancel arrives between claim and RUNNING
    job = q._claim_next()
    assert job is None
    # worker that already holds the claim must honour the marker
    marker = tmp_path / "ran"
    jid2 = q.submit(py(f"open({str(marker)!r}, 'w')"))
    claimed = q._claim_next()
    assert claimed is not None and claimed.job_id == jid2
    q._cancel_path(jid2).touch()
    q._execute(claimed, factory(healthy_meminfo(tmp_path)))
    assert q.status(jid2).status == CANCELLED and not marker.exists()


def test_cancel_loses_to_claimed_job(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    jid = q.submit(py("pass"))
    assert q._claim_next() is not None
    job = q.cancel(jid)
    assert job.status == QUEUED and job.cancel_requested  # not overwritten to cancelled


def test_leftover_children_killed_after_exit(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    pidfile = tmp_path / "child.pid"
    code = (
        "import subprocess,sys;"
        f"p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);"
        f"open({str(pidfile)!r},'w').write(str(p.pid))"
    )
    jid = q.submit(py(code))
    q.worker(
        FakeServices(),
        lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert q.status(jid).status == DONE
    child = int(pidfile.read_text())
    wait_for(lambda: _gone_or_zombie(child))


def _gone_or_zombie(pid: int) -> bool:
    """True once the process is gone or a zombie; tolerates it vanishing mid-read."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return True
    return "Z" in stat.rsplit(")", 1)[1][:3]


def test_once_exits_3_when_refused(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    q.submit(py("pass"))
    assert q.worker(FakeServices(fail_stop=True), lambda: False, once=True) == 3
    q.submit(py("pass"))
    assert (
        q.worker(
            FakeServices(),
            lambda: False,
            once=True,
            watchdog_factory=factory(healthy_meminfo(tmp_path)),
        )
        == 0
    )


def test_watchdog_error_marks_job_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    low = tmp_path / "meminfo"
    low.write_text("MemAvailable: 1048576 kB\n")

    real_killpg = os.killpg

    def boom(pgid: int, sig: int) -> None:
        if threading.current_thread().name == "cxv-watchdog":
            raise OSError("killpg broke")
        real_killpg(pgid, sig)

    monkeypatch.setattr("cx_voice.ops.watchdog.os.killpg", boom)
    q = JobQueue(tmp_path)
    jid = q.submit(py("import time; time.sleep(60)"))
    q.worker(FakeServices(), lambda: False, once=True, watchdog_factory=factory(low))
    job = q.status(jid)
    assert job.status == FAILED and "watchdog error" in job.note  # queue SIGKILLs at exit


def test_blind_watchdog_marks_job_failed(tmp_path: Path) -> None:
    missing = tmp_path / "no-such-meminfo"
    q = JobQueue(tmp_path, grace_s=2)
    jid = q.submit(py("import time; time.sleep(60)"))

    def make(pgid: int) -> MemoryWatchdog:
        return MemoryWatchdog(pgid, poll_ms=20, meminfo=missing, max_read_failures=3)

    q.worker(FakeServices(), lambda: False, once=True, watchdog_factory=make)
    job = q.status(jid)
    assert job.status == FAILED and job.note == "watchdog blind: meminfo unreadable"


class FakeRunner:
    """Records commands; answers `docker ps` / `compose ps` with canned stdout."""

    def __init__(self, ps_out: str = "", fail: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.ps_out = ps_out
        self.fail = fail

    def __call__(self, cmd: list[str], **_: object) -> "subprocess.CompletedProcess[str]":
        self.calls.append(cmd)
        if self.fail:
            raise subprocess.CalledProcessError(1, cmd)
        out = self.ps_out if "ps" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")


def test_compose_control_commands(tmp_path: Path) -> None:
    run = FakeRunner()
    ctl = ComposeControl(run, compose_file=tmp_path / "compose.yaml", port_busy=lambda: False)
    ctl.stop("ollama")
    ctl.start("ollama")
    base = ["docker", "compose", "-p", "cx-voice-ollama", "-f", str(tmp_path / "compose.yaml")]
    assert run.calls == [
        [*base, "stop", "ollama"],
        [*base, "ps", "--status", "running", "-q", "ollama"],
        [*base, "start", "ollama"],
    ]
    assert not any(c[0] == "sudo" or "systemctl" in c for c in run.calls)


def test_compose_stop_is_verified() -> None:
    with pytest.raises(RuntimeError, match="still running"):
        ComposeControl(FakeRunner(ps_out="abc123\n"), port_busy=lambda: False).stop("ollama")
    with pytest.raises(subprocess.CalledProcessError):
        ComposeControl(FakeRunner(fail=True), port_busy=lambda: False).stop("ollama")


def test_job_refused_when_compose_stop_unverified(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    jid = q.submit(py("print('x')"))
    q.worker(
        ComposeControl(FakeRunner(ps_out="abc\n"), port_busy=lambda: False),
        lambda: True,
        once=True,
    )
    job = q.status(jid)
    assert job.status == FAILED and job.exit_code == 3 and job.note.startswith("refused:")


def test_uat_manifest_check(tmp_path: Path) -> None:
    assert not ollama_has_uat_model(tmp_path)
    manifest = tmp_path / UAT_MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    assert ollama_has_uat_model(tmp_path)
    assert ollama_models_dir({"CXV_OLLAMA_MODELS_DIR": str(tmp_path)}) == tmp_path
    assert str(ollama_models_dir({})).endswith(".local/share/cx-voice/ollama")


def test_kill_job_containers_uses_label() -> None:
    run = FakeRunner(ps_out="c1\nc2\n")
    assert kill_job_containers("J1", run) == ["c1", "c2"]
    assert run.calls == [
        ["docker", "ps", "-q", "--filter", "label=cxv.job=J1"],
        ["docker", "kill", "c1", "c2"],
    ]
    assert kill_job_containers("J1", FakeRunner(fail=True)) == []


def test_job_gets_job_id_env(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    jid = q.submit(py("import os; print(os.environ['CXV_JOB_ID'])"))
    q.worker(
        FakeServices(),
        lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert q.log_path(jid).read_text().strip() == jid


def test_cancel_kills_labelled_containers(tmp_path: Path) -> None:
    run = FakeRunner(ps_out="c1\n")
    q = JobQueue(tmp_path, grace_s=2, runner=run)
    jid = q.submit(py("import time; time.sleep(60)"))

    def cancel_when_running() -> None:
        wait_for(lambda: q.status(jid).pid is not None)
        q.cancel(jid)

    t = run_in_thread(cancel_when_running)
    q.worker(
        FakeServices(),
        lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    t.join(15)
    assert q.status(jid).status == CANCELLED
    assert ["docker", "kill", "c1"] in run.calls
    assert ["docker", "ps", "-q", "--filter", f"label=cxv.job={jid}"] in run.calls


def test_clean_job_does_not_call_docker(tmp_path: Path) -> None:
    run = FakeRunner()
    q = JobQueue(tmp_path, runner=run)
    q.submit(py("print('ok')"))
    q.worker(
        FakeServices(),
        lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert run.calls == []


def test_job_refused_when_system_ollama_holds_the_port(tmp_path: Path) -> None:
    q = JobQueue(tmp_path)
    marker = tmp_path / "ran"
    jid = q.submit(py(f"open({str(marker)!r}, 'w')"))
    ctl = ComposeControl(FakeRunner(), port_busy=lambda: True)
    assert q.worker(ctl, lambda: False, once=True) == 3
    job = q.status(jid)
    assert job.status == FAILED and job.exit_code == 3 and job.note.startswith("refused:")
    assert "ollama.service" in job.note and "systemctl disable --now ollama" in job.note
    assert not marker.exists()


def test_ollama_url_normalisation() -> None:
    assert ollama_url({}) == "http://127.0.0.1:11434"
    assert ollama_url({"OLLAMA_HOST": "0.0.0.0:11434"}) == "http://127.0.0.1:11434"
    assert ollama_url({"OLLAMA_HOST": "http://h:1/"}) == "http://h:1"


def test_ollama_answers_probe() -> None:
    import http.server
    import socket

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert ollama_answers(f"http://127.0.0.1:{port}", timeout=2)
    finally:
        srv.shutdown()
        srv.server_close()
    assert not ollama_answers(f"http://127.0.0.1:{port}", timeout=2)  # closed: refused
    # a listener that never answers still holds the port
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(1)
    try:
        assert ollama_answers(f"http://127.0.0.1:{silent.getsockname()[1]}", timeout=0.3)
    finally:
        silent.close()


def test_watchdog_breach_kills_job_containers_from_watchdog_thread(tmp_path: Path) -> None:
    low = tmp_path / "meminfo"
    low.write_text("MemAvailable: 1048576 kB\n")
    threads: list[str] = []

    class Run(FakeRunner):
        def __call__(self, cmd: list[str], **kw: object) -> "subprocess.CompletedProcess[str]":
            if cmd[:2] == ["docker", "kill"]:
                threads.append(threading.current_thread().name)
            return super().__call__(cmd, **kw)

    run = Run(ps_out="c1\n")
    q = JobQueue(tmp_path, runner=run)
    jid = q.submit(py("import time; time.sleep(60)"))
    q.worker(FakeServices(), lambda: False, once=True, watchdog_factory=factory(low))
    assert "cxv-watchdog" in threads  # not only the worker's cleanup after the exit
    assert ["docker", "kill", "c1"] in run.calls
    assert f"label=cxv.job={jid}" in " ".join(run.calls[0])
    assert q.status(jid).killed_by_watchdog


def test_job_env_is_allowlisted_for_plain_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in {
        "POSTGRES_PASSWORD": "pg-secret",
        "MLFLOW_AUTH_ADMIN_USERNAME": "admin",
        "MLFLOW_AUTH_ADMIN_PASSWORD": "admin-secret",
        "MLFLOW_FLASK_SERVER_SECRET_KEY": "flask-secret",
        "CXV_PSEUDONYM_SALT": "salt",
        "HF_TOKEN": "hf-ok",
        "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    }.items():
        monkeypatch.setenv(name, value)
    q = JobQueue(tmp_path)
    out = tmp_path / "env.json"
    jid = q.submit(py(f"import os, json; json.dump(dict(os.environ), open({str(out)!r}, 'w'))"))
    q.worker(
        FakeServices(),
        lambda: False,
        once=True,
        watchdog_factory=factory(healthy_meminfo(tmp_path)),
    )
    assert q.status(jid).status == DONE
    env = json.loads(out.read_text())
    for banned in (
        "POSTGRES_PASSWORD",
        "MLFLOW_AUTH_ADMIN_USERNAME",
        "MLFLOW_AUTH_ADMIN_PASSWORD",
        "MLFLOW_FLASK_SERVER_SECRET_KEY",
        "CXV_PSEUDONYM_SALT",
    ):
        assert banned not in env
    assert env["HF_TOKEN"] == "hf-ok" and env["CXV_JOB_ID"] == jid
    assert env["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:5000"

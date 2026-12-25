"""Parallel redaction (task 1.7, FR-D3): same output as the serial path, clean shutdown."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path

import psutil
import pytest
from redact_helpers import env_factory, fake_analyzer, fake_factory

from cx_voice.common.config import RedactConfig
from cx_voice.common.env import default_redact_workers
from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data import redact as R
from cx_voice.data.progress import Progress
from cx_voice.data.redact import RedactReport, redact_all

CFG = RedactConfig()
HERE = Path(__file__).parent
CHILD_PATH = f"{HERE}{os.pathsep}{HERE.parents[1] / 'src'}"  # this checkout, not an installed one


def make_convs(n: int) -> list[Conversation]:
    """Conversations that repeat the same PII values (and similar ids) across the corpus."""
    out = []
    for i in range(n):
        texts = [
            ("customer", f"Hi, I'm Anna Lee, mail anna.lee@gmail.com or call 212-555-0187 ({i})"),
            ("agent", "Thanks. This is Sarah from support. Is that Berlin?"),
            ("customer", "Yes, card 4111 1111 1111 1111 from 10.1.2.3, ref 123456789"),
        ]
        source = "written" if i % 2 else "jira"
        out.append(
            Conversation.model_validate(
                {
                    "conversation_id": f"{source}:{(i * 7) % n}-{i}",
                    "source": source,
                    "license": "unknown",
                    "language": "en",
                    "turns": [Turn(role=r, text=t) for r, t in texts],
                }
            )
        )
    return out


def dump(convs: list[Conversation]) -> list[str]:
    return [c.model_dump_json() for c in convs]


@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_equals_serial(workers: int) -> None:
    convs = make_convs(23)
    ser_rep, par_rep = RedactReport(), RedactReport()
    serial = redact_all(convs, CFG, report=ser_rep, seed=42, analyzer=fake_analyzer)
    par = redact_all(
        convs, CFG, report=par_rep, seed=42, workers=workers, analyzer_factory=fake_factory
    )
    assert dump(par) == dump(serial)
    assert [c.conversation_id for c in par] == [c.conversation_id for c in convs]
    assert par_rep.as_metrics() == ser_rep.as_metrics()
    assert par_rep.entities == ser_rep.entities
    assert par_rep.sweep == ser_rep.sweep
    assert par_rep.seen == 23
    assert "Anna Lee" not in "".join(dump(par))


def test_surrogates_depend_only_on_seed_and_conversation() -> None:
    """The same value gets a different surrogate per conversation, in both paths alike."""
    convs = make_convs(6)
    par = redact_all(
        convs, CFG, report=RedactReport(), seed=1, workers=3, analyzer_factory=fake_factory
    )
    emails = {c.turns[0].text.split("mail ")[1].split(" ")[0] for c in par}
    assert len(emails) == len(convs)


def test_workers_one_is_the_serial_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> list[Conversation]:
        raise AssertionError("parallel path used")

    monkeypatch.setattr(R, "_redact_parallel", boom)
    monkeypatch.setattr(R, "default_analyzer", lambda: fake_analyzer)
    convs = make_convs(5)
    seen: list[int] = []
    out = redact_all(convs, CFG, report=RedactReport(), seed=1, workers=1, on_progress=seen.append)
    assert len(out) == 5 and sum(seen) == 5
    # an injected analyzer instance cannot cross processes: serial even with workers > 1
    out2 = redact_all(convs, CFG, report=RedactReport(), seed=1, workers=4, analyzer=fake_analyzer)
    assert dump(out2) == dump(out)


def test_progress_counts_every_conversation() -> None:
    seen: list[int] = []
    redact_all(
        make_convs(10),
        CFG,
        report=RedactReport(),
        seed=1,
        workers=2,
        analyzer_factory=fake_factory,
        on_progress=seen.append,
    )
    assert sum(seen) == 10


def test_interrupt_in_parent_leaves_no_children() -> None:
    def interrupt(_n: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        redact_all(
            make_convs(12),
            CFG,
            report=RedactReport(),
            seed=1,
            workers=3,
            analyzer_factory=fake_factory,
            on_progress=interrupt,
        )
    deadline = time.monotonic() + 10
    while multiprocessing.active_children() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert multiprocessing.active_children() == []


SCRIPT = textwrap.dedent(
    """
    from redact_helpers import slow_factory
    from test_redact_parallel import CFG, make_convs
    from cx_voice.data.redact import RedactReport, redact_all

    if __name__ == "__main__":
        print("started", flush=True)
        redact_all(make_convs(40), CFG, report=RedactReport(), seed=1, workers=3,
                   analyzer_factory=slow_factory)
    """
)


def _workers_of(parent: psutil.Process) -> list[psutil.Process]:
    kids = parent.children(recursive=True)
    return [k for k in kids if "resource_tracker" not in " ".join(k.cmdline())]


MARKER_VAR = "CXV_TEST_RUN"


def _marked_pids(marker: str) -> list[int]:
    """Every process (any parent, so also re-parented orphans and the resource tracker) whose
    environment carries this run's marker."""
    needle = f"{MARKER_VAR}={marker}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if needle in (entry / "environ").read_bytes().split(b"\0"):
                found.append(int(entry.name))
        except OSError:  # gone, or not ours
            continue
    return found


def _wait_no_marked(marker: str, seconds: float) -> list[int]:
    deadline = time.monotonic() + seconds
    left = _marked_pids(marker)
    while left and time.monotonic() < deadline:
        time.sleep(0.25)
        left = _marked_pids(marker)
    return left


def _kill_marked(marker: str) -> None:
    for pid in _marked_pids(marker):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
def test_signal_stops_workers(sig: signal.Signals, tmp_path: Path) -> None:
    script = tmp_path / "run.py"
    script.write_text(SCRIPT)
    marker = uuid.uuid4().hex
    env = {**os.environ, "PYTHONPATH": CHILD_PATH, MARKER_VAR: marker}
    proc = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE)
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == b"started"
        parent = psutil.Process(proc.pid)
        deadline = time.monotonic() + 30
        kids: list[psutil.Process] = []
        while time.monotonic() < deadline and len(kids) < 3:
            kids = _workers_of(parent)
            time.sleep(0.2)
        assert len(kids) >= 3
        assert len(_marked_pids(marker)) >= 4  # parent + workers (+ resource tracker): scan works
        proc.send_signal(sig)
        proc.wait(timeout=30)
        left = _wait_no_marked(marker, 10)
        assert left == [], f"processes of this run survived: {left}"
    finally:
        if proc.poll() is None:
            proc.kill()
        _kill_marked(marker)  # a failure must not leak workers


def test_worker_exits_when_reparented_even_without_prctl(tmp_path: Path) -> None:
    """The poll thread alone ends a worker whose parent died (prctl neutralised)."""
    script = tmp_path / "run_noprctl.py"
    script.write_text(
        SCRIPT.replace("import slow_factory", "import no_pdeathsig_slow_factory").replace(
            "analyzer_factory=slow_factory", "analyzer_factory=no_pdeathsig_slow_factory"
        )
    )
    marker = uuid.uuid4().hex
    env = {**os.environ, "PYTHONPATH": CHILD_PATH, MARKER_VAR: marker}
    proc = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE)
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == b"started"
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and len(_marked_pids(marker)) < 4:
            time.sleep(0.2)
        proc.kill()
        proc.wait(timeout=30)
        left = _wait_no_marked(marker, 15)
        assert left == [], f"processes of this run survived: {left}"
    finally:
        if proc.poll() is None:
            proc.kill()
        _kill_marked(marker)


def test_default_workers_is_conservative() -> None:
    assert default_redact_workers(20) == 8
    assert default_redact_workers(8) == 6
    assert default_redact_workers(2) == 1
    assert default_redact_workers(1) == 1


def test_progress_lines_are_counts_only() -> None:
    lines: list[str] = []
    now = [0.0]
    p = Progress("redact", 100, emit=lines.append, clock=lambda: now[0])
    for _ in range(100):
        p.advance()
    assert lines[0] == "redact: 5/100 conversations"
    assert lines[-1] == "redact: 100/100 conversations"
    assert len(lines) == 20
    lines.clear()
    q = Progress("clean", 1000, emit=lines.append, clock=lambda: now[0])
    q.advance(1)
    now[0] = 61.0
    q.advance(1)
    assert lines == ["clean: 2/1000 conversations"]


def test_workers_run_single_threaded() -> None:
    out = redact_all(
        make_convs(6), CFG, report=RedactReport(), seed=1, workers=2, analyzer_factory=env_factory
    )
    assert len(out) == 6


@pytest.fixture(scope="module")
def real_ready() -> None:
    pytest.importorskip("presidio_analyzer")
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_lg"):
        pytest.skip("spaCy model en_core_web_lg is not installed")


@pytest.mark.presidio
@pytest.mark.usefixtures("real_ready")
def test_real_presidio_parallel_equals_serial() -> None:
    texts = [
        "Hi, my name is Anna Lee and I live in Berlin. Email anna.lee@example.org",
        "This is Sarah from support. Can I have your order number 123456?",
        "Call me on 212-555-0187, my card is 4111 1111 1111 1111.",
    ]
    convs = [
        Conversation.model_validate(
            {
                "conversation_id": f"jira:{i}",
                "source": "jira",
                "license": "MIT",
                "language": "en",
                "turns": [
                    Turn(role=r, text=t)
                    for r, t in zip(("customer", "agent", "customer"), texts, strict=True)
                ],
            }
        )
        for i in range(6)
    ]
    ser_rep, par_rep = RedactReport(), RedactReport()
    serial = redact_all(convs, CFG, report=ser_rep, seed=42, analyzer=R.presidio_analyzer())
    par = redact_all(convs, CFG, report=par_rep, seed=42, workers=2)
    assert dump(par) == dump(serial)
    assert par_rep.as_metrics() == ser_rep.as_metrics()
    assert "Anna Lee" not in "".join(dump(par))

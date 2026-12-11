"""The attempt ledger on its own (task 1.5 tracking follow-ups to PR #51).

Concurrent writers, an attempt left by a SIGKILL, an attempt without an MLflow run and the
handover between cycles. No MLflow, no ``claude``.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

from cx_voice.common.judge_cli import CallStats
from cx_voice.data import attempts as att

WRITERS = 8
CALLS = 10


def _ledger(path: Path) -> att.AttemptLedger:
    return att.AttemptLedger(path, att.group_id("h", "judge-x"))


def _one_attempt(path: str) -> None:
    ledger = _ledger(Path(path))
    start = ledger.start()
    ledger.bind(start.n, f"run{start.n}")
    ledger.end(start.n, att.AttemptEnd(att.STOP_LIMIT, "5pm", "score", {"score": CallStats(CALLS)}))


def test_concurrent_writers_lose_no_attempt(tmp_path: Path) -> None:
    path = tmp_path / att.LEDGER_FILE
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_one_attempt, args=(str(path),)) for _ in range(WRITERS)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0] * WRITERS
    ledger = _ledger(path)
    rows = ledger.previous(WRITERS + 1)
    assert sorted(r["n"] for r in rows) == list(range(1, WRITERS + 1))
    assert all(r["run_id"] == f"run{r['n']}" for r in rows)
    assert ledger.prior_stats("score", WRITERS + 1).calls == WRITERS * CALLS
    assert not list(tmp_path.glob("*.tmp"))  # no tmp file left behind
    json.loads(path.read_text(encoding="utf-8"))  # valid JSON


def _start_bind_and_die(path: str, run_id: str) -> None:
    """A build process that opens an attempt, binds its run and is killed (never ends it)."""
    ledger = _ledger(Path(path))
    ledger.bind(ledger.start().n, run_id)
    os._exit(0)  # no cleanup: like SIGKILL, only the kernel releases the live lock


def _start_bind_and_wait(path: str, run_id: str, ready: Any, done: Any) -> None:
    """A live build: opens and binds an attempt, then keeps running until told to end it."""
    ledger = _ledger(Path(path))
    n = ledger.start().n
    ledger.bind(n, run_id)
    ready.set()
    done.wait(30)
    ledger.end(n, att.AttemptEnd(att.STOP_COMPLETED, stats={"score": CallStats(1)}))


def _in_child(target: Any, *args: Any) -> None:
    p = mp.get_context("fork").Process(target=target, args=args)
    p.start()
    p.join(30)
    assert p.exitcode == 0


def test_a_killed_attempt_continues_the_cycle_and_is_reported_lost(tmp_path: Path) -> None:
    path = tmp_path / att.LEDGER_FILE
    ledger = _ledger(path)
    a = ledger.start()
    ledger.bind(a.n, "run1")
    ledger.end(a.n, att.AttemptEnd(att.STOP_LIMIT, "5pm", "score", {"score": CallStats(3)}))
    _in_child(_start_bind_and_die, str(path), "run2")
    c = _ledger(path).start()
    assert (c.n, c.group) == (3, a.group)  # same cycle
    assert c.prev_run_id == "run2" and c.lost_run_id == "run2"
    assert ledger.prior_stats("score", 3).calls == 3  # the killed attempt's counters are lost
    assert ledger.prior_pauses(3) == 1


def test_a_live_concurrent_attempt_is_never_reported_lost(tmp_path: Path) -> None:
    path = tmp_path / att.LEDGER_FILE
    ctx = mp.get_context("fork")
    ready, done = ctx.Event(), ctx.Event()
    live = ctx.Process(target=_start_bind_and_wait, args=(str(path), "runA", ready, done))
    live.start()
    try:
        assert ready.wait(30)
        b = _ledger(path).start()  # the same command, started while A still runs
        assert b.n == 2 and b.lost_run_id is None and b.prev_run_id == "runA"
    finally:
        done.set()
        live.join(30)
    assert live.exitcode == 0
    assert not list(tmp_path.glob("*.1.live"))  # A released and removed its live lock


def test_a_kill_before_bind_keeps_the_chain_to_the_last_run(tmp_path: Path) -> None:
    path = tmp_path / att.LEDGER_FILE
    ledger = _ledger(path)
    a = ledger.start()
    ledger.bind(a.n, "run1")
    ledger.end(a.n, att.AttemptEnd(att.STOP_LIMIT, "5pm", "score", {"score": CallStats(3)}))
    ledger._release_live()
    _in_child(_one_start_and_die, str(path))  # killed between start and bind: no run
    c = _ledger(path).start()
    assert c.n == 3 and c.prev_run_id == "run1" and c.lost_run_id is None


def test_an_attempt_without_a_run_is_counted(tmp_path: Path) -> None:
    """MLflow down: the attempt is opened and ended with ``run_id`` null; its calls count."""
    ledger = _ledger(tmp_path / att.LEDGER_FILE)
    a = ledger.start()
    ledger.bind(a.n, "run1")
    ledger.end(a.n, att.AttemptEnd(att.STOP_LIMIT, "5pm", "score", {"score": CallStats(2)}))
    b = ledger.start()  # no bind
    ledger.end(b.n, att.AttemptEnd(att.STOP_LIMIT, "9pm", "score", {"score": CallStats(2)}))
    c = ledger.start()
    assert (c.n, c.group) == (3, a.group)
    assert ledger.prior_stats("score", 3).calls == 4
    assert c.prev_run_id == "run1" and c.lost_run_id is None


def _one_start_and_die(path: str) -> None:
    _ledger(Path(path)).start()
    os._exit(0)


def test_scored_in_names_the_latest_cycle_that_called_the_judge(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path / att.LEDGER_FILE)
    a = ledger.start()
    assert a.scored_in is None
    ledger.end(a.n, att.AttemptEnd(att.STOP_COMPLETED, stats={"score": CallStats(5)}))
    b = ledger.start()  # publish after the full run: nothing to call
    assert b.group == f"{a.group}-c2" and b.scored_in == a.group
    ledger.end(b.n, att.AttemptEnd(att.STOP_ERROR, stats={"score": CallStats(0)}))
    b2 = ledger.start()  # the publish retry, still in c2
    assert b2.group == b.group and b2.scored_in == a.group
    assert not ledger.cycle_made_calls(b2.n)
    ledger.end(b2.n, att.AttemptEnd(att.STOP_COMPLETED, stats={"score": CallStats(0)}))
    c = ledger.start()  # a second rebuild: c2 made no call, so c1 stays the scoring cycle
    assert c.group == f"{a.group}-c3" and c.scored_in == a.group
    ledger.end(c.n, att.AttemptEnd(att.STOP_COMPLETED, stats={"label": CallStats(2)}))
    d = ledger.start()  # c3 called the label judge: it is the latest cycle with calls
    assert d.scored_in == f"{a.group}-c3"

"""Attempt groups of a ``cxv data build`` across usage-limit resumes (task 1.5, FR-D9).

A full scoring run spans several Claude usage-limit windows: each ``cxv data build`` that hits
the limit ends, and the same command is run again after the reset. One MLflow run per attempt
(the earlier run is already KILLED and is never reopened), tied together by the tag
``cxv.attempt_group``. The group is ``sha256(config hash, judge store name, pilot flags)``: the
same command resumes the same group. After an attempt ends ``completed`` the next build starts
a new cycle (``<group>-c2``), so a rebuild does not inherit the counters of the finished run.

Real-call counters (``CallStats``: calls, latency, tokens, fallbacks) are reset by every
``ClaudeCliJudge.run``. The ledger ``attempts.json`` next to the verdict store keeps them per
attempt, so the final run reports cumulative figures (the sum over attempts) without reading
MLflow back. Only counters, ids and reset text are stored; no prompt, no row text.

An attempt killed hard (SIGKILL, power loss) leaves an entry without a stop reason: its verdicts
are in the store, its call counters are lost; the next start reports its run (``lost_run_id``)
so the recorder can end it KILLED. Every open attempt holds an exclusive ``flock`` on its own
``attempts.json.<group>.<n>.live`` file for the life of its process; an attempt counts as lost
only when that lock can be taken, so a concurrent live build is never declared lost. The ledger
does not depend on MLflow: an attempt with the
server down is opened and ended like any other, with ``run_id`` null.

Several builds can share one store (a pilot next to the full run): every read-modify-write holds
an exclusive ``flock`` on ``attempts.json.lock`` and writes through a per-process tmp file.
Host code only.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from cx_voice.common.judge_cli import CallStats
from cx_voice.common.judge_stats import input_tokens, stats_metrics

LEDGER_FILE = "attempts.json"
GROUP_TAG = "cxv.attempt_group"
ATTEMPT_TAG = "cxv.attempt"
STOP_REASON_TAG = "cxv.stop_reason"
RESET_TAG = "cxv.limit_reset"
STOP_STAGE_TAG = "cxv.stop_stage"
PREV_RUN_TAG = "cxv.prev_attempt_run"
SCORED_IN_TAG = "cxv.scored_in_group"
"""Set when the judge work of this build was done in the previous (completed) cycle."""
STOP_LOST = "lost"
"""``cxv.stop_reason`` of a run whose attempt never ended (SIGKILL), set by the next attempt."""
STOP_COMPLETED, STOP_LIMIT, STOP_ERROR, STOP_INTERRUPTED = (
    "completed",
    "usage_limit",
    "error",
    "interrupted",
)
STAGES = ("score", "label")


def group_id(cfg_hash: str, store_name: str, flags: Sequence[object] = ()) -> str:
    """Base id of the attempt group: build config hash, judge-store name and pilot flags."""
    blob = json.dumps([cfg_hash, store_name, [str(f) for f in flags]], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass
class AttemptStart:
    group: str
    n: int
    prev_run_id: str | None
    """The last attempt of this cycle that had an MLflow run (``cxv.prev_attempt_run``)."""
    lost_run_id: str | None = None
    """Run of the previous attempt when it never ended (SIGKILL): still RUNNING in MLflow."""
    scored_in: str | None = None
    """The latest earlier cycle of this group that made real judge calls (``None``: none did).

    A rebuild that calls no judge names this cycle as the one that did the scoring."""


@dataclass
class AttemptEnd:
    stop_reason: str
    reset: str | None = None
    stage: str | None = None
    stats: Mapping[str, CallStats] = field(default_factory=dict)
    items: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    """``stage -> (items done, items total)`` of the judge stages that started."""


class AttemptLedger:
    """``attempts.json``: attempts of every group on one judge store. Locked, atomic writes."""

    def __init__(self, path: Path, base_group: str) -> None:
        self.path = path
        self.base = base_group
        self._live: IO[str] | None = None
        self._live_path: Path | None = None

    # -- file ---------------------------------------------------------------------------------

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Exclusive ``flock`` on the sidecar ``attempts.json.lock`` (released on process exit)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_name(self.path.name + ".lock").open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"groups": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raise ValueError(f"corrupt attempt ledger: {self.path.name}") from None
        if not isinstance(data, dict) or not isinstance(data.get("groups"), dict):
            raise ValueError(f"corrupt attempt ledger: {self.path.name}")
        return data

    def _save(self, data: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(data, sort_keys=True))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def _entry(self, data: dict[str, Any]) -> dict[str, Any]:
        entry: dict[str, Any] = data["groups"].setdefault(self.base, {"cycle": 1, "attempts": []})
        return entry

    @staticmethod
    def _name(base: str, cycle: int) -> str:
        return base if cycle == 1 else f"{base}-c{cycle}"

    def _live_file(self, group: str, n: int) -> Path:
        return self.path.with_name(f"{self.path.name}.{group}.{n}.live")

    def _is_dead(self, group: str, n: int) -> bool:
        """True when no process holds attempt ``n``'s live lock (it was killed or it ended)."""
        path = self._live_file(group, n)
        if self._live_path == path:
            return False  # our own attempt
        if not path.exists():
            return True
        with path.open("a") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(fh, fcntl.LOCK_UN)
        path.unlink(missing_ok=True)
        return True

    def _hold_live(self, group: str, n: int) -> None:
        """Take attempt ``n``'s live lock; kept until :meth:`end` or process exit."""
        self._release_live()
        path = self._live_file(group, n)
        fh = path.open("a")
        fcntl.flock(fh, fcntl.LOCK_EX)
        self._live, self._live_path = fh, path

    def _release_live(self) -> None:
        if self._live is not None:
            fh, path = self._live, self._live_path
            self._live = self._live_path = None
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            finally:
                fh.close()
                if path is not None:
                    path.unlink(missing_ok=True)

    @staticmethod
    def _made_calls(row: Mapping[str, Any]) -> bool:
        """Whether an ended attempt called the judge (a killed one may have: assume it did)."""
        stats = row.get("stats")
        if stats is None:
            return row.get("stop_reason") in (None, STOP_LOST)
        return any(int(v.get("calls", 0)) > 0 for v in stats.values())

    # -- attempts -----------------------------------------------------------------------------

    def start(self) -> AttemptStart:
        """Open the next attempt (a new cycle when the last one completed)."""
        with self._locked():
            data = self._load()
            entry = self._entry(data)
            attempts: list[dict[str, Any]] = entry["attempts"]
            if attempts and attempts[-1].get("stop_reason") == STOP_COMPLETED:
                if any(self._made_calls(r) for r in attempts):
                    entry["scored_in"] = self._name(self.base, entry["cycle"])
                entry["cycle"] += 1
                attempts.clear()
            group = self._name(self.base, entry["cycle"])
            prev = next((r["run_id"] for r in reversed(attempts) if r.get("run_id")), None)
            last = attempts[-1] if attempts else None
            lost = None
            if last and last.get("stop_reason") is None and self._is_dead(group, last["n"]):
                lost = last.get("run_id")
            n = len(attempts) + 1
            attempts.append({"n": n, "run_id": None, "stop_reason": None})
            self._save(data)
            self._hold_live(group, n)
            return AttemptStart(group, n, prev, lost, entry.get("scored_in"))

    def bind(self, n: int, run_id: str) -> None:
        with self._locked():
            data = self._load()
            self._attempt(self._entry(data), n)["run_id"] = run_id
            self._save(data)

    def end(self, n: int, end: AttemptEnd) -> None:
        with self._locked():
            data = self._load()
            row = self._attempt(self._entry(data), n)
            row.update(
                stop_reason=end.stop_reason,
                reset=end.reset,
                stage=end.stage,
                stats={k: v.to_json() for k, v in end.stats.items()},
                items={k: list(v) for k, v in end.items.items()},
            )
            self._save(data)
        self._release_live()

    @staticmethod
    def _attempt(entry: Mapping[str, Any], n: int) -> dict[str, Any]:
        for row in entry["attempts"]:
            if row["n"] == n:
                found: dict[str, Any] = row
                return found
        raise ValueError(f"attempt {n} is not in the ledger")

    def previous(self, before: int) -> list[dict[str, Any]]:
        """Attempts of the current cycle with ``n < before`` (a killed one has no stats)."""
        with self._locked():
            entry = self._entry(self._load())
        return [r for r in entry["attempts"] if r["n"] < before]

    def prior_stats(self, stage: str, before: int) -> CallStats:
        """Sum of the call counters of ``stage`` over the attempts before ``before``."""
        total = CallStats()
        for row in self.previous(before):
            raw = (row.get("stats") or {}).get(stage)
            if raw is not None:
                total += CallStats.from_json(raw)
        return total

    def cycle_made_calls(self, before: int) -> bool:
        """Whether an earlier attempt of the current cycle called the judge."""
        return any(self._made_calls(r) for r in self.previous(before))

    def prior_pauses(self, before: int) -> int:
        return sum(r.get("stop_reason") == STOP_LIMIT for r in self.previous(before))


# -- metrics ----------------------------------------------------------------------------------


def stage_total_metrics(stage: str, total: CallStats, items: int) -> dict[str, float]:
    """Cumulative real-call metrics of a judge stage, under the names the stage reports use.

    ``<stage>.calls``, latency p50/p95, per-call token percentiles, ``fallback_items`` and
    ``fallback_rate`` (over ``items``), ``retries`` and the ``<stage>.cli.*`` / token counters.
    """
    out = stats_metrics(stage, total, items)
    u = total.usage
    out[f"{stage}.cli.calls"] = float(total.calls)
    out[f"{stage}.cli.thinking_tokens"] = float(total.thinking_tokens)
    prefix = "score.tokens.cli" if stage == "score" else "label.tokens"
    out[f"{prefix}.input"] = float(u.input_tokens)
    out[f"{prefix}.cache_read"] = float(u.cache_read_tokens)
    out[f"{prefix}.cache_creation"] = float(u.cache_creation_tokens)
    out[f"{prefix}.output"] = float(u.output_tokens)
    return out


def attempt_metrics(n: int, stage: str, stats: CallStats) -> dict[str, float]:
    """``attempt.<n>.<stage>.*``: what one attempt did on its own."""
    p = f"attempt.{n}.{stage}"
    return {
        f"{p}.calls": float(stats.calls),
        f"{p}.input_tokens": float(input_tokens(stats)),
        f"{p}.output_tokens": float(stats.usage.output_tokens),
        f"{p}.thinking_tokens": float(stats.thinking_tokens),
        f"{p}.fallback_items": float(stats.fallback_items),
        f"{p}.retries": float(stats.retries),
    }

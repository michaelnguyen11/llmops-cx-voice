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
are in the store, its call counters are lost. Host code only.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cx_voice.common.judge_cli import CallStats
from cx_voice.common.judge_stats import input_tokens, stats_metrics

LEDGER_FILE = "attempts.json"
GROUP_TAG = "cxv.attempt_group"
ATTEMPT_TAG = "cxv.attempt"
STOP_REASON_TAG = "cxv.stop_reason"
RESET_TAG = "cxv.limit_reset"
STOP_STAGE_TAG = "cxv.stop_stage"
PREV_RUN_TAG = "cxv.prev_attempt_run"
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


@dataclass
class AttemptEnd:
    stop_reason: str
    reset: str | None = None
    stage: str | None = None
    stats: Mapping[str, CallStats] = field(default_factory=dict)
    items: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    """``stage -> (items done, items total)`` of the judge stages that started."""


class AttemptLedger:
    """``attempts.json``: attempts of every group on one judge store. Atomic writes."""

    def __init__(self, path: Path, base_group: str) -> None:
        self.path = path
        self.base = base_group

    # -- file ---------------------------------------------------------------------------------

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
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def _entry(self, data: dict[str, Any]) -> dict[str, Any]:
        entry: dict[str, Any] = data["groups"].setdefault(self.base, {"cycle": 1, "attempts": []})
        return entry

    @staticmethod
    def _name(base: str, cycle: int) -> str:
        return base if cycle == 1 else f"{base}-c{cycle}"

    # -- attempts -----------------------------------------------------------------------------

    def start(self) -> AttemptStart:
        """Open the next attempt (a new cycle when the last one completed)."""
        data = self._load()
        entry = self._entry(data)
        attempts: list[dict[str, Any]] = entry["attempts"]
        if attempts and attempts[-1].get("stop_reason") == STOP_COMPLETED:
            entry["cycle"] += 1
            attempts.clear()
        prev = attempts[-1].get("run_id") if attempts else None
        n = len(attempts) + 1
        attempts.append({"n": n, "run_id": None, "stop_reason": None})
        self._save(data)
        return AttemptStart(self._name(self.base, entry["cycle"]), n, prev)

    def bind(self, n: int, run_id: str) -> None:
        data = self._load()
        self._attempt(self._entry(data), n)["run_id"] = run_id
        self._save(data)

    def end(self, n: int, end: AttemptEnd) -> None:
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

    @staticmethod
    def _attempt(entry: Mapping[str, Any], n: int) -> dict[str, Any]:
        for row in entry["attempts"]:
            if row["n"] == n:
                found: dict[str, Any] = row
                return found
        raise ValueError(f"attempt {n} is not in the ledger")

    def previous(self, before: int) -> list[dict[str, Any]]:
        """Ended attempts of the current cycle with ``n < before``."""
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

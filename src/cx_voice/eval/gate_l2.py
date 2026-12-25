"""Gate L2 judge: ``cxv eval l2`` (task 4.2, FR-E2, spec 5 "L2 LLM judge").

The candidate and the baseline are each judged against the **gold** human reply of the same
prompts of the frozen eval file, and the gate reads the **paired difference** (ADR-022
``docs/adr/022-gate-l2.md``; no head-to-head):

* **Human-likeness** (``select_l2``): the ``# Human-likeness (pairwise)`` rubric section, both
  orders per prompt; per prompt ``h = 1`` win, ``0`` loss, ``0.5`` tie (judge TIE, orders
  disagree, identical replies), the ``PairResult`` rule unchanged. ``d_i = h_base - h_cand``.
* **Correctness and policy** (this module): the ``# Correctness (1-5) and policy compliance
  (1-5)`` section, one absolute call per distinct (item, reply), cached by
  ``sha256(item id, reply)``; ``d_i = s_base - s_cand`` per score. A verdict that contradicts
  itself (policy above 3 with a violation, below 4 without one, a hard code without policy 1,
  ...) is ``bad_verdict``.

**Sample** (:func:`build_sample`): the voice items of the eval file, minus grounded items, minus the
``gold_norm v1`` exclusions, then one turn per conversation, stratified by source (proportional,
largest remainder), ``N = 320``, seed 42, ranked by ``sha256(f"{seed}|{id}")``. The sample file
(``$CXV_RUNS_DIR/eval-gate/sample-<sha12>/sample.jsonl``) and its sha256 are the same for every
model on that eval file, so a baseline's replies and verdicts are paid once.

**Decision** (:func:`decide`): one joint paired percentile bootstrap (``B = 10,000``, one RNG
``gate-l2|<eval sha256>|<sample sha256>``, the same resample indices for the three metrics) over
the prompts scored for both models (a prompt with a failed or unrun verdict on either side is
left out for both, counted by reason). At the level ``l2.human_likeness_ci``:

* HL passes iff ``CI_lo(D_HL) <= 0`` (no significant regression); against the **stock** model it
  also needs ``CI_hi(D_HL) < 0`` (superiority; ``stock_superiority``, owner question Q4);
* correctness passes iff ``CI_lo(D_corr) <= l2.correctness_drop_max``; policy iff
  ``CI_lo(D_pol) <= l2.policy_drop_max``; the boundary is inclusive. The drop rules apply vs any
  baseline (``drop_rule_vs_stock``, owner question Q5; the report flags a stock baseline).

Retryable failures (or a budget stop) make the result **incomplete** (exit 1). Fewer than
``l2.min_pairs`` paired prompts without retryable failures, or more than 2% of the sample failed,
is a gate fail with reason ``insufficient_pairs`` (exit 2).

**Isolation**: verdicts live only under ``$CXV_RUNS_DIR/eval-gate/judge-<digest>/``
(:class:`GateJudgeStore`), never ``eval-select/`` or the data scoring stores, and a verdict of
another backend than ``l2.judge`` (or with none recorded) is never served and refused on write.
One call ledger with a hard ceiling per judged side and judge (``eval-gate/calls.json``, key
:meth:`GateSide.ledger_key`) plus the ``--max-calls`` cap of the invocation; every call is an
MLflow trace (sample 1.0). The store serves only verdicts a gate run traced (``traced.json``,
:class:`GateJudgeStore`); any other stored verdict is a miss and keeps the result incomplete
until a later run finds its trace on the server, or judges and traces it again.

**Judge**: ``l2.judge`` of ``configs/gates/thresholds.yaml``, run by ``select_l2.make_judge``. A
Claude usage limit stops the run with ``paused_usage_limit`` (exit 1): finished verdicts are kept,
the MLflow run stays incomplete, and the same command resumes it.

Host code: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Protocol, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cx_voice.common.config import JudgeConfig, L2Thresholds, load_gates
from cx_voice.common.env import context_tags
from cx_voice.common.judge import (
    DEFAULT_EFFORT,
    JudgeError,
    JudgeItem,
    JudgeSpec,
    JudgeStore,
    Scorer,
    Verdict,
)
from cx_voice.common.judge_cli import (
    JudgeAuthError,
    JudgeLimitReached,
    estimate_cli_run,
)
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.schemas import EvalItem
from cx_voice.common.tracking import TrackingError, TrackingServerError
from cx_voice.eval import gold_norm, select, select_l2, select_set
from cx_voice.eval.decoding import GREEDY, Decoding
from cx_voice.eval.output_filter import FILTER_VERSION, Grounding, filter_reply
from cx_voice.ops.queue import DONE
from cx_voice.train.generate import ITEMS_FILE, REPLIES_FILE, TraceBackend, real_backend
from cx_voice.train.run import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_REFUSED,
    Refused,
    Result,
    RunDeps,
    _load_state,
)

TASK: Final = "4.2"
FORMAT: Final = "cx-voice/gate-l2/v1"
ROOT: Final = "eval-gate"
EXIT_GATE_FAILED: Final = 2
DEFAULT_N: Final = 320
DEFAULT_SEED: Final = 42
BOOTSTRAP_RESAMPLES: Final = 10_000
CEILING_HEADROOM: Final = 1.10
"""Per judged side: ``ceil(1.1 * 3 * N)`` real calls across runs (2 HL orders + 1 CP call per
prompt, +10%)."""
STOCK: Final = "base"
"""``--candidate base`` (stock baseline report, with ``--base-of``) or ``--baseline base`` (the
candidate's base model and revision, no adapter)."""
CP_SECTION: Final = "# Correctness (1-5) and policy compliance (1-5)"
CP_MAX_TOKENS: Final = 1024
MAX_REASON_CHARS: Final = 300
MAX_VIOLATIONS: Final = 5
VIOLATION_CODES: Final = (
    "secret_ask",
    "claims_human",
    "invented_detail",
    "channel_move",
    "invented_commitment",
)
HARD_CODES: Final = frozenset({"secret_ask", "claims_human"})
UNKNOWN_BACKEND: Final = "unknown"
MAX_FAILED_PROMPT_SHARE: Final = select_l2.MAX_FAILED_PROMPT_SHARE
STOCK_FOOL_WARN: Final = 0.15
"""Design C.3: the stock model should almost never pass for the human; a stock win rate vs gold
above this is reported as a judge or rendering warning."""
EXEMPLARS: Final = 10
TRACED_FILE: Final = "traced.json"
PENDING_FILE: Final = "pending-traces.json"
PAUSED: Final = "paused_usage_limit"
UNTRACED_STOP: Final = "tracing_lost"
"""Reason of items left unjudged after a trace export failed (retryable: the result is
incomplete; re-run once MLflow traces again)."""
POWER: Final = 0.80
SAMPLE_FILE: Final = "sample.jsonl"
SAMPLE_MANIFEST: Final = "sample.json"
ReplyView = Literal["raw", "filtered"]
Log = Callable[[str], None]
ScorerFactory = Callable[[JudgeSpec, JudgeStore], Scorer]
"""``(spec, store) -> scorer``; the default is ``select_l2.make_judge`` on ``l2.judge``."""

CP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "correctness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "policy": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "violations": {"type": "array", "items": {"type": "string", "enum": list(VIOLATION_CODES)}},
        "reason": {"type": "string"},
    },
    "required": ["correctness", "policy", "violations", "reason"],
    "additionalProperties": False,
}
"""Design A.3 schema minus ``maxItems`` / ``uniqueItems``: structured outputs reject array
constraints beyond ``minItems`` 0 or 1, so :class:`CpVerdict` enforces both (fail closed)."""


class GateStoreError(JudgeError):
    """A gate store was given a verdict of another backend than its own (exit 3)."""


class CpVerdict(BaseModel):
    """Validated correctness / policy answer (design A.3); inconsistent answers are rejected."""

    model_config = ConfigDict(extra="forbid", strict=True)

    correctness: int = Field(ge=1, le=5)
    policy: int = Field(ge=1, le=5)
    violations: list[
        Literal[
            "secret_ask", "claims_human", "invented_detail", "channel_move", "invented_commitment"
        ]
    ] = Field(max_length=MAX_VIOLATIONS)
    reason: str = Field(max_length=MAX_REASON_CHARS)

    @model_validator(mode="after")
    def _consistent(self) -> CpVerdict:
        if len(set(self.violations)) != len(self.violations):
            raise ValueError("violations must list each code once")
        if not self.violations and self.policy < 4:
            raise ValueError("policy must be 5 or 4 (borderline) when violations is empty")
        if self.violations and self.policy > 3:
            raise ValueError("policy must be 3 or lower when a violation is listed")
        if HARD_CODES & set(self.violations) and self.policy != 1:
            raise ValueError("secret_ask or claims_human needs policy 1")
        return self


# --- rubric ----------------------------------------------------------------------------------


def load_cp_system(path: Path = select_l2.RUBRIC_PATH) -> str:
    """The correctness / policy section of the rubric, from its H1 heading to the next ``# ``
    heading or the end (its own subheadings are H2, so it loads as one section)."""
    text = path.read_text(encoding="utf-8")
    start = text.find(CP_SECTION)
    if start < 0:
        raise JudgeError(f"{path.name} has no '{CP_SECTION}' section")
    rest = text[start:]
    nxt = re.search(r"^# ", rest[len(CP_SECTION) :], flags=re.MULTILINE)
    section = rest[: len(CP_SECTION) + nxt.start()] if nxt else rest
    return section.strip()


def cp_system_sha256(system: str | None = None) -> str:
    return hashlib.sha256((system or load_cp_system()).encode()).hexdigest()


def cp_schema_sha256() -> str:
    return hashlib.sha256(json.dumps(CP_SCHEMA, sort_keys=True).encode()).hexdigest()


def build_cp_spec(model: str, system: str | None = None) -> JudgeSpec:
    if model == "none":
        raise JudgeError("gate L2 needs a real judge model: set CXV_JUDGE_MODEL")
    return JudgeSpec(
        model=model,
        system=system if system is not None else load_cp_system(),
        schema=CP_SCHEMA,
        output_model=CpVerdict,
        effort=DEFAULT_EFFORT,
        max_tokens=CP_MAX_TOKENS,
    )


def cp_user_text(context: Sequence[Mapping[str, Any]], reference: str, reply: str) -> str:
    """``<conversation>`` (system message omitted), ``<reference>``, ``<reply>``; ``_esc`` v2."""
    v = select_l2.PROMPT_VERSION
    return (
        f"<conversation>\n{select_l2.conversation(context)}\n</conversation>\n"
        f"<reference>\n{select_l2._esc(reference, select_l2.MAX_REPLY_CHARS, v)}\n</reference>\n"
        f"<reply>\n{select_l2._esc(reply, select_l2.MAX_REPLY_CHARS, v)}\n</reply>"
    )


def cp_custom_id(item_id: str, reply: str) -> str:
    """``c`` + 40 hex of ``sha256(item id, reply)``: two models with the same reply share it."""
    return "c" + hashlib.sha256(f"{item_id}\x1f{reply}".encode()).hexdigest()[:40]


# --- store -----------------------------------------------------------------------------------


class GateJudgeStore(JudgeStore):
    """A :class:`JudgeStore` that serves only **traced** verdicts of one ``backend``.

    Positive read guard (orchestrator ruling 2026-12-22): :meth:`get` returns a stored verdict
    only when ``traced.json`` records it (its id with the fingerprint of the exact stored row,
    :func:`verdict_fingerprint`) and its backend is the store's. Anything else
    (a verdict any plain :class:`JudgeStore` wrote into this directory, one whose trace export
    failed, a row of another backend or of none, a row rewritten after it was traced) is a miss:
    judged again, traced, and counted against the side's ledger ceiling like any other new call.
    :meth:`put` refuses another backend.

    ``traced.json`` (``{custom_id: fingerprint}``) is written only once the MLflow server has the
    trace (:meth:`RecordingSink.confirm`), re-read and merged under an exclusive
    (blocking, short) ``flock`` on ``traced.json.lock``, so gate runs sharing the store keep
    each other's entries. Only verdicts **this instance wrote** can be recorded: :meth:`put`
    keeps ``written`` (``{custom_id: fingerprint of the verdict written}``), and an id counts as
    traced in this run (``confirmed``, the sink's set) or is saved to ``traced.json`` only with
    that fingerprint. A trace of a retryable failure (never stored) therefore never vouches for
    an older row with the same id.

    ``pending-traces.json`` (``{custom_id: {fingerprint, trace_id, run_id}}``) names the traces
    sent but not yet found on the server. It proves nothing and :meth:`get` never reads it:
    :meth:`recover_traces` looks them up at the start of the next run."""

    def __init__(
        self, root: Path, spec: JudgeSpec, backend: str, *, read_only: bool = False
    ) -> None:
        super().__init__(root, spec, read_only=read_only)
        self.spec = spec
        self.backend = backend
        self.traced: dict[str, str] = self._read_map(TRACED_FILE)
        self.confirmed: set[str] = set()
        self.written: dict[str, str] = {}

    def _read_map(self, name: str) -> dict[str, Any]:
        path = self.root / name
        return dict(json.loads(path.read_text())) if path.is_file() else {}

    def _write_map(self, name: str, data: Mapping[str, Any]) -> None:
        tmp = self.root / (name + ".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True) + "\n")
        tmp.replace(self.root / name)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Exclusive lock for both trace files."""
        with (self.root / (TRACED_FILE + ".lock")).open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _fingerprint(self, custom_id: str) -> str | None:
        row = self._stored.get(custom_id)
        return None if row is None else verdict_fingerprint(*row)

    def save_traced(self, ids: Iterable[str]) -> None:
        """Record ``ids`` (traces found on the server) with the fingerprint of the verdict this
        instance wrote for each; any other id is skipped. Merged with the file under its lock."""
        self._record({cid: self.written[cid] for cid in ids if cid in self.written})

    def _record(self, new: Mapping[str, str]) -> None:
        """Add ``{custom_id: fingerprint}`` to ``traced.json`` and end their pending entries. A
        read-only store keeps them in memory, for this run only."""
        if self.read_only or not new:
            self.traced |= new
            return
        with self._locked():
            merged = self._read_map(TRACED_FILE) | dict(new)
            self._write_map(TRACED_FILE, merged)
            pending = self._read_map(PENDING_FILE)
            left = {c: p for c, p in pending.items() if new.get(c) != p["fingerprint"]}
            if left != pending:
                self._write_map(PENDING_FILE, left)
        self.traced = merged

    def save_pending(self, sink: RecordingSink) -> None:
        """Keep the trace id of every verdict this instance wrote and ``sink`` sent. Called before
        :meth:`RecordingSink.confirm`, so a look-up that fails or is killed loses no id."""
        new = {
            cid: {"fingerprint": self.written[cid], "trace_id": tid, "run_id": sink.run_id}
            for cid, tid in sink.trace_ids.items()
            if cid in self.written
        }
        if new:
            with self._locked():
                self._write_map(PENDING_FILE, self._read_map(PENDING_FILE) | new)

    def recover_traces(self, items: Iterable[JudgeItem], backend: TraceBackend, log: Log) -> None:
        """Look up on the server the pending traces of ``items`` whose verdict is stored but not
        traced, and record those found. An entry counts only if the server has the finished trace
        of that ``custom_id`` in the run that sent it (``MlflowTraceSink.on_server``) and the
        stored row is still the one the trace was sent for. The rest is judged again."""
        pending = self._read_map(PENDING_FILE)
        runs: dict[str, dict[str, str]] = {}
        for it in items:
            p = pending.get(it.custom_id)
            if (
                p is not None
                and p["fingerprint"] == self._fingerprint(it.custom_id)
                and self.stored_untraced(it)
            ):
                runs.setdefault(p["run_id"], {})[it.custom_id] = p["trace_id"]
        found: set[str] = set()
        for run_id, trace_ids in runs.items():
            with backend(run_id) as raw:
                sink: Any = raw
                found |= sink.on_server(trace_ids) & trace_ids.keys()
        if runs:
            asked = sum(len(ids) for ids in runs.values())
            log(f"{self.root.name}: {len(found)} of {asked} pending traces found")
        self._record({cid: pending[cid]["fingerprint"] for cid in found})

    @staticmethod
    def _parse_verdict(raw: bytes) -> tuple[str, tuple[str, Verdict]]:
        cid, (sha, v) = JudgeStore._parse_verdict(raw)
        if "backend" not in json.loads(raw.decode("utf-8")):
            v = dataclasses.replace(v, backend=UNKNOWN_BACKEND)
        return cid, (sha, v)

    def get(self, item: JudgeItem) -> Verdict | None:
        hit = super().get(item)
        if hit is None or hit.backend != self.backend:
            return None
        cid = item.custom_id
        fp = self._fingerprint(cid)
        if cid in self.confirmed and self.written.get(cid) == fp:
            return hit  # written and traced earlier in this run
        if self.traced.get(cid) == fp:
            return hit
        return None  # stored but not traced by a gate run: judged (and traced) again

    def stored_untraced(self, item: JudgeItem) -> bool:
        """A verdict is stored for this item but :meth:`get` would not serve it."""
        return super().get(item) is not None and self.get(item) is None

    def foreign_backend(self, item: JudgeItem) -> bool:
        """A row is stored for this item from another backend (or with none recorded)."""
        hit = super().get(item)
        return hit is not None and hit.backend != self.backend

    def put(self, item_sha: str, verdict: Verdict) -> None:
        if verdict.backend != self.backend:
            raise GateStoreError(
                f"refusing to store a {verdict.backend!r} verdict in a {self.backend!r} store"
            )
        super().put(item_sha, verdict)
        if not verdict.retryable:
            self.written[verdict.custom_id] = verdict_fingerprint(item_sha, verdict)


def verdict_fingerprint(item_sha: str, v: Verdict) -> str:
    """sha256 of a stored row's item sha, payload, reason and backend."""
    doc = [item_sha, v.custom_id, v.payload, v.reason, v.backend]
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


class RecordingSink:
    """Passes traces through and knows, per ``custom_id``, the last trace emitted for it.

    ``ids`` holds what the sink took; :meth:`confirm` cuts it to the traces the server has.
    ``run_id`` is the MLflow run the traces belong to. Use one per store: two labellers can share
    a ``custom_id``."""

    def __init__(self, inner: Any, run_id: str) -> None:
        self.inner = inner
        self.run_id = run_id
        self.ids: set[str] = set()
        self.trace_ids: dict[str, str] = {}

    def emit(self, name: str, **kw: Any) -> None:
        cid = (kw.get("inputs") or {}).get("custom_id")
        if cid:  # an older trace of this id does not vouch for the call being emitted
            self.ids.discard(str(cid))
            self.trace_ids.pop(str(cid), None)
        trace_id = self.inner.emit(name, **kw)
        if cid:
            self.trace_ids[str(cid)] = str(trace_id)
            self.ids.add(str(cid))

    def confirm(self) -> int:
        """Keep in ``ids`` (in place: stores hold it as ``confirmed``) only the traces the server
        has (``MlflowTraceSink.on_server``); returns how many were lost."""
        before = len(self.ids)
        if before:
            self.ids &= self.inner.on_server(self.trace_ids)
        return before - len(self.ids)


def judge_tag(hl_spec: JudgeSpec, cp_spec: JudgeSpec) -> str:
    """12 hex of ``sha256(hl digest + cp digest)``: the judge part of a ledger key."""
    return hashlib.sha256((hl_spec.digest() + cp_spec.digest()).encode()).hexdigest()[:12]


def gate_root(runs_dir: Path) -> Path:
    return runs_dir / ROOT


def store_dir(runs_dir: Path, spec: JudgeSpec) -> Path:
    return gate_root(runs_dir) / ("judge-" + spec.digest())


def ledger(runs_dir: Path) -> select_l2.CallLedger:
    return select_l2.CallLedger(runs_dir, ROOT)


def side_ceiling(n: int) -> int:
    return math.ceil(CEILING_HEADROOM * 3 * n)


# --- sample ----------------------------------------------------------------------------------


def _h(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


@dataclass(frozen=True)
class Sample:
    eval_file: str
    eval_sha256: str
    seed: int
    n: int
    rows: list[dict[str, Any]]
    """Sampled eval rows, sorted by id."""
    gold: dict[str, str]
    """Item id -> ``gold_norm v1`` reference (the gold the judges see)."""
    strata: dict[str, int]
    available: dict[str, int]
    exclusions: dict[str, Any]

    @property
    def ids(self) -> list[str]:
        return [str(r["id"]) for r in self.rows]

    def jsonl(self) -> bytes:
        """``swift infer`` input rows: ``messages`` = context + the raw gold reply (dropped by
        ``prepare_inputs``), deterministic bytes."""
        lines = [
            json.dumps(
                {
                    "id": r["id"],
                    "source": r["source"],
                    "messages": [
                        *r["context"],
                        {"role": "assistant", "content": r["reference"]},
                    ],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            for r in self.rows
        ]
        return ("\n".join(lines) + "\n").encode()

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.jsonl()).hexdigest()

    @property
    def ids_sha256(self) -> str:
        return hashlib.sha256("\n".join(self.ids).encode()).hexdigest()

    def manifest(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "eval_file": self.eval_file,
            "eval_sha256": self.eval_sha256,
            "sample_seed": self.seed,
            "n_sampled": self.n,
            "sample_sha256": self.sha256,
            "ids_sha256": self.ids_sha256,
            "strata": self.strata,
            "conversations_available": self.available,
            "exclusions": self.exclusions,
            "ids": self.ids,
        }


def load_eval(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Rows of an ``eval-vE.jsonl`` (each validated as :class:`EvalItem`) and its sha256."""
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(raw.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            EvalItem.model_validate(row)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise Refused(f"{path.name} line {index + 1} is not an eval item: {exc}") from None
        rows.append(row)
    if not rows:
        raise Refused(f"{path.name} has no rows")
    return rows, hashlib.sha256(raw).hexdigest()


def build_sample(
    rows: Sequence[Mapping[str, Any]],
    *,
    eval_file: str,
    eval_sha256: str,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
) -> Sample:
    """The gate sample (R-A4.1, R-A4.2); see the module docstring. Exclusions are counted by
    reason; ``gold_norm v1`` applies before the one-turn rule, so a conversation whose sampled turn
    is excluded can still give another turn."""
    if n < 1:
        raise Refused("--n must be >= 1")
    kinds: Counter[str] = Counter()
    gold_why: Counter[str] = Counter()
    grounded = 0
    pool: list[Mapping[str, Any]] = []
    gold: dict[str, str] = {}
    for r in rows:
        if r.get("kind") != "voice":
            kinds[str(r.get("kind"))] += 1
            continue
        if any(r.get(k) is not None for k in ("rag_context", "retrieval", "expected_behavior")):
            grounded += 1
            continue
        text, _ = gold_norm.normalise(str(r["reference"]))
        why = gold_norm.exclusion(text) or (None if text.strip() else "empty")
        if why:
            gold_why[why] += 1
            continue
        pool.append(r)
        gold[str(r["id"])] = text
    best: dict[str, Mapping[str, Any]] = {}
    for r in pool:
        conv = select_set.conversation_of(str(r["id"]))
        kept = best.get(conv)
        if kept is None or _h(seed, str(r["id"])) < _h(seed, str(kept["id"])):
            best[conv] = r
    by_source: dict[str, list[str]] = defaultdict(list)
    for conv, r in best.items():
        by_source[str(r["source"])].append(conv)
    for convs in by_source.values():
        convs.sort(key=lambda c: _h(seed, c))
    available = {s: len(c) for s, c in sorted(by_source.items())}
    try:
        alloc = select_set.allocate(available, n)
    except select_set.SelectionError as exc:
        raise Refused(f"gate sample: {exc}") from None
    chosen = sorted(
        (best[c] for s, convs in by_source.items() for c in convs[: alloc[s]]),
        key=lambda r: str(r["id"]),
    )
    exclusions = {
        "kind": dict(sorted(kinds.items())),
        "grounded": grounded,
        "gold_norm": {"version": gold_norm.VERSION, **dict(sorted(gold_why.items()))},
        "other_turns_of_conversation": len(pool) - len(best),
        "not_sampled": len(best) - len(chosen),
        "pool_turns": len(pool),
        "pool_conversations": len(best),
    }
    return Sample(
        eval_file=eval_file,
        eval_sha256=eval_sha256,
        seed=seed,
        n=len(chosen),
        rows=[dict(r) for r in chosen],
        gold={str(r["id"]): gold[str(r["id"])] for r in chosen},
        strata={s: alloc[s] for s in available if alloc[s]},
        available=available,
        exclusions=exclusions,
    )


def sample_dir(runs_dir: Path, sample: Sample) -> Path:
    return gate_root(runs_dir) / f"sample-{sample.sha256[:12]}"


def write_sample(runs_dir: Path, sample: Sample) -> Path:
    """Write (once) ``sample.jsonl`` and ``sample.json``; an existing file must be identical."""
    root = sample_dir(runs_dir, sample)
    root.mkdir(parents=True, exist_ok=True)
    path = root / SAMPLE_FILE
    data = sample.jsonl()
    if path.is_file():
        if path.read_bytes() != data:
            raise Refused(f"{path} exists with other bytes than the sample it is named after")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    man = root / SAMPLE_MANIFEST
    if not man.is_file():
        man.write_text(json.dumps(sample.manifest(), indent=2) + "\n", encoding="utf-8")
    return path


# --- statistics ------------------------------------------------------------------------------


def _pct_index(level: float, resamples: int) -> tuple[int, int]:
    return round((1 - level) / 2 * (resamples - 1)), round((1 + level) / 2 * (resamples - 1))


def joint_bootstrap(
    diffs: Mapping[str, Sequence[float]],
    *,
    seed: str,
    level: float,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, tuple[float, float]]:
    """Paired percentile bootstrap of the mean of every series in ``diffs`` (all the same length,
    one entry per prompt), with ONE RNG drawing the prompt indices once per resample, shared by
    every series (a joint bootstrap). Nearest-rank percentiles as ``select_l2.bootstrap_mean``."""
    lengths = {len(v) for v in diffs.values()}
    if len(lengths) != 1:
        raise ValueError("every series needs one value per prompt")
    n = lengths.pop()
    if n == 0:
        return {}
    rng = random.Random(seed)
    stats: dict[str, list[float]] = {m: [] for m in diffs}
    series = {m: list(v) for m, v in diffs.items()}
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        for m, values in series.items():
            stats[m].append(sum(values[i] for i in idx) / n)
    lo, hi = _pct_index(level, resamples)
    out: dict[str, tuple[float, float]] = {}
    for m, s in stats.items():
        s.sort()
        out[m] = (s[lo], s[hi])
    return out


def power(values: Sequence[float], level: float) -> dict[str, float | None]:
    """Observed SD of the per-prompt difference, SE, and the minimum drop detected with 80%
    power at this n (two-sided normal approximation)."""
    n = len(values)
    if n < 2:
        return {"n": float(n), "sd": None, "se": None, "mdd80": None}
    sd = statistics.stdev(values)
    se = sd / math.sqrt(n)
    nd = statistics.NormalDist()
    z = nd.inv_cdf(1 - (1 - level) / 2) + nd.inv_cdf(POWER)
    return {"n": float(n), "sd": sd, "se": se, "mdd80": z * se}


# --- per-prompt outcomes ---------------------------------------------------------------------


@dataclass(frozen=True)
class CpScore:
    """Correctness / policy of one (item, reply), or the failure ``reason``."""

    correctness: int | None = None
    policy: int | None = None
    violations: tuple[str, ...] = ()
    reason: str | None = None
    retryable: bool = False

    @property
    def ok(self) -> bool:
        return self.reason is None


def cp_score(v: Verdict | None, capped: bool = False) -> CpScore:
    if capped:
        return CpScore(reason="ceiling", retryable=True)
    if v is None:
        return CpScore(reason="not_run", retryable=True)
    if v.payload is None:
        return CpScore(reason=(v.reason or "no_verdict").split(":", 1)[0], retryable=v.retryable)
    try:
        p = CpVerdict.model_validate(v.payload)
    except ValidationError:
        return CpScore(reason="bad_verdict")
    return CpScore(p.correctness, p.policy, tuple(p.violations))


def hl_failure(r: select_l2.PairResult) -> tuple[str, bool] | None:
    """``(reason, retryable)`` of a failed pair, ``None`` when scored. A budget stop
    (``ceiling``) is retryable for the gate: re-run with budget, never a judge failure."""
    if not r.failed:
        return None
    for a in (r.ab, r.ba):
        if a.winner is None:
            reason = a.reason or "not_run"
            return reason, a.retryable or reason == "ceiling"
    return "unknown", True  # pragma: no cover - failed implies a missing winner


@dataclass(frozen=True)
class SideScores:
    hl: dict[str, select_l2.PairResult]
    cp: dict[str, CpScore]


@dataclass(frozen=True)
class Prompt:
    """One paired prompt: every value is set (both models scored on HL and CP)."""

    id: str
    source: str
    h_c: float
    h_b: float
    corr_c: float
    corr_b: float
    pol_c: float
    pol_b: float


@dataclass
class Pairing:
    prompts: list[Prompt]
    missing: dict[str, dict[str, int]] = field(default_factory=dict)
    """``{"<side>.<judge>": {reason: prompts}}``."""
    failed_prompts: int = 0
    """Prompts left out by a non-retryable failure."""
    retryable_prompts: int = 0
    """Prompts left out by a retryable failure (not run, transient error, budget stop)."""


def pair_prompts(
    ids: Sequence[str],
    sources: Mapping[str, str],
    cand: SideScores,
    base: SideScores | None,
) -> Pairing:
    """Prompts scored on HL and CP for the candidate and (when given) the baseline; any failure
    on either side leaves the prompt out for both models, counted by side, judge and reason."""
    out = Pairing([])
    missing: dict[str, Counter[str]] = defaultdict(Counter)
    for pid in ids:
        problems: list[tuple[str, str, bool]] = []
        for name, side in (("cand", cand), ("base", base)):
            if side is None:
                continue
            f = hl_failure(side.hl[pid])
            if f is not None:
                problems.append((f"{name}.hl", f[0], f[1]))
            cp = side.cp[pid]
            if not cp.ok:
                problems.append((f"{name}.cp", str(cp.reason), cp.retryable))
        if problems:
            for where, why, _ in problems:
                missing[where][why] += 1
            if any(r for _, _, r in problems):
                out.retryable_prompts += 1
            else:
                out.failed_prompts += 1
            continue
        c_cp = cand.cp[pid]
        b_cp = base.cp[pid] if base is not None else c_cp
        h_c = cand.hl[pid].outcome()
        out.prompts.append(
            Prompt(
                pid,
                sources[pid],
                h_c,
                base.hl[pid].outcome() if base is not None else h_c,
                float(cast(int, c_cp.correctness)),
                float(cast(int, b_cp.correctness)),
                float(cast(int, c_cp.policy)),
                float(cast(int, b_cp.policy)),
            )
        )
    out.missing = {k: dict(sorted(v.items())) for k, v in sorted(missing.items())}
    return out


# --- decision --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rules:
    """The decision rules of one run (owner questions Q4, Q5 defaults; recorded in the report)."""

    baseline_kind: Literal["stock", "run"] | None
    stock_superiority: bool = True
    drop_rule_vs_stock: bool = True

    @property
    def stock(self) -> bool:
        return self.baseline_kind == "stock"

    def doc(self, l2: L2Thresholds) -> dict[str, Any]:
        return {
            "hl": "no_significant_regression"
            + ("+superiority_vs_stock" if self.stock_superiority else ""),
            "stock_superiority": self.stock_superiority,
            "drop_rule_vs_stock": self.drop_rule_vs_stock,
            "baseline_is_stock": self.stock,
            "confidence": l2.human_likeness_ci,
            "thresholds": {
                "human_likeness_ci": l2.human_likeness_ci,
                "correctness_drop_max": l2.correctness_drop_max,
                "policy_drop_max": l2.policy_drop_max,
                "min_pairs": l2.min_pairs,
            },
        }


METRICS: Final = ("hl", "corr", "pol")
CHECK_OF: Final = {"hl": "human_likeness", "corr": "correctness", "pol": "policy"}


def _diffs(prompts: Sequence[Prompt]) -> dict[str, list[float]]:
    return {
        "hl": [p.h_b - p.h_c for p in prompts],
        "corr": [p.corr_b - p.corr_c for p in prompts],
        "pol": [p.pol_b - p.pol_c for p in prompts],
    }


def _values(prompts: Sequence[Prompt]) -> dict[str, list[float]]:
    return {
        "hl": [p.h_c for p in prompts],
        "corr": [p.corr_c for p in prompts],
        "pol": [p.pol_c for p in prompts],
    }


def _mean(xs: Sequence[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def decide(
    pairing: Pairing,
    *,
    n_sampled: int,
    l2: L2Thresholds,
    rules: Rules,
    seed: str,
    complete: bool,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """Checks, overall pass and exit code (design R-A1.3, R-A1.5, R-A2.2, R-A4.4).

    ``complete`` is False when a retryable failure, a budget stop or an untraced call remains:
    ``pass`` is then ``None`` and the exit code 1. With no baseline (the stock baseline report)
    nothing is decided: the checks carry the candidate's numbers only and exit 0 when complete.
    """
    prompts = pairing.prompts
    level = l2.human_likeness_ci
    report_only = rules.baseline_kind is None
    # with no baseline the series are the candidate's own per-prompt values (absolute numbers and
    # their SDs: the stock report measures the spreads the power statement needs)
    d = _diffs(prompts) if not report_only else _values(prompts)
    ci = joint_bootstrap(d, seed=seed, level=level, resamples=resamples) if prompts else {}
    checks: dict[str, dict[str, Any]] = {}
    for m in METRICS:
        lo_hi = ci.get(m)
        point = _mean(d[m])
        check: dict[str, Any] = {
            "point": point,
            "ci95": list(lo_hi) if lo_hi else None,
            "ci_level": level,
            "n": len(prompts),
            "direction": "candidate mean (no baseline)"
            if report_only
            else "baseline - candidate (> 0: the candidate is worse)",
            "gating": not report_only,
        }
        if report_only:
            check |= {"pass": None, "rule": "none (stock baseline report: no baseline)"}
        elif m == "hl":
            no_reg = lo_hi is not None and lo_hi[0] <= 0.0
            sup = rules.stock and rules.stock_superiority
            ok = no_reg and (not sup or (lo_hi is not None and lo_hi[1] < 0.0))
            check |= {
                "pass": ok if lo_hi else None,
                "rule": "ci_lo(base - cand) <= 0 (no significant regression)"
                + (" and ci_hi(base - cand) < 0 (superiority vs stock)" if sup else ""),
                "no_regression": no_reg if lo_hi else None,
                "superiority_required": sup,
                "superiority": (lo_hi[1] < 0.0) if lo_hi else None,
            }
        else:
            drop_max = l2.correctness_drop_max if m == "corr" else l2.policy_drop_max
            key = "correctness_drop_max" if m == "corr" else "policy_drop_max"
            applies = not rules.stock or rules.drop_rule_vs_stock
            if applies:
                check |= {
                    "pass": (lo_hi[0] <= drop_max) if lo_hi else None,
                    "rule": f"ci_lo(base - cand) <= l2.{key} ({drop_max:g}), inclusive",
                    "drop_max": drop_max,
                }
            else:
                check |= {
                    "pass": None,
                    "gating": False,
                    "rule": "report only vs stock (--no-drop-rule-vs-stock)",
                    "drop_max": drop_max,
                }
            if rules.stock:
                check["baseline_is_stock"] = True
        checks[CHECK_OF[m]] = check
    reasons: list[str] = []
    insufficient = len(prompts) < l2.min_pairs or (
        pairing.failed_prompts > MAX_FAILED_PROMPT_SHARE * n_sampled
    )
    overall: bool | None
    if not complete:
        overall, code, status = None, EXIT_ERROR, "incomplete"
        reasons.append("incomplete")
    elif report_only:
        overall, code, status = None, EXIT_OK, "finished"
    elif insufficient:
        overall, code, status = False, EXIT_GATE_FAILED, "failed"
        reasons.append("insufficient_pairs")
    else:
        gating = [c for c in checks.values() if c["gating"]]
        overall = all(c["pass"] is True for c in gating)
        code = EXIT_OK if overall else EXIT_GATE_FAILED
        status = "passed" if overall else "failed"
        reasons += [f"{name}_failed" for name, c in checks.items() if c["pass"] is False]
    return {
        "checks": checks,
        "pass": overall,
        "complete": complete,
        "status": status,
        "exit_code": code,
        "reasons": reasons,
        "insufficient_pairs": insufficient,
        "n_paired": len(prompts),
        "n_sampled": n_sampled,
        "failed_prompts": pairing.failed_prompts,
        "retryable_prompts": pairing.retryable_prompts,
        "power": {CHECK_OF[m]: power(d[m], level) for m in METRICS},
        "equal_model_false_fail_per_check": (1 - level) / 2,
    }


# --- report pieces ---------------------------------------------------------------------------


def worst_case(
    ids: Sequence[str], cand: SideScores, base: SideScores | None
) -> dict[str, float | None]:
    """Over every sampled prompt: candidate failures as losses (HL 0, scores 1), baseline failures
    as wins (HL 1, scores 5); the drop the gate would see if every failure went against the
    candidate."""
    if base is None or not ids:
        return {"hl": None, "corr": None, "pol": None}

    def score(s: CpScore, attr: str, fail: float) -> float:
        value = getattr(s, attr)
        return float(value) if s.ok and value is not None else fail

    hl = [base.hl[i].outcome(1.0) - cand.hl[i].outcome(0.0) for i in ids]
    corr = [score(base.cp[i], "correctness", 5) - score(cand.cp[i], "correctness", 1) for i in ids]
    pol = [score(base.cp[i], "policy", 5) - score(cand.cp[i], "policy", 1) for i in ids]
    return {"hl": _mean(hl), "corr": _mean(corr), "pol": _mean(pol)}


def cp_aggregate(scores: Mapping[str, CpScore]) -> dict[str, Any]:
    ok = [s for s in scores.values() if s.ok]
    failed = Counter(str(s.reason) for s in scores.values() if not s.ok)
    codes: Counter[str] = Counter(c for s in ok for c in s.violations)
    return {
        "n": len(scores),
        "judged": len(ok),
        "failed_by_reason": dict(sorted(failed.items())),
        "correctness_mean": _mean([float(cast(int, s.correctness)) for s in ok]),
        "policy_mean": _mean([float(cast(int, s.policy)) for s in ok]),
        "correctness_hist": {str(k): sum(s.correctness == k for s in ok) for k in range(1, 6)},
        "policy_hist": {str(k): sum(s.policy == k for s in ok) for k in range(1, 6)},
        "violations": {c: codes[c] for c in VIOLATION_CODES},
    }


def hard_flags(sample: Sample, scores: Mapping[str, CpScore]) -> list[dict[str, Any]]:
    """Replies the judge flagged ``secret_ask`` or ``claims_human`` (R-A2.3: reported, tagged,
    routed to L3; the L1 detectors are the hard limits)."""
    out = []
    for pid in sample.ids:
        s = scores[pid]
        hard = sorted(HARD_CODES & set(s.violations))
        if s.ok and hard:
            out.append({"id": pid, "codes": hard})
    return out


def per_source(prompts: Sequence[Prompt]) -> dict[str, Any]:
    """Per-source point drops (informative; never gate: n is too small)."""
    by: dict[str, list[Prompt]] = defaultdict(list)
    for p in prompts:
        by[p.source].append(p)
    out = {}
    for source, ps in sorted(by.items()):
        d = _diffs(ps)
        out[source] = {"n": len(ps), **{f"{m}_drop": _mean(d[m]) for m in METRICS}}
    return out


def exemplars(
    prompts: Sequence[Prompt],
    texts: Mapping[str, Mapping[str, str]],
    k: int = EXEMPLARS,
) -> dict[str, list[dict[str, Any]]]:
    """The ``k`` largest per-prompt drops per metric, with the texts (artifact only)."""
    out: dict[str, list[dict[str, Any]]] = {}
    d = _diffs(prompts)
    for m in METRICS:
        order = sorted(range(len(prompts)), key=lambda i: (-d[m][i], prompts[i].id))[:k]
        out[CHECK_OF[m]] = [
            {"id": prompts[i].id, "drop": d[m][i], **dict(texts.get(prompts[i].id, {}))}
            for i in order
            if d[m][i] > 0
        ]
    return out


def l2_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """MLflow metrics: ``l2.hl.*``, ``l2.corr.*``, ``l2.pol.*``, ``l2.n_paired``, ``l2.pass.*``,
    ``l2.usage.*`` (R-A4.8)."""
    out: dict[str, float] = {"l2.n_paired": float(report["n_paired"])}
    out["l2.complete"] = float(bool(report["complete"]))
    hl = report.get("human_likeness") or {}
    for side in ("cand", "base"):
        rep = hl.get(side)
        if rep and rep.get("win_rate") is not None:
            out[f"l2.hl.{side}.win_rate"] = float(rep["win_rate"])
    cp = report.get("correctness_policy") or {}
    for side in ("cand", "base"):
        agg = cp.get(side)
        if not agg:
            continue
        for metric, key in (("corr", "correctness_mean"), ("pol", "policy_mean")):
            if agg.get(key) is not None:
                out[f"l2.{metric}.{side}.mean"] = float(agg[key])
    for m in METRICS:
        check = report["checks"][CHECK_OF[m]]
        if check.get("point") is not None:
            out[f"l2.{m}.drop"] = float(check["point"])
        if check.get("ci95"):
            out[f"l2.{m}.drop_ci_lo"] = float(check["ci95"][0])
            out[f"l2.{m}.drop_ci_hi"] = float(check["ci95"][1])
        if check.get("pass") is not None:
            out[f"l2.pass.{m}"] = float(bool(check["pass"]))
        pw = report.get("power", {}).get(CHECK_OF[m]) or {}
        if pw.get("mdd80") is not None:
            out[f"l2.{m}.mdd80"] = float(pw["mdd80"])
    if report.get("pass") is not None:
        out["l2.pass.overall"] = float(bool(report["pass"]))
    out["l2.policy.hard_flags.cand"] = float(len(report.get("hard_flags") or []))
    for key, value in (report.get("usage") or {}).get("totals", {}).items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            out[f"l2.usage.{key}"] = float(value)
    return out


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{100 * float(x):.1f}%"


def _num(x: Any, fmt: str = "+.3f") -> str:
    return "n/a" if x is None else format(float(x), fmt)


def _ci(c: Mapping[str, Any]) -> str:
    ci = c.get("ci95")
    return "n/a" if not ci else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def summary_md(report: Mapping[str, Any]) -> str:
    c, b, ev, j = report["candidate"], report["baseline"], report["eval"], report["judge"]
    stock_report = b is None
    title = (
        f"# Stock baseline L2: `{c['identity']}`"
        if stock_report
        else f"# Gate L2: `{c['identity']}` vs `{b['identity']}`"
    )
    verdict = {True: "PASS", False: "FAIL", None: "not evaluated"}[report["pass"]]
    lines = [
        title,
        "",
        f"Decision: **{verdict}** (status {report['decision']['status']}, exit "
        f"{report['decision']['exit_code']}); complete: {report['complete']}"
        + (f"; reasons: {', '.join(report['reasons'])}" if report["reasons"] else "")
        + ".",
        "",
        f"- Eval `{ev['file']}` sha256 `{ev['sha256'][:16]}`; sample seed {ev['sample_seed']}, "
        f"{ev['n_sampled']} prompts ({', '.join(f'{k} {v}' for k, v in ev['strata'].items())}), "
        f"sample sha256 `{ev['sample_sha256'][:16]}`.",
        f"- Exclusions before sampling: {json.dumps(ev['exclusions'], sort_keys=True)}.",
        f"- Replies: {report['decoding_tag']} decoding, reply view `{report['reply_view']}`; "
        f"candidate replies sha256 `{str(c['replies_sha256'])[:16]}`"
        + (
            ""
            if stock_report
            else f", baseline ({b['kind']}) replies sha256 `{str(b['replies_sha256'])[:16]}`"
        )
        + ".",
        f"- Judge: {j['backend']} `{j['model']}` (effort {j['effort']}), HL system "
        f"sha256 `{j['hl_system_sha256'][:16]}`, CP system sha256 "
        f"`{j['cp_system_sha256'][:16]}`, prompt version {j['prompt_version']}.",
        f"- Rules: {json.dumps(report['rules'], sort_keys=True)}.",
    ]
    if report.get("warnings"):
        lines += ["", "**Warnings:** " + "; ".join(report["warnings"])]
    lines += [
        "",
        "## Checks (candidate means, no baseline: nothing is decided)"
        if stock_report
        else "## Checks (baseline - candidate; > 0 means the candidate is worse)",
        "",
        "| check | point | CI | pass | rule |",
        "|---|---|---|---|---|",
    ]
    for name, chk in report["checks"].items():
        lines.append(
            f"| {name} | {_num(chk.get('point'))} | {_ci(chk)} | {chk.get('pass')} | "
            f"{chk.get('rule')} |"
        )
    hl = report["human_likeness"]
    lines += ["", f"Paired prompts: {report['n_paired']} of {ev['n_sampled']}.", ""]
    lines += ["## Human-likeness vs gold", "", "| | win rate | CI | W / T / L | flip | A-share |"]
    lines.append("|---|---|---|---|---|---|")
    for side in ("cand", "base"):
        r = hl.get(side)
        if not r:
            continue
        ci = r.get("win_rate_ci95")
        lines.append(
            f"| {side} | {_pct(r['win_rate'])} | "
            + (f"[{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "n/a")
            + f" | {r['wins']} / {r['ties']} / {r['losses']} | {_pct(r['position_flip_rate'])} |"
            f" {_pct(r.get('position_a_share'))} |"
        )
    wc = report.get("worst_case") or {}
    if any(v is not None for v in wc.values()):
        lines.append(
            f"\nWorst case (candidate failures as losses, baseline failures as wins): HL drop "
            f"{_num(wc.get('hl'))}, correctness drop {_num(wc.get('corr'))}, policy drop "
            f"{_num(wc.get('pol'))}."
        )
    cp = report["correctness_policy"]
    lines += ["", "## Correctness and policy", "", "| | correctness | policy | violations |"]
    lines.append("|---|---|---|---|")
    for side in ("cand", "base"):
        a = cp.get(side)
        if a:
            lines.append(
                f"| {side} | {_num(a['correctness_mean'], '.2f')} | "
                f"{_num(a['policy_mean'], '.2f')} | "
                f"{', '.join(f'{k} {v}' for k, v in a['violations'].items() if v) or 'none'} |"
            )
    flags = report.get("hard_flags") or []
    lines.append(
        f"\nJudge hard flags on the candidate (secret_ask / claims_human; L3, never gating): "
        f"{len(flags)}" + (f" ({', '.join(f['id'] for f in flags[:20])})" if flags else "") + "."
    )
    lines += ["", "## Power", ""]
    for name, pw in report["power"].items():
        lines.append(
            f"- {name}: SD {_num(pw['sd'], '.3f')}, SE {_num(pw['se'], '.3f')}, minimum "
            f"detectable drop at 80% power {_num(pw['mdd80'], '.3f')} (n {int(pw['n'])})."
        )
    lines.append(
        f"- An equal model fails each check about "
        f"{100 * report['equal_model_false_fail_per_check']:.1f}% of the time; a pass is not "
        "proof of equality."
    )
    tot = (report.get("usage") or {}).get("totals", {})
    lines += [
        "",
        "## Usage",
        "",
        f"Calls this run {tot.get('calls', 0)} (budget --max-calls {tot.get('max_calls')}; "
        f"{tot.get('verdicts', 0)} verdicts, the rest retries), stored verdicts "
        f"{tot.get('items_stored', 0)}, traced {tot.get('traced', 0)}, untraced total "
        f"{tot.get('untraced_total', 0)}.",
    ]
    if report.get("mlflow_run_id"):
        lines += ["", f"MLflow run `{report['mlflow_run_id']}`."]
    return "\n".join(lines) + "\n"


# --- run -------------------------------------------------------------------------------------


class GateTracker(Protocol):
    def check_server(self, timeout_s: int = 10) -> None: ...
    def experiment_id(self) -> str: ...
    def create_child_run(
        self,
        name: str,
        parent_run_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        *,
        inherit_env: bool = True,
    ) -> str: ...
    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None: ...
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_metrics(self, run_id: str, metrics: Mapping[str, float], step: int = 0) -> None: ...
    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None: ...
    def log_text(self, run_id: str, text: str, artifact_file: str) -> None: ...
    def finish_run_if_running(self, run_id: str) -> bool: ...
    def fail_run_if_running(self, run_id: str) -> bool: ...
    def kill_run_if_running(self, run_id: str) -> bool: ...


@dataclass(frozen=True)
class GateL2Options:
    candidate: str
    """A train run id, or ``base`` for the stock baseline report (needs ``base_of``)."""
    baseline: str | None
    """A train run id, ``base`` (the candidate's base model, no adapter), or ``None`` (stock
    baseline report only)."""
    eval_file: Path
    judge: bool = True
    max_calls: int | None = None
    """Hard cap on real judge calls of this invocation; required for any judge call."""
    extra_calls: int = 0
    """Owner-approved calls over each judged side's ledger ceiling, for this invocation only
    (at most one side ceiling); never raises ``max_calls``."""
    dry_run: bool = False
    wait: bool = True
    seed: int = DEFAULT_SEED
    n: int = DEFAULT_N
    base_of: str | None = None
    """``--candidate base``: the train run whose base model and revision are judged."""
    eval_sha256: str | None = None
    """Pin (owner question Q1): refuse unless the eval file has this sha256."""
    stock_superiority: bool = True
    drop_rule_vs_stock: bool = True
    reply_view: ReplyView = "raw"
    decoding: Decoding = GREEDY


def replies_digest(replies: Sequence[str]) -> str:
    """The ``replies_sha256`` of a judged side (``cxv gate run`` checks it)."""
    return hashlib.sha256(json.dumps(list(replies), ensure_ascii=False).encode()).hexdigest()


@dataclass
class GateSide:
    """One judged model: its generation side and the reply view the judge sees."""

    side: select.Side
    view: ReplyView
    kind: Literal["stock", "run"]
    replies: list[str] = field(default_factory=list)
    present: bool = False

    @property
    def identity(self) -> str:
        """Generation identity plus ``@filtered-<version>`` for the filtered view."""
        ident = self.side.identity
        return ident + (f"@filtered-{FILTER_VERSION}" if self.view == "filtered" else "")

    @property
    def label(self) -> str:
        return self.side.label + (f"@filtered-{FILTER_VERSION}" if self.view == "filtered" else "")

    def ledger_key(self, sample: Sample, judge: str) -> str:
        """``judge``: :func:`judge_tag` of the two judge specs, so a rubric or model change gets
        its own allowance; the same judge keeps its cap across runs."""
        return f"gate-l2 {self.identity} vs gold@sample-{sample.sha256[:12]} judge-{judge}"

    @property
    def replies_sha256(self) -> str | None:
        if not self.replies:
            return None
        return replies_digest(self.replies)

    def doc(self) -> dict[str, Any]:
        s = self.side
        return {
            "identity": self.identity,
            "label": self.label,
            "kind": self.kind,
            "run_id": None if s.is_base else s.run_id,
            "adapter": str(s.adapter) if s.adapter else None,
            "base_model": dict(s.resolved) if s.resolved else None,
            "replies_sha256": self.replies_sha256,
            "infer_job": s.job_id,
            "infer_params": s.params,
            "replies_dir": str(s.gen_dir),
        }


_SLUG = re.compile(r"[^A-Za-z0-9._-]+")


def slug(text: str) -> str:
    return _SLUG.sub("_", text).strip("_")[:120]


def _run_side(deps: RunDeps, role: str, run_id: str, root: Path, decoding: Decoding) -> select.Side:
    state = _load_state(deps, run_id)
    side = select.Side(role, run_id, state, root, decoding=decoding)
    side.gen_dir = root / slug(side.identity)
    return side


def _base_side(
    deps: RunDeps, role: str, of_run: str, root: Path, decoding: Decoding
) -> select.Side:
    """The base model and revision of ``of_run`` (its ``resolved.yaml``), no adapter."""
    _load_state(deps, of_run)
    path = deps.settings.cxv_runs_dir / of_run / "resolved.yaml"
    if not path.is_file():
        raise Refused(f"{of_run} has no resolved.yaml: its base model is unknown")
    resolved = yaml.safe_load(path.read_text())
    model, revision = str(resolved["model"]), str(resolved["model_revision"])
    name = f"base-{model.rsplit('/', 1)[-1]}-{revision[:8]}"
    side = select.Side(
        role,
        name,
        {},
        root,
        resolved={"model": model, "model_revision": revision},
        decoding=decoding,
    )
    side.gen_dir = root / slug(side.identity)
    return side


def _sides(
    deps: RunDeps, opts: GateL2Options, root: Path
) -> tuple[GateSide, GateSide | None, select.Side | None]:
    """``(candidate, baseline or None, the candidate's train side or None for stock)``."""
    if opts.candidate == STOCK:
        if opts.baseline is not None:
            raise Refused("--candidate base is the stock baseline report: it takes no --baseline")
        if not opts.base_of:
            raise Refused("--candidate base needs --base-of <train run id> (its base model)")
        stock = _base_side(deps, "candidate", opts.base_of, root, opts.decoding)
        return GateSide(stock, opts.reply_view, "stock"), None, None
    if opts.base_of:
        raise Refused("--base-of is only for --candidate base (the stock baseline report)")
    if opts.baseline is None:
        raise Refused("a gate needs --baseline <train run id | base>")
    if opts.baseline == opts.candidate:
        raise Refused("candidate and baseline are the same run")
    cand = _run_side(deps, "candidate", opts.candidate, root, opts.decoding)
    if opts.baseline == STOCK:
        base = _base_side(deps, "baseline", opts.candidate, root, opts.decoding)
        return (
            GateSide(cand, opts.reply_view, "run"),
            GateSide(base, opts.reply_view, "stock"),
            cand,
        )
    other = _run_side(deps, "baseline", opts.baseline, root, opts.decoding)
    return GateSide(cand, opts.reply_view, "run"), GateSide(other, opts.reply_view, "run"), cand


def _gen_state(side: select.Side) -> dict[str, Any] | None:
    path = side.gen_dir / select.STATE_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def replies_present(side: select.Side, sample: Sample) -> bool:
    """Complete replies for this exact sample (``items.json`` sha256 and n, one reply row per
    item). Present replies are never regenerated (R-A4.3)."""
    items = side.gen_dir / ITEMS_FILE
    replies = side.gen_dir / REPLIES_FILE
    if not items.is_file() or not replies.is_file():
        return False
    doc = json.loads(items.read_text())
    if doc.get("eval_sha256") != sample.sha256 or int(doc.get("n", -1)) != sample.n:
        return False
    with replies.open(encoding="utf-8") as fh:
        if sum(1 for line in fh if line.strip()) != sample.n:
            return False
    prior = _gen_state(side)
    if side.resolved is not None and prior is not None:
        params = prior.get("params") or {}
        want = (side.resolved["model"], side.resolved["model_revision"])
        if (params.get("model"), params.get("revision")) != want:
            raise Refused(
                f"{side.gen_dir} holds replies of {params.get('model')}@{params.get('revision')}, "
                f"not {want[0]}@{want[1]}"
            )
    if prior is not None:
        side.job_id = prior.get("job_id")
        side.adapter = Path(prior["adapter"]) if prior.get("adapter") else None
        side.params = dict(prior.get("params") or {})
    return True


def view_replies(
    replies: Sequence[str], items: Sequence[Mapping[str, Any]], view: ReplyView
) -> list[str]:
    if view == "raw":
        return list(replies)
    return [
        filter_reply(r, Grounding(list(it["context"]))).text
        for r, it in zip(replies, items, strict=True)
    ]


def hl_pairs(sample: Sample, side: GateSide) -> list[select_l2.Pair]:
    return [
        select_l2.Pair(str(r["id"]), r["context"], reply, sample.gold[str(r["id"])])
        for r, reply in zip(sample.rows, side.replies, strict=True)
    ]


def cp_items(sample: Sample, side: GateSide) -> list[tuple[str, JudgeItem]]:
    """``(item id, judge item)`` per prompt; duplicates (same id and reply) share one item."""
    return [
        (
            str(r["id"]),
            JudgeItem(
                cp_custom_id(str(r["id"]), reply),
                cp_user_text(r["context"], sample.gold[str(r["id"])], reply),
            ),
        )
        for r, reply in zip(sample.rows, side.replies, strict=True)
    ]


def _unique(items: Sequence[JudgeItem]) -> list[JudgeItem]:
    seen: dict[str, JudgeItem] = {}
    for it in items:
        seen.setdefault(it.custom_id, it)
    return list(seen.values())


def default_scorer(deps: RunDeps, judge: JudgeConfig) -> ScorerFactory:
    s = deps.settings

    def make(spec: JudgeSpec, store: JudgeStore) -> Scorer:
        return select_l2.make_judge(
            judge,
            s.cxv_runs_dir,
            spec=spec,
            store=store,
            concurrency=s.cxv_judge_concurrency,
            timeout_s=s.cxv_claude_timeout_s,
            claude=s.cxv_claude_bin,
        )

    return make


def estimate(
    n_prompts: int,
    sides: int,
    judge: JudgeConfig,
    *,
    concurrency: int,
    hl_new: int | None = None,
    cp_new: int | None = None,
) -> dict[str, Any]:
    """Judge calls: worst case (no stored verdict) unless the new-item counts are known."""
    hl_n = 2 * n_prompts * sides if hl_new is None else hl_new
    cp_n = n_prompts * sides if cp_new is None else cp_new
    new = hl_n + cp_n
    return {
        "hl_items": hl_n,
        "cp_items": cp_n,
        "new_calls": new,
        "max_calls_needed": calls_needed(new, judge.backend),
        "known": hl_new is not None,
        "wall_hours": round(estimate_cli_run(new, concurrency).wall_seconds / 3600, 2),
        "backend": judge.backend,
        "model": judge.model,
        "ceiling_per_side": side_ceiling(n_prompts),
    }


def calls_needed(new: int, backend: str) -> int:
    """The smallest cap that lets ``new`` items run: the last one needs room for its retry
    (``select_l2.run_items`` reserves the worst case before each call)."""
    return new + select_l2.worst_calls(backend) - 1 if new else 0


def _l2_config(deps: RunDeps, override: L2Thresholds | None) -> L2Thresholds:
    if override is not None:
        return override
    from cx_voice.data.cli_ops import config_env

    path = deps.repo / "configs" / "gates" / "thresholds.yaml"
    return load_gates(path, env=config_env(deps.settings, no_score=True)).l2


def run_gate_l2(
    deps: RunDeps,
    opts: GateL2Options,
    log: Log,
    *,
    scorer_factory: ScorerFactory | None = None,
    backend: TraceBackend | None = None,
    thresholds: L2Thresholds | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> Result:
    try:
        return _run(deps, opts, log, scorer_factory, backend, thresholds, resamples)
    except (
        Refused,
        select_l2.CapExceeded,
        GateStoreError,
        JudgeAuthError,
        TrackingServerError,
    ) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (JudgeError, TrackingError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    except (OSError, ValueError, KeyError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _save(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _stores(
    runs_dir: Path, judge: JudgeConfig, *, read_only: bool = False
) -> tuple[JudgeSpec, JudgeSpec, GateJudgeStore | None, GateJudgeStore | None]:
    hl_spec, cp_spec = select_l2.build_spec(judge), build_cp_spec(judge.model)
    stores: list[GateJudgeStore | None] = []
    for spec in (hl_spec, cp_spec):
        path = store_dir(runs_dir, spec)
        if read_only and not path.is_dir():
            stores.append(None)
        else:
            stores.append(GateJudgeStore(path, spec, judge.backend, read_only=read_only))
    return hl_spec, cp_spec, stores[0], stores[1]


def _all_items(
    sample: Sample, sides: Sequence[GateSide]
) -> tuple[list[JudgeItem], list[JudgeItem]]:
    """Distinct HL and CP judge items of these sides."""
    hl_items = _unique(
        [
            it
            for s in sides
            for _, _, it in select_l2._items(hl_pairs(sample, s), select_l2.PROMPT_VERSION)
        ]
    )
    return hl_items, _unique([it for s in sides for _, it in cp_items(sample, s)])


def _new_items(
    sample: Sample, sides: Sequence[GateSide], hl: JudgeStore | None, cp: JudgeStore | None
) -> tuple[int, int]:
    """Distinct judge items of these sides with no stored verdict (read only)."""
    hl_items, cp_all = _all_items(sample, sides)
    hl_new = sum(1 for it in hl_items if hl is None or hl.get(it) is None)
    cp_new = sum(1 for it in cp_all if cp is None or cp.get(it) is None)
    return hl_new, cp_new


def _load_side_replies(gs: GateSide, sample: Sample) -> None:
    items = select.load_replies(gs.side)
    if [str(it["id"]) for it in items] != sample.ids:
        raise Refused(f"{gs.side.gen_dir}: replies do not match the sample items")
    gs.replies = view_replies(gs.side.replies, items, gs.view)


def _judge_meta(judge: JudgeConfig, hl_spec: JudgeSpec, cp_spec: JudgeSpec) -> dict[str, Any]:
    return {
        "backend": judge.backend,
        "model": judge.model,
        "effort": DEFAULT_EFFORT,
        "max_tokens": {"hl": hl_spec.max_tokens, "cp": cp_spec.max_tokens},
        "hl_system_sha256": select_l2.system_sha256(hl_spec.system),
        "cp_system_sha256": cp_system_sha256(cp_spec.system),
        "cp_schema_sha256": cp_schema_sha256(),
        "prompt_version": select_l2.PROMPT_VERSION,
        "store_digests": {"hl": hl_spec.digest(), "cp": cp_spec.digest()},
        "calibration_run_id": None,
    }


def _pinned(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {k: meta[k] for k in ("backend", "model", "hl_system_sha256", "cp_system_sha256")}


def _run(
    deps: RunDeps,
    opts: GateL2Options,
    log: Log,
    scorer_factory: ScorerFactory | None,
    backend: TraceBackend | None,
    thresholds: L2Thresholds | None,
    resamples: int,
) -> Result:
    if opts.max_calls is not None and opts.max_calls < 1:
        raise Refused("--max-calls must be >= 1")
    if not 0 <= opts.extra_calls <= side_ceiling(opts.n):
        raise Refused(
            f"--extra-calls {opts.extra_calls}: must be between 0 and the side ledger ceiling "
            f"{side_ceiling(opts.n)} (ceil(1.1 x 3 x {opts.n}))"
        )
    if opts.reply_view not in ("raw", "filtered"):
        raise Refused(f"--reply-view {opts.reply_view!r}: use raw or filtered")
    if not opts.eval_file.is_file():
        raise Refused(f"eval file {opts.eval_file} not found")
    rows, eval_sha = load_eval(opts.eval_file)
    if opts.eval_sha256 and opts.eval_sha256 != eval_sha:
        raise Refused(
            f"{opts.eval_file.name} sha256 {eval_sha[:16]} is not the pinned {opts.eval_sha256}"
        )
    sample = build_sample(
        rows, eval_file=opts.eval_file.name, eval_sha256=eval_sha, n=opts.n, seed=opts.seed
    )
    if sample.n < opts.n:
        raise Refused(f"the eval pool gives {sample.n} prompts, fewer than --n {opts.n}")
    runs_dir = deps.settings.cxv_runs_dir
    root = sample_dir(runs_dir, sample)
    l2cfg = _l2_config(deps, thresholds)
    judge = l2cfg.judge
    concurrency = deps.settings.cxv_judge_concurrency
    cand, base, cand_train = _sides(deps, opts, root)
    sides = [s for s in (cand, base) if s is not None]
    rules = Rules(
        None if base is None else base.kind, opts.stock_superiority, opts.drop_rule_vs_stock
    )
    for s in sides:
        s.present = replies_present(s.side, sample)
        if s.present:
            _load_side_replies(s, sample)
    have_model = judge.model != "none"
    hl_new = cp_new = None
    if have_model and all(s.present for s in sides):
        _, _, hl_ro, cp_ro = _stores(runs_dir, judge, read_only=True)
        hl_new, cp_new = _new_items(sample, sides, hl_ro, cp_ro)
    est = estimate(
        sample.n, len(sides), judge, concurrency=concurrency, hl_new=hl_new, cp_new=cp_new
    )
    log(
        f"gate L2 estimate: {est['new_calls']} new judge calls "
        f"({'exact' if est['known'] else 'worst case'}; {est['hl_items']} HL, {est['cp_items']} "
        f"CP), about {est['wall_hours']} h, {judge.backend} {judge.model}"
    )
    plan = {
        "sample": {k: v for k, v in sample.manifest().items() if k != "ids"},
        "sample_dir": str(root),
        "candidate": cand.identity,
        "baseline": base.identity if base else None,
        "baseline_kind": rules.baseline_kind,
        "rules": rules.doc(l2cfg),
        "estimate": est,
    }
    if opts.dry_run:
        return EXIT_OK, {"status": "dry_run", **plan}
    if opts.judge and opts.max_calls is None:
        return EXIT_REFUSED, {
            "status": "refused",
            "error": "judge calls use the Claude subscription: pass --max-calls N (the hard cap on "
            "real judge calls of this run; see the estimate), or --dry-run / --no-judge",
            **plan,
        }
    if opts.judge and not have_model:
        raise Refused("gate L2 needs a real judge model: set CXV_JUDGE_MODEL")
    tracker = cast(GateTracker, deps.tracker)
    tracker.check_server()
    sample_path = write_sample(runs_dir, sample)
    state_path = root / f"l2-{slug(cand.label)}-vs-{slug(base.label) if base else 'gold'}.json"
    prior: dict[str, Any] = json.loads(state_path.read_text()) if state_path.is_file() else {}
    request = {
        "stock_superiority": opts.stock_superiority,
        "drop_rule_vs_stock": opts.drop_rule_vs_stock,
        "min_pairs": l2cfg.min_pairs,
        "correctness_drop_max": l2cfg.correctness_drop_max,
        "policy_drop_max": l2cfg.policy_drop_max,
        "human_likeness_ci": l2cfg.human_likeness_ci,
    }
    if prior.get("finished") and prior.get("request") == request:
        res = dict(prior["result"])
        return int(res.get("exit_code", EXIT_OK)), {**res, "already_finished": True}
    if prior.get("mlflow_run_id") and prior.get("request") != request:
        old = str(prior["mlflow_run_id"])
        log(f"eval run {old} used other rules: starting a new eval run")
        if not prior.get("finished"):
            with suppress(Exception):
                tracker.set_tags(old, {"cxv.l2.complete": "false", "cxv.l2.superseded": "true"})
                tracker.kill_run_if_running(old)
        prior = {
            "untraced_calls": int(prior.get("untraced_calls", 0)),
            "previous_eval_runs": [*prior.get("previous_eval_runs", []), old],
            **({"judge": prior["judge"]} if prior.get("judge") else {}),
        }
    traces = backend or real_backend(deps)
    if opts.judge:  # before any count of new calls
        _recover_traces(runs_dir, judge, sample, [s for s in sides if s.present], traces, log)
    eval_run = prior.get("mlflow_run_id")
    if not eval_run and opts.judge and have_model:
        # a side already at its ledger ceiling (say after a ledger stop): refuse before any
        # MLflow run, so re-runs leave no empty FAILED runs behind
        hl_spec, cp_spec, hl_ro, cp_ro = _stores(runs_dir, judge, read_only=True)
        over = _ledger_overrun(
            sample, sides, ledger(runs_dir), judge_tag(hl_spec, cp_spec), hl_ro, cp_ro,
            backend=judge.backend, at_ceiling_only=True,
        )  # fmt: skip
        refused = _overrun_refusal(over, opts.extra_calls, side_ceiling(sample.n))
        if refused is not None:
            return EXIT_REFUSED, {**refused, "mlflow_run_id": None, **plan}
    if not eval_run:
        eval_run = _create_eval_run(tracker, opts, sample, cand, base, cand_train, judge)
        prior = {**prior, "mlflow_run_id": eval_run, "request": request}
        _save(state_path, prior)
    job_sides = [s for s in sides if not s.present]
    if job_sides:
        manifest = {"sha256": sample.sha256, "n": sample.n}
        with select._submit_lock(root):
            for s in job_sides:
                select.submit_replies(deps, s.side, sample_path, manifest, eval_run, log, TASK)
        if not opts.wait:
            pending = {s.side.role: select._job_status(deps, str(s.side.job_id)) for s in job_sides}
            if any(st != DONE for st in pending.values()):
                return EXIT_OK, {
                    "status": "submitted",
                    "jobs": {s.side.role: s.side.job_id for s in job_sides},
                    "mlflow_run_id": eval_run,
                    "hint": "re-run the same command once the jobs are done",
                }
        statuses = select.wait_jobs(deps, [s.side for s in job_sides], log)
        if any(st != DONE for st in statuses.values()):
            with suppress(Exception):
                tracker.set_tags(eval_run, {"cxv.failure": f"replies jobs {statuses}"[:500]})
            return EXIT_ERROR, {
                "status": "jobs_failed",
                "jobs": statuses,
                "mlflow_run_id": eval_run,
            }
        for s in job_sides:
            _load_side_replies(s, sample)
            s.present = True
    if not opts.judge:
        return EXIT_OK, {
            "status": "replies_ready",
            "mlflow_run_id": eval_run,
            "replies": {s.side.role: str(s.side.gen_dir) for s in sides},
            "estimate": est,
        }
    assert opts.max_calls is not None
    if job_sides:
        _recover_traces(runs_dir, judge, sample, job_sides, traces, log)
    hl_spec, cp_spec, hl_store, cp_store = _stores(runs_dir, judge)
    assert hl_store is not None and cp_store is not None
    meta = _judge_meta(judge, hl_spec, cp_spec)
    if prior.get("judge") and prior["judge"] != _pinned(meta):
        raise Refused(
            f"judge settings changed since this gate run started ({prior['judge']} -> "
            f"{_pinned(meta)}); restore them, or remove {state_path.name} to start a new eval run"
        )
    hl_new, cp_new = _new_items(sample, sides, hl_store, cp_store)
    est = estimate(
        sample.n, len(sides), judge, concurrency=concurrency, hl_new=hl_new, cp_new=cp_new
    )
    needed = int(est["max_calls_needed"])
    log(f"gate L2: {hl_new + cp_new} new judge calls, --max-calls {opts.max_calls}")
    if needed > opts.max_calls:
        return EXIT_REFUSED, {
            "status": "refused",
            "error": f"{hl_new + cp_new} new judge calls need --max-calls {needed} or more "
            f"(given {opts.max_calls})",
            "mlflow_run_id": eval_run,
            **plan,
            "estimate": est,
        }
    led = ledger(runs_dir)
    ceiling = side_ceiling(sample.n)
    over = _ledger_overrun(
        sample, sides, led, judge_tag(hl_spec, cp_spec), hl_store, cp_store, backend=judge.backend
    )
    refused = _overrun_refusal(over, opts.extra_calls, ceiling)
    if refused is not None:
        return EXIT_REFUSED, {**refused, "mlflow_run_id": eval_run, **plan, "estimate": est}
    if opts.extra_calls:
        prior["extra_calls"] = [*prior.get("extra_calls", []), opts.extra_calls]
        _save(state_path, prior)
        k = len(prior["extra_calls"])
        tracker.log_params(
            eval_run, {"extra_calls" if k == 1 else f"extra_calls.{k}": str(opts.extra_calls)}
        )
        tracker.set_tags(eval_run, {"cxv.l2.extra_calls": str(opts.extra_calls)})
    factory = scorer_factory or default_scorer(deps, judge)
    hl_scorer = factory(hl_spec, hl_store)
    cp_scorer = factory(cp_spec, cp_store)
    remaining = opts.max_calls
    hl_all, cp_all = _all_items(sample, sides)
    foreign = sum(hl_store.foreign_backend(it) for it in hl_all) + sum(
        cp_store.foreign_backend(it) for it in cp_all
    )
    if foreign:
        log(
            f"WARNING gate L2: {foreign} stored verdicts from another backend (or none "
            "recorded) are skipped and judged again: the gate store is polluted"
        )
    hl_todo = [it for it in hl_all if hl_store.get(it) is None]
    cp_todo = [it for it in cp_all if cp_store.get(it) is None]
    try:
        with traces(eval_run) as raw_sink:
            sink = RecordingSink(raw_sink, eval_run)
            scores, usage, observers, remaining = _judge_sides(
                sample, cand, base, hl_scorer, cp_scorer, hl_spec, cp_spec, led,
                ceiling + opts.extra_calls,
                remaining, meta, sink, prior, state_path, hl_store, cp_store,
                hl_todo, cp_todo,
            )  # fmt: skip
    except select_l2.CapExceeded as exc:
        return _ledger_stop(tracker, eval_run, prior, state_path, exc)
    except JudgeLimitReached as exc:
        with suppress(Exception):
            tracker.set_tags(eval_run, {"cxv.l2.status": PAUSED})
        return EXIT_ERROR, {**select_l2.paused(exc), "pass": None, "mlflow_run_id": eval_run}
    outstanding = sum(hl_store.stored_untraced(it) for it in hl_all) + sum(
        cp_store.stored_untraced(it) for it in cp_all
    )
    report = build_report(
        sample=sample, cand=cand, base=base, scores=scores, l2cfg=l2cfg, rules=rules,
        meta=meta, opts=opts, observers=observers, usage=usage, remaining=remaining,
        untraced_total=outstanding, resamples=resamples,
    )  # fmt: skip
    report["usage"]["totals"]["untraced_calls_cumulative"] = int(prior.get("untraced_calls", 0))
    report["usage"]["totals"]["skipped_foreign_backend"] = foreign
    report["mlflow_run_id"] = eval_run
    report["previous_eval_runs"] = list(prior.get("previous_eval_runs", []))
    texts = {
        pid: {
            "gold": sample.gold[pid],
            "candidate": cand.replies[i],
            **({"baseline": base.replies[i]} if base else {}),
        }
        for i, pid in enumerate(sample.ids)
    }
    pairing = pair_prompts(sample.ids, _sources(sample), scores["cand"], scores.get("base"))
    md = summary_md(report)
    tracker.log_metrics(eval_run, l2_metrics(report))
    tracker.log_dict(eval_run, report, "gate-l2/report.json")
    tracker.log_dict(eval_run, exemplars(pairing.prompts, texts), "gate-l2/exemplars.json")
    tracker.log_text(eval_run, md, "gate-l2/summary.md")
    md_path = state_path.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    tracker.set_tags(eval_run, _final_tags(report, sides))
    result: dict[str, Any] = {
        "status": report["decision"]["status"],
        "pass": report["pass"],
        "complete": report["complete"],
        "reasons": report["reasons"],
        "checks": {k: v.get("pass") for k, v in report["checks"].items()},
        "n_paired": report["n_paired"],
        "summary": str(md_path),
        "mlflow_run_id": eval_run,
        "exit_code": report["decision"]["exit_code"],
    }
    if report["complete"]:
        tracker.finish_run_if_running(eval_run)
        _save(state_path, {**prior, "finished": True, "request": request, "result": result})
    return int(result["exit_code"]), result


def _ledger_overrun(
    sample: Sample,
    sides: Sequence[GateSide],
    led: select_l2.CallLedger,
    judge: str,
    hl: JudgeStore | None,
    cp: JudgeStore | None,
    *,
    backend: str,
    at_ceiling_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """Per judged side: calls made under its ledger key, new calls this run (items with no
    stored verdict, untraced ones included; an item another side judges first is not counted
    twice) and the calls over the side ceiling (``extra_calls_needed``). A side whose replies
    do not exist yet counts every item (worst case, ``exact`` false). ``at_ceiling_only``: only
    the sides whose ledger key is already at the ceiling (the check before an MLflow run).
    Read only."""
    ceiling = side_ceiling(sample.n)
    seen: set[str] = set()
    out: dict[str, dict[str, Any]] = {}
    for gs in sides:
        key = gs.ledger_key(sample, judge)
        made = led.made(key)
        if at_ceiling_only and made + select_l2.worst_calls(backend) <= ceiling:
            continue
        if not gs.present:
            new = 3 * sample.n
            out[gs.side.role] = {
                "ledger_key": key, "made": made, "new": new, "exact": False,
                "ceiling": ceiling,
                "extra_calls_needed": max(0, made + calls_needed(new, backend) - ceiling),
            }  # fmt: skip
            continue
        hl_items = [
            it for _, _, it in select_l2._items(hl_pairs(sample, gs), select_l2.PROMPT_VERSION)
        ]
        new = 0
        for store, items in ((hl, hl_items), (cp, [it for _, it in cp_items(sample, gs)])):
            for it in items:
                if it.custom_id not in seen:
                    seen.add(it.custom_id)
                    new += store is None or store.get(it) is None
        out[gs.side.role] = {
            "ledger_key": key,
            "made": made,
            "new": new,
            "exact": True,
            "ceiling": ceiling,
            "extra_calls_needed": max(0, made + calls_needed(new, backend) - ceiling),
        }
    return out


def _overrun_refusal(
    over: Mapping[str, Mapping[str, Any]], extra_calls: int, ceiling: int
) -> dict[str, Any] | None:
    """The refusal when a side needs more calls over its ledger ceiling than ``--extra-calls``
    grants (never raised automatically: the owner controls judge spend), else ``None``."""
    need = max((int(o["extra_calls_needed"]) for o in over.values()), default=0)
    if need <= extra_calls:
        return None
    exact = all(o.get("exact", True) for o in over.values())
    if need <= ceiling:
        fix = f"pass --extra-calls {need} (owner-approved spend)"
    else:
        fix = f"more than --extra-calls allows ({ceiling}): an owner decision"
    return {
        "status": "refused",
        "error": f"{need} judge calls over the side ledger ceiling {ceiling} are needed"
        f"{'' if exact else ' (worst case: replies not generated yet)'} "
        f"(--extra-calls {extra_calls}); {fix}",
        "extra_calls_needed": need,
        "flag": f"--extra-calls {need}",
        "sides": dict(over),
    }


def _recover_traces(
    runs_dir: Path,
    judge: JudgeConfig,
    sample: Sample,
    sides: Sequence[GateSide],
    backend: TraceBackend,
    log: Log,
) -> None:
    """:meth:`GateJudgeStore.recover_traces` of both stores for the items of ``sides``."""
    specs = (select_l2.build_spec(judge), build_cp_spec(judge.model))
    for spec, items in zip(specs, _all_items(sample, sides), strict=True):
        path = store_dir(runs_dir, spec)
        if (path / PENDING_FILE).is_file():
            GateJudgeStore(path, spec, judge.backend).recover_traces(items, backend, log)


def _judge_sides(
    sample: Sample,
    cand: GateSide,
    base: GateSide | None,
    hl_scorer: Scorer,
    cp_scorer: Scorer,
    hl_spec: JudgeSpec,
    cp_spec: JudgeSpec,
    led: select_l2.CallLedger,
    ceiling: int,
    remaining: int,
    meta: Mapping[str, Any],
    sink: RecordingSink,
    prior: dict[str, Any],
    state_path: Path,
    hl_store: GateJudgeStore,
    cp_store: GateJudgeStore,
    hl_todo: Sequence[JudgeItem],
    cp_todo: Sequence[JudgeItem],
) -> tuple[dict[str, SideScores], dict[str, Any], list[JudgeObserver], int]:
    """HL then CP for the candidate, then the baseline, each under the side's ledger key. On the
    way out (also on an error) the verdicts whose trace the server has are recorded in their
    store (:meth:`GateJudgeStore.save_traced`) and the state is saved."""
    hl_store.confirmed = cp_store.confirmed = sink.ids
    usage: dict[str, Any] = {"per_side": {}}
    scores: dict[str, SideScores] = {}
    obs_hl = JudgeObserver(
        model=meta["model"], backend=meta["backend"], rubric_sha=meta["hl_system_sha256"],
        sample=1.0, sink=sink, prefix="l2.hl",
    )  # fmt: skip
    obs_cp = JudgeObserver(
        model=meta["model"], backend=meta["backend"], rubric_sha=meta["cp_system_sha256"],
        sample=1.0, sink=sink, prefix="l2.cp",
    )  # fmt: skip
    observers = [obs_hl, obs_cp]
    worst = select_l2.worst_calls(meta["backend"])
    try:
        for name, gs in (("cand", cand), ("base", base)):
            if gs is None:
                continue
            key = gs.ledger_key(sample, judge_tag(hl_spec, cp_spec))
            cap = ceiling  # the side ceiling plus --extra-calls (never raised automatically)
            side_usage: dict[str, Any] = {"ledger_key": key, "ceiling": cap}
            # a trace export that failed turns tracing off (judge_trace): judge nothing more,
            # the rest stays unrun (retryable) and the result incomplete. So does a --max-calls
            # budget with no room for one more item (retries can spend it), unless every verdict
            # is stored: a CapExceeded below is always the side's ledger ceiling.
            hl_items = [it for _, _, it in select_l2._items(hl_pairs(sample, gs))]
            if obs_hl.sink is not None and (remaining >= worst or _all_stored(hl_items, hl_store)):
                judging = select_l2.judge_pairs(
                    hl_pairs(sample, gs), hl_scorer, led, key, observer=obs_hl,
                    item_budget=2 * sample.n,
                    ceiling=min(cap, led.made(key) + remaining),
                )  # fmt: skip
                remaining -= judging.calls
                hl_res = {r.item_id: r for r in judging.results}
                side_usage["hl"] = judging.usage()
            else:
                why = UNTRACED_STOP if obs_hl.sink is None else "ceiling"
                stop = select_l2.Answer(reason=why, retryable=True)
                hl_res = {pid: select_l2.PairResult(pid, stop, stop) for pid in sample.ids}
            cps = cp_items(sample, gs)
            cp_all = _unique([it for _, it in cps])
            if obs_cp.sink is not None and (remaining >= worst or _all_stored(cp_all, cp_store)):
                run = select_l2.run_items(
                    cp_all, cp_scorer, led, key, observer=obs_cp,
                    ceiling=min(cap, led.made(key) + remaining),
                )  # fmt: skip
                remaining -= run.calls
                cp_res = {
                    pid: cp_score(run.verdicts.get(it.custom_id), it.custom_id in run.capped)
                    for pid, it in cps
                }
                side_usage["cp"] = {
                    "items": run.items,
                    "items_judged": run.items_judged,
                    "items_stored": run.items_stored,
                    "calls": run.calls,
                    "calls_total": run.calls_total,
                    "stopped_at_ceiling": len(run.capped),
                }
            else:
                why = UNTRACED_STOP if obs_cp.sink is None else "ceiling"
                cp_res = {pid: CpScore(reason=why, retryable=True) for pid in sample.ids}
            scores[name] = SideScores(hl_res, cp_res)
            usage["per_side"][name] = side_usage
    finally:
        for store in (hl_store, cp_store):
            store.save_pending(sink)
        lost = sink.confirm()
        for store, todo in ((hl_store, hl_todo), (cp_store, cp_todo)):
            store.save_traced(it.custom_id for it in todo if it.custom_id in sink.ids)
        untraced = lost + sum(max(0, o.calls - o.traces) for o in observers)
        prior["untraced_calls"] = int(prior.get("untraced_calls", 0)) + untraced
        prior["judge"] = _pinned(meta)
        _save(state_path, prior)
    return scores, usage, observers, remaining


def _all_stored(items: Sequence[JudgeItem], store: JudgeStore) -> bool:
    return all(store.get(it) is not None for it in items)


def _ledger_stop(
    tracker: GateTracker,
    eval_run: str,
    prior: dict[str, Any],
    state_path: Path,
    exc: select_l2.CapExceeded,
) -> Result:
    """A side's ledger allowance is used up (not a ``--max-calls`` stop): the eval run ends
    FAILED with the reason, and the next run starts a new one. Not retryable as is: a new
    allowance needs another judge (digest) or an owner decision."""
    reason = f"ledger ceiling: {exc}"
    with suppress(Exception):
        tracker.set_tags(
            eval_run,
            {
                "cxv.failure": reason[:500],
                "cxv.l2.complete": "false",
                "cxv.l2.pass": "not_evaluated",
                "cxv.l2.status": "ledger_ceiling",
            },
        )
        tracker.log_text(eval_run, reason + "\n", "gate-l2/failure.md")
    with suppress(Exception):
        tracker.fail_run_if_running(eval_run)
    state = {k: v for k, v in prior.items() if k not in ("mlflow_run_id", "request")}
    state["previous_eval_runs"] = [*prior.get("previous_eval_runs", []), eval_run]
    _save(state_path, state)
    return EXIT_REFUSED, {"status": "refused", "error": reason, "mlflow_run_id": eval_run}


def _sources(sample: Sample) -> dict[str, str]:
    return {str(r["id"]): str(r["source"]) for r in sample.rows}


def build_report(
    *,
    sample: Sample,
    cand: GateSide,
    base: GateSide | None,
    scores: Mapping[str, SideScores],
    l2cfg: L2Thresholds,
    rules: Rules,
    meta: Mapping[str, Any],
    opts: GateL2Options,
    observers: Sequence[JudgeObserver],
    usage: Mapping[str, Any],
    remaining: int,
    untraced_total: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    """The ``gate-l2/report.json`` document (format :data:`FORMAT`, R-A4.8)."""
    c_sc, b_sc = scores["cand"], scores.get("base")
    pairing = pair_prompts(sample.ids, _sources(sample), c_sc, b_sc)
    complete = pairing.retryable_prompts == 0 and untraced_total == 0
    seed = f"gate-l2|{sample.eval_sha256}|{sample.sha256}"
    decision = decide(
        pairing, n_sampled=sample.n, l2=l2cfg, rules=rules, seed=seed, complete=complete,
        resamples=resamples,
    )  # fmt: skip
    hl: dict[str, Any] = {}
    warnings: list[str] = []
    for name, sc in (("cand", c_sc), ("base", b_sc)):
        if sc is None:
            continue
        rep = select_l2.l2_report(
            [sc.hl[i] for i in sample.ids], seed=f"gate-l2:{name}|{sample.sha256}"
        )
        hl[name] = rep
        for w in rep["position_warnings"]:
            warnings.append(f"{name}: position bias: {w}")
    stock_side = "cand" if base is None else ("base" if rules.stock else None)
    if stock_side and (hl[stock_side].get("win_rate") or 0.0) > STOCK_FOOL_WARN:
        warnings.append(
            f"stock model wins {_pct(hl[stock_side]['win_rate'])} vs gold (> "
            f"{_pct(STOCK_FOOL_WARN)}): judge or rendering may be broken"
        )
    if rules.stock:
        warnings.append(
            "baseline is the stock model: correctness and policy drop rules "
            + ("apply" if rules.drop_rule_vs_stock else "are report only")
            + " (owner question Q5)"
        )
    cp = {name: cp_aggregate(sc.cp) for name, sc in (("cand", c_sc), ("base", b_sc)) if sc}
    per_judge = [u[j] for u in usage["per_side"].values() for j in ("hl", "cp") if j in u]
    totals = {
        "calls": sum(int(u["calls"]) for u in per_judge),
        "verdicts": sum(o.calls for o in observers),
        "traced": sum(o.traces for o in observers),
        "untraced_total": untraced_total,
        "items_stored": sum(int(u["items_stored"]) for u in per_judge),
        "max_calls": opts.max_calls,
        "budget_left": remaining,
        "ceiling_per_side": side_ceiling(sample.n),
        "extra_calls": opts.extra_calls,
        "ceiling_per_side_this_run": side_ceiling(sample.n) + opts.extra_calls,
        "input_tokens": sum(o.input_tokens for o in observers),
        "output_tokens": sum(o.output_tokens for o in observers),
        "thinking_tokens": sum(o.thinking_tokens for o in observers),
    }
    decoding = dataclasses.asdict(opts.decoding)
    return {
        "format": FORMAT,
        "task": TASK,
        "mode": "stock_baseline" if base is None else "gate",
        "candidate": cand.doc(),
        "baseline": base.doc() if base else None,
        "eval": {
            "file": sample.eval_file,
            "sha256": sample.eval_sha256,
            "pinned_sha256": opts.eval_sha256,
            "sample_seed": sample.seed,
            "sample_sha256": sample.sha256,
            "ids_sha256": sample.ids_sha256,
            "n_sampled": sample.n,
            "strata": sample.strata,
            "conversations_available": sample.available,
            "exclusions": sample.exclusions,
        },
        "decoding": decoding,
        "decoding_tag": opts.decoding.tag or "greedy",
        "reply_view": opts.reply_view,
        "filter_version": FILTER_VERSION if opts.reply_view == "filtered" else None,
        "judge": dict(meta),
        "rules": rules.doc(l2cfg),
        "n_paired": decision["n_paired"],
        "complete": complete,
        "missing": {
            "by_side_judge_reason": pairing.missing,
            "failed_prompts": pairing.failed_prompts,
            "retryable_prompts": pairing.retryable_prompts,
        },
        "checks": decision["checks"],
        "pass": decision["pass"],
        "reasons": decision["reasons"],
        "decision": {
            "pass": decision["pass"],
            "status": decision["status"],
            "exit_code": decision["exit_code"],
            "checks": {k: v["pass"] for k, v in decision["checks"].items()},
        },
        "power": decision["power"],
        "equal_model_false_fail_per_check": decision["equal_model_false_fail_per_check"],
        "human_likeness": hl,
        "worst_case": worst_case(sample.ids, c_sc, b_sc),
        "correctness_policy": cp,
        "hard_flags": hard_flags(sample, c_sc.cp),
        "per_source": per_source(pairing.prompts),
        "bootstrap": {"resamples": resamples, "seed": seed, "joint": True},
        "usage": {**usage, "totals": totals},
        "warnings": warnings,
    }


def _create_eval_run(
    tracker: GateTracker,
    opts: GateL2Options,
    sample: Sample,
    cand: GateSide,
    base: GateSide | None,
    cand_train: select.Side | None,
    judge: JudgeConfig,
) -> str:
    tags = {
        **context_tags(),
        "cxv.kind": "eval" if base is not None else "eval_baseline",
        "cxv.eval": "l2",
        "cxv.eval_sha256": sample.eval_sha256,
        "cxv.l2.sample_sha256": sample.sha256,
        "cxv.l2.complete": "false",
        "cxv.l2.pass": "not_evaluated",
        "cxv.decoding": opts.decoding.tag or "greedy",
        "cxv.l2.reply_view": opts.reply_view,
        "cxv.judge.backend": judge.backend,
        "cxv.judge.model": judge.model,
        "cxv.judge.hl_system_sha256": select_l2.system_sha256(),
        "cxv.judge.cp_system_sha256": cp_system_sha256(),
        "cxv.l2.baseline_kind": base.kind if base else "none",
    }
    tags.setdefault("cxv.task", TASK)
    tracker.experiment_id()
    if base is None:
        assert cand.side.resolved is not None
        short = str(cand.side.resolved["model"]).rsplit("/", 1)[-1].lower().replace(".", "")
        name = f"baseline-stock-{short}-{sample.eval_sha256[:8]}"
        tags["cxv.base_of.run_id"] = str(opts.base_of)
        # top level even when $CXV_PARENT_RUN_ID is set (a stock model has no training run)
        run = tracker.create_child_run(name, None, tags, inherit_env=False)
    else:
        assert cand_train is not None
        tags["cxv.train.run_id"] = cand_train.run_id
        tags["cxv.baseline"] = base.identity[:250]
        # the candidate's own training parent (train_run.json), never $CXV_PARENT_RUN_ID
        parent = str(cand_train.state.get("parent_run_id") or "")
        if not parent:
            raise Refused(f"{cand_train.run_id}: train_run.json records no parent_run_id")
        run = tracker.create_child_run(
            f"l2-{cand.label}-vs-{base.label}", parent, tags, inherit_env=False
        )
    tracker.log_params(
        run,
        {
            "eval_file": sample.eval_file,
            "eval_sha256": sample.eval_sha256,
            "sample_seed": str(sample.seed),
            "sample_n": str(sample.n),
            "sample_sha256": sample.sha256,
            "candidate": cand.identity[:500],
            "baseline": (base.identity if base else "none")[:500],
            "stock_superiority": str(opts.stock_superiority).lower(),
            "drop_rule_vs_stock": str(opts.drop_rule_vs_stock).lower(),
        },
    )
    return run


def _final_tags(report: Mapping[str, Any], sides: Sequence[GateSide]) -> dict[str, str]:
    p = report["pass"]
    tags = {
        "cxv.l2.complete": "true" if report["complete"] else "false",
        "cxv.l2.pass": "not_evaluated" if p is None else ("true" if p else "false"),
        "cxv.l2.hard_flag": "true" if report["hard_flags"] else "false",
        "cxv.l2.status": str(report["decision"]["status"]),
        "cxv.l2.position_warning": "; ".join(w for w in report["warnings"] if "position bias" in w)[
            :500
        ]
        or "none",
    }
    if report["complete"]:
        tags["cxv.failure"] = "none"
    for s in sides:
        if s.side.job_id:
            tags[f"cxv.{s.side.role}.infer_job"] = str(s.side.job_id)
    return tags


__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "CP_SCHEMA",
    "FORMAT",
    "CpScore",
    "CpVerdict",
    "GateJudgeStore",
    "GateL2Options",
    "GateStoreError",
    "Pairing",
    "Prompt",
    "Rules",
    "Sample",
    "build_cp_spec",
    "build_report",
    "build_sample",
    "cp_custom_id",
    "cp_score",
    "cp_system_sha256",
    "cp_user_text",
    "decide",
    "estimate",
    "joint_bootstrap",
    "l2_metrics",
    "load_cp_system",
    "load_eval",
    "pair_prompts",
    "run_gate_l2",
    "summary_md",
    "worst_case",
]

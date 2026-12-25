"""``cxv eval calibrate-labels``: AI-made labels for ``cxv eval calibrate`` (task 4.3, FR-E3).

Owner decision 2026-12-25: there are no human annotators, Claude CLI makes the labels. A
calibration on them shows that **models agree with each other, not that the judge agrees with
people**. Every label row therefore carries its ``source`` (``ai:claude_cli:<model>``), and the
calibration and gate reports repeat it.

**Pairs.** Candidate vs gold, from replies that exist already: one or more replies dirs of
``cxv eval l2`` (``eval-gate/sample-*/<model>/``) or ``cxv eval select``
(``eval-select/sel-*/<run>/``). The gold is normalised as the judge sees it (``gold_norm``); one
pair per item, items in a seeded hash order (a larger ``n`` keeps the earlier pairs), the replies
dirs in turn. The first ``repeats`` pairs are shown again in the swapped slot order.

**Labellers.** At least two Claude models, all different from each other and from the gate judge
(``l2.judge``): the judge would otherwise be compared with itself. Each answers once per row, in
its own seeded slot order, with the judge's rubric and prompt. They never see a judge verdict:
this module reads the replies dirs and its own label stores
(``$CXV_RUNS_DIR/calibration/labeller-<digest>/``), never a judge store.

**Calls.** ``ClaudeCliJudge`` only, at most ``max_calls`` per run, counted in the ledger
``$CXV_RUNS_DIR/calibration/calls.json``, each one an MLflow trace. Labels whose trace the
server does not have are asked again (``GateJudgeStore``). A pair that another model answers in
``MAX_FAILED_RUNS`` runs is excluded, up to ``MAX_FAILED_PROMPT_SHARE`` of the pairs; more than
that is a fault of the labeller, not of the pairs, and stops the command until the counters are
reset. A usage-limit pause keeps the finished labels; no label file is written until every row
is answered.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from cx_voice.common.config import JudgeConfig
from cx_voice.common.env import context_tags
from cx_voice.common.judge import JudgeError, JudgeItem, Verdict
from cx_voice.common.judge_cli import (
    JudgeAuthError,
    JudgeLimitReached,
    is_full_model_id,
    model_key,
)
from cx_voice.common.judge_trace import JudgeObserver
from cx_voice.common.tracking import TrackingError, TrackingServerError
from cx_voice.eval import calibrate, gate_l2, gold_norm, select, select_l2
from cx_voice.train.generate import ITEMS_FILE, REPLIES_FILE, TraceBackend, read_replies
from cx_voice.train.generate import real_backend as default_backend
from cx_voice.train.run import EXIT_ERROR, EXIT_OK, EXIT_REFUSED, Refused, Result, RunDeps

FORMAT: Final = "cx-voice/calibration-labels/v1"
FAILURES_FILE: Final = "failed-runs.json"
MODEL_FAILURES: Final = frozenset({"wrong_model", "model_unknown"})
"""Answers that are never stored because the asked model did not (provably) write them. Timeouts
and API errors are not counted: they say nothing about the pair."""
MAX_FAILED_RUNS: Final = 3
"""Runs (two calls each) after which such a pair is excluded instead of asked again."""
DEFAULT_REPEATS: Final = 10
DEFAULT_SEED: Final = 42

Log = Callable[[str], None]


@dataclass(frozen=True)
class LabelOptions:
    replies_dirs: tuple[Path, ...]
    label_models: tuple[str, ...]
    """One annotator per model (``a1``, ``a2``, ... in this order)."""
    max_calls: int | None = None
    n: int = calibrate.MIN_CALIBRATION_PAIRS
    repeats: int = DEFAULT_REPEATS
    seed: int = DEFAULT_SEED
    out: Path | None = None
    dry_run: bool = False


@dataclass(frozen=True)
class Draft:
    """One row of the label file before it has labels."""

    pair_id: str
    item_id: str
    set_name: str
    context: list[dict[str, Any]]
    candidate: str
    reference: str
    candidate_ref: str
    reference_ref: str
    repeat_of: str | None = None

    def shown_a(self, annotator: str, seed: int) -> str:
        """Seeded slot order per annotator and pair; a repeat shows the other one."""
        original = self.repeat_of or self.pair_id
        candidate_first = int(_h(seed, f"{annotator}|{original}")[:8], 16) % 2 == 0
        return "candidate" if candidate_first == (self.repeat_of is None) else "reference"

    def item(self, annotator: str, seed: int) -> JudgeItem:
        """The judge's own prompt for the slot order this annotator sees."""
        order: select_l2.Order = "ab" if self.shown_a(annotator, seed) == "candidate" else "ba"
        a, b = (self.candidate, self.reference)[:: 1 if order == "ab" else -1]
        version = select_l2.PROMPT_VERSION
        return JudgeItem(
            select_l2.custom_id(self.item_id, self.candidate, self.reference, order, version),
            select_l2.build_user_text(self.context, a, b, version=version),
        )

    def row(self, labels: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        return {
            "task": "pairwise",
            "pair_id": self.pair_id,
            "item_id": self.item_id,
            "set": self.set_name,
            "context": self.context,
            "candidate": self.candidate,
            "reference": self.reference,
            "candidate_ref": self.candidate_ref,
            "reference_ref": self.reference_ref,
            "judge_prompt_version": select_l2.PROMPT_VERSION,
            "repeat_of": self.repeat_of,
            "labels": [dict(lab) for lab in labels],
        }

    def excluded_row(self, reason: str) -> dict[str, Any]:
        return {
            "task": "excluded",
            "pair_id": self.pair_id,
            "item_id": self.item_id,
            "repeat_of": self.repeat_of,
            "reason": reason,
        }


def _h(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


# --- pairs -------------------------------------------------------------------------------------


def load_pairs(replies_dir: Path) -> dict[str, Draft]:
    """Item id -> candidate-vs-gold pair of one replies dir; gold replies that ``gold_norm``
    leaves out and replies identical to the gold (the judge is never asked) are skipped."""
    state_path = replies_dir / select.STATE_FILE
    if not state_path.is_file() or not (replies_dir / ITEMS_FILE).is_file():
        raise Refused(f"{replies_dir} is not a replies dir of `cxv eval l2` or `cxv eval select`")
    run_id = str(json.loads(state_path.read_text())["run_id"])
    doc = json.loads((replies_dir / ITEMS_FILE).read_text())
    items: list[dict[str, Any]] = doc["items"]
    replies = read_replies(replies_dir / REPLIES_FILE, items)
    gold = gold_norm.apply(items, [str(it["reference"]) for it in items], gold_norm.VERSION)
    set_name = replies_dir.resolve().parent.name
    out: dict[str, Draft] = {}
    for it, reply, reference in zip(items, replies, gold.replies, strict=True):
        item_id = str(it["id"])
        pair = select_l2.Pair(item_id, it["context"], reply, reference)
        if item_id in gold.excluded or pair.identical or not reply.strip():
            continue
        key = json.dumps([item_id, reply, reference])
        out[item_id] = Draft(
            "cal-" + hashlib.sha256(key.encode()).hexdigest()[:12],
            item_id,
            set_name,
            it["context"],
            reply,
            reference,
            f"run:{run_id}",
            f"human:{set_name}/{doc['eval_file']}@gold-{gold_norm.VERSION}",
        )
    return out


def draw(pools: Sequence[Mapping[str, Draft]], n: int, repeats: int, seed: int) -> list[Draft]:
    """``n`` pairs, one per item, and the first ``repeats`` of them again."""
    ids = sorted({i for p in pools for i in p}, key=lambda i: _h(seed, i))
    if len(ids) < n:
        raise Refused(f"the replies dirs hold {len(ids)} usable items, fewer than --n {n}")
    chosen: list[Draft] = []
    for rank, item_id in enumerate(ids[:n]):
        having = [p[item_id] for p in pools if item_id in p]
        chosen.append(having[rank % len(having)])
    again = [
        Draft(**{**vars(d), "pair_id": d.pair_id + "-r", "repeat_of": d.pair_id})
        for d in chosen[:repeats]
    ]
    return chosen + again


# --- options -----------------------------------------------------------------------------------


def check_models(models: Sequence[str], judge: JudgeConfig) -> None:
    """At least two labellers, distinct and none the judge. Full model ids only: an alias
    (``opus``, ``...-latest``) can resolve to the judge's own model."""
    if not is_full_model_id(judge.model):
        raise Refused(f"judge model {judge.model!r} is an alias: set the full id (CXV_JUDGE_MODEL)")
    if len(models) < calibrate.MIN_LABELS_PER_PAIR:
        raise Refused(f"give --label-model at least {calibrate.MIN_LABELS_PER_PAIR} times")
    for m in models:
        if not is_full_model_id(m):
            raise Refused(f"--label-model {m!r}: give the full model id, not an alias")
        if model_key(m) == model_key(judge.model):
            raise Refused(
                f"--label-model {m} is the judge model: the judge would agree with itself"
            )
    if len({model_key(m) for m in models}) != len(models):
        raise Refused("each --label-model must be a different model")


# --- run ---------------------------------------------------------------------------------------


def run_labels(
    deps: RunDeps,
    opts: LabelOptions,
    log: Log,
    *,
    scorer_factory: gate_l2.ScorerFactory | None = None,
    backend: TraceBackend | None = None,
) -> Result:
    """Exit 0 label file written (or dry run), 1 incomplete, paused or error, 3 refused."""
    try:
        return _run(deps, opts, log, scorer_factory, backend)
    except JudgeLimitReached as exc:
        return EXIT_ERROR, select_l2.paused(exc)
    except (
        Refused,
        calibrate.Refused,
        select_l2.CapExceeded,
        JudgeAuthError,
        TrackingServerError,
    ) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (JudgeError, TrackingError, OSError, ValueError, KeyError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


@dataclass(eq=False)
class _Labeller:
    annotator: str
    source: str
    store: gate_l2.GateJudgeStore
    items: dict[str, JudgeItem]
    """``pair_id`` -> the prompt this annotator sees."""

    @property
    def failures_path(self) -> Path:
        return self.store.root / FAILURES_FILE

    def _failures(self) -> dict[str, dict[str, Any]]:
        path = self.failures_path
        return dict(json.loads(path.read_text())) if path.is_file() else {}

    def count_failures(self, items: Sequence[JudgeItem], got: Mapping[str, Verdict]) -> None:
        """One more failed run for every item another model answered (or an unnamed one)."""
        failures = self._failures()
        for it in items:
            v = got.get(it.custom_id)
            if v is not None and v.reason in MODEL_FAILURES:
                runs = int(failures.get(it.custom_id, {}).get("runs", 0)) + 1
                failures[it.custom_id] = {"runs": runs, "reason": v.reason}
        tmp = self.failures_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(failures, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.failures_path)

    def given_up(self) -> dict[str, str]:
        """``custom_id`` -> reason of the items that failed that way in ``MAX_FAILED_RUNS`` runs."""
        return {
            cid: str(f["reason"])
            for cid, f in self._failures().items()
            if f["runs"] >= MAX_FAILED_RUNS
        }

    def given_up_pairs(self, drafts: Sequence[Draft]) -> set[str]:
        """The pairs of ``drafts`` (a repeat counts as its original) left without a label."""
        done = self.given_up()
        return {
            d.repeat_of or d.pair_id
            for d in drafts
            if (it := self.items[d.pair_id]).custom_id in done and self.store.get(it) is None
        }

    def new(self) -> list[JudgeItem]:
        done = self.given_up()
        return [
            it
            for it in self.items.values()
            if self.store.get(it) is None and it.custom_id not in done
        ]


def _labeller_fault(
    opts: LabelOptions, drafts: Sequence[Draft], labellers: Sequence[_Labeller]
) -> dict[str, Any] | None:
    """The error when more pairs were given up than may be excluded automatically."""
    given_up = {lb: pairs for lb in labellers if (pairs := lb.given_up_pairs(drafts))}
    pairs = set().union(*given_up.values())
    if len(pairs) <= select_l2.MAX_FAILED_PROMPT_SHARE * opts.n:
        return None
    who = ", ".join(f"{lb.source} {len(p)}" for lb, p in given_up.items())
    files = " ".join(str(lb.failures_path) for lb in given_up)
    return {
        "status": "labeller_fault",
        "error": f"another model answered {len(pairs)} of {opts.n} pairs in {MAX_FAILED_RUNS} runs "
        f"({who}); at most {select_l2.MAX_FAILED_PROMPT_SHARE:.0%} may be excluded. Repair the "
        f"labeller, then delete {files} and re-run",
    }


def _run(
    deps: RunDeps,
    opts: LabelOptions,
    log: Log,
    scorer_factory: gate_l2.ScorerFactory | None,
    backend: TraceBackend | None,
) -> Result:
    judge = calibrate.gate_judge(deps.settings, deps.repo)
    check_models(opts.label_models, judge)
    if opts.n < calibrate.MIN_CALIBRATION_PAIRS:
        raise Refused(f"--n must be at least {calibrate.MIN_CALIBRATION_PAIRS} (the pass rule)")
    if not 0 <= opts.repeats <= opts.n:
        raise Refused("--repeats must be between 0 and --n")
    if not opts.replies_dirs:
        raise Refused("give at least one --replies-dir")
    drafts = draw([load_pairs(d) for d in opts.replies_dirs], opts.n, opts.repeats, opts.seed)
    calls = len(drafts) * len(opts.label_models)
    need = gate_l2.calls_needed(calls, judge.backend)
    plan = {
        "pairs": opts.n,
        "repeats": opts.repeats,
        "label_models": list(opts.label_models),
        "judge_model": judge.model,
        "calls_without_stored_labels": calls,
    }
    log(f"calibration labels: {len(drafts)} rows x {len(opts.label_models)} models, {calls} calls")
    if opts.dry_run:
        return EXIT_OK, {"status": "dry_run", **plan}
    if opts.max_calls is None:
        raise Refused(f"pass --max-calls N, the hard cap on Claude calls ({need} is enough)")

    tracker = cast(gate_l2.GateTracker, deps.tracker)
    tracker.check_server()
    traces = backend or default_backend(deps)
    root = deps.settings.cxv_runs_dir / calibrate.DIR
    factory = scorer_factory or gate_l2.default_scorer(deps, judge)
    labellers: list[_Labeller] = []
    for i, model in enumerate(opts.label_models, start=1):
        spec = select_l2.build_spec(judge.model_copy(update={"model": model}))
        store = gate_l2.GateJudgeStore(root / f"labeller-{spec.digest()}", spec, judge.backend)
        name = f"a{i}"
        labellers.append(
            _Labeller(
                name,
                calibrate.ai_source(judge.backend, model),
                store,
                {d.pair_id: d.item(name, opts.seed) for d in drafts},
            )
        )
    for lb in labellers:
        lb.store.recover_traces(lb.items.values(), traces, log)
    if fault := _labeller_fault(opts, drafts, labellers):
        return EXIT_ERROR, {**plan, **fault}
    new = sum(len(lb.new()) for lb in labellers)
    need = gate_l2.calls_needed(new, judge.backend)
    if need > opts.max_calls:
        raise Refused(f"{new} new calls: --max-calls must be at least {need}")

    sources = ",".join(lb.source for lb in labellers)
    tracker.experiment_id()
    plan_sha = hashlib.sha256(json.dumps([d.pair_id for d in drafts]).encode()).hexdigest()
    tags = {
        **context_tags(),
        "cxv.kind": "eval",
        "cxv.eval": "calibrate_labels",
        "cxv.calibrate.label_kind": calibrate.AI,
        "cxv.calibrate.label_source": sources,
    }
    tags.setdefault("cxv.task", calibrate.TASK)
    run_id = tracker.create_child_run(
        f"calibration-labels-{plan_sha[:8]}", None, tags, inherit_env=False
    )
    try:
        tracker.log_params(
            run_id,
            {
                "label_source": sources,
                "judge_model": judge.model,
                "pairs": str(opts.n),
                "repeats": str(opts.repeats),
                "seed": str(opts.seed),
                "max_calls": str(opts.max_calls),
                "replies_dirs": ",".join(str(d) for d in opts.replies_dirs)[:5000],
            },
        )
        usage = _ask(deps, labellers, factory, traces, run_id, opts)
        out = _write(root, opts, drafts, labellers)
    except BaseException:
        with suppress(Exception):
            tracker.fail_run_if_running(run_id)
        raise
    result = {**out, **usage, "label_source": sources, "mlflow_run_id": run_id}
    tracker.log_metrics(
        run_id,
        {f"calibrate_labels.{k}": float(result[k]) for k in ("pairs", "excluded", "calls")},
    )
    tracker.log_dict(run_id, {"format": FORMAT, **plan, **result}, "calibrate-labels/manifest.json")
    if result["status"] != "finished":
        tracker.fail_run_if_running(run_id)
        return EXIT_ERROR, result
    tracker.set_tags(run_id, {"cxv.labels_sha256": str(result["labels_sha256"])})
    tracker.finish_run_if_running(run_id)
    return EXIT_OK, result


def _ask(
    deps: RunDeps,
    labellers: Sequence[_Labeller],
    factory: gate_l2.ScorerFactory,
    backend: TraceBackend,
    run_id: str,
    opts: LabelOptions,
) -> dict[str, int]:
    """Fill the label stores: at most ``max_calls`` real calls over all labellers."""
    assert opts.max_calls is not None
    ledger = select_l2.CallLedger(deps.settings.cxv_runs_dir, calibrate.DIR)
    calls = 0
    with backend(run_id) as raw:
        for lb in labellers:
            items = lb.new()
            if not items:
                continue
            spec = lb.store.spec
            sink = gate_l2.RecordingSink(raw, run_id)
            lb.store.confirmed = sink.ids
            observer = JudgeObserver(
                model=spec.model, backend=lb.store.backend,
                rubric_sha=select_l2.system_sha256(spec.system), sample=1.0, sink=sink,
                prefix="calibrate.label",
            )  # fmt: skip
            key = f"labels {lb.source} spec-{spec.digest()}"
            try:
                got = select_l2.run_items(
                    items, factory(spec, lb.store), ledger, key, observer=observer,
                    ceiling=ledger.made(key) + opts.max_calls - calls,
                )  # fmt: skip
            finally:
                lb.store.save_pending(sink)
                sink.confirm()
                lb.store.save_traced(sink.ids)
            calls += got.calls
            lb.count_failures(items, got.verdicts)
            if observer.sink is None:
                break  # tracing lost: ask nothing more
    return {"calls": calls}


def _write(
    root: Path, opts: LabelOptions, drafts: Sequence[Draft], labellers: Sequence[_Labeller]
) -> dict[str, Any]:
    """The label file, once every row has a final answer from every labeller. A pair one of them
    can never label (refused, bad answer, another model answered) is left out with its repeat; an
    ``excluded`` row of the file names it and the reason."""
    labels: dict[str, list[dict[str, str]]] = {d.pair_id: [] for d in drafts}
    excluded: dict[str, str] = {}
    open_rows = 0
    given_up = {lb.annotator: lb.given_up() for lb in labellers}
    for d in drafts:
        for lb in labellers:
            item = lb.items[d.pair_id]
            v = lb.store.get(item)
            if v is None and (why := given_up[lb.annotator].get(item.custom_id)):
                excluded.setdefault(d.pair_id, why)
                continue
            if v is None:
                open_rows += 1
                continue
            answer = select_l2._answer(v)
            if answer.winner is None:
                excluded.setdefault(d.pair_id, answer.reason or "no_answer")
                continue
            labels[d.pair_id].append(
                {
                    "annotator": lb.annotator,
                    "source": lb.source,
                    "shown_a": d.shown_a(lb.annotator, opts.seed),
                    "answer": answer.winner,
                }
            )
    for d in drafts:
        if d.repeat_of in excluded:
            excluded.setdefault(d.pair_id, "original_excluded")
    kept = [d for d in drafts if d.pair_id not in excluded]
    pairs = sum(d.repeat_of is None for d in kept)
    out: dict[str, Any] = {
        "status": "finished",
        "pairs": pairs,
        "excluded": len(excluded),
        "excluded_by_reason": dict(sorted(Counter(excluded.values()).items())),
    }
    if fault := _labeller_fault(opts, drafts, labellers):
        return {**out, **fault}
    if open_rows:
        return {
            **out,
            "status": "incomplete",
            "error": f"{open_rows} labels are missing or were not traced; re-run the same command",
        }
    if pairs < calibrate.MIN_CALIBRATION_PAIRS:
        return {
            **out,
            "status": "too_few_pairs",
            "error": f"{pairs} labelled pairs, {calibrate.MIN_CALIBRATION_PAIRS} needed: re-run "
            "with a larger --n (finished labels are reused)",
        }
    rows = [d.row(labels[d.pair_id]) for d in kept]
    rows += [d.excluded_row(excluded[d.pair_id]) for d in drafts if d.pair_id in excluded]
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    sha = hashlib.sha256(body.encode()).hexdigest()
    path = opts.out or root / f"labels-ai-{sha[:8]}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    calibrate.load_labels(tmp)  # the file must pass the reader's own rules
    tmp.replace(path)
    return {**out, "labels": str(path), "labels_sha256": sha}


__all__ = ["Draft", "LabelOptions", "check_models", "draw", "load_pairs", "run_labels"]

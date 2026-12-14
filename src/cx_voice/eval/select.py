"""``cxv eval select``: one sweep candidate against a reference on the selection set (4.1, 4.2).

Steps (each resumable; re-running the same command picks up where it stopped):

1. **Replies.** For the candidate and the reference train runs, one queued ``swift infer`` job on
   the selection set (``cx_voice.eval.select_set``; its sha256 is checked), thinking off, the
   same argv as ``cxv train generate`` (``generate.infer_argv``). Replies live under
   ``$CXV_RUNS_DIR/eval-select/sel-<sha12>/<run_id>/`` and are reused by later comparisons
   (pilot A's replies are generated once). The queue runs one job at a time.
2. **L1** (``select_l1``) on both reply sets: hard limits (claims_human, PII canaries, think
   tags) and the soft rates.
3. **Tool drift vs base** (optional ``--drift-report``): read from a ``drift.py score`` report
   whose baseline is ``base`` and which holds the candidate's adapter. Drift runs on the tool
   items through its own queued jobs; this command does not start them.
4. **L2** (``select_l2``): Claude pairwise, both orders, every call traced in MLflow, the item
   budget and the per-candidate call ceiling enforced before and during the run.
5. **MLflow + summary.** One eval run ``select-<candidate>-vs-<reference>`` under the
   candidate's training run (tags ``cxv.kind=eval``, ``cxv.sweep``, ``cxv.variant``), metrics
   ``l1.cand.*`` / ``l1.ref.*`` / ``drift.*`` / ``l2.*``, the report JSON and a markdown summary.

Host code only: nothing here imports ``swift`` or ``vllm``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol, cast

import yaml

from cx_voice.common.config import JudgeBackend, JudgeConfig
from cx_voice.common.env import context_tags
from cx_voice.common.judge import CLI_BACKEND, JudgeError, Scorer, make_client
from cx_voice.common.judge_cli import ClaudeCliJudge, JudgeAuthError, JudgeLimitReached
from cx_voice.common.judge_trace import JudgeObserver, MlflowTraceSink, TraceSink
from cx_voice.eval import select_l1, select_l2, select_set
from cx_voice.ops.launcher import capture_job_vars
from cx_voice.ops.queue import CANCELLED, DONE, FAILED
from cx_voice.train.generate import (
    ITEMS_FILE,
    REPLIES_FILE,
    find_adapter,
    infer_argv,
    infer_params,
    prepare_inputs,
    read_replies,
    require_train_done,
)
from cx_voice.train.run import (
    _TERMINAL,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_REFUSED,
    Refused,
    Result,
    RunDeps,
    TrackerLike,
    _load_state,
    job_context_env,
)

TASK: Final = "4.1"
STATE_FILE: Final = "select-gen.json"
DRIFT_METRICS: Final = ("parsed", "schema_valid", "name_match", "exact_match")
Log = Callable[[str], None]


class SelectTracker(TrackerLike, Protocol):
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None: ...
    def log_text(self, run_id: str, text: str, artifact_file: str) -> None: ...


@dataclass(frozen=True)
class SelectOptions:
    candidate: str
    reference: str
    selection: Path
    judge_backend: str | None
    """Required for L2 (``claude_cli`` for selection, owner decision 2026-12-14)."""
    judge: bool = True
    drift_report: Path | None = None
    sweep: str | None = None
    variant: str | None = None
    wait: bool = True
    out_dir: Path | None = None
    """Where the summary markdown is also written (default: the selection's eval-select dir)."""
    notes: tuple[str, ...] = ()


@dataclass
class Side:
    """One model's replies on the selection set."""

    role: str
    run_id: str
    state: dict[str, Any]
    gen_dir: Path
    adapter: Path | None = None
    job_id: str | None = None
    replies: list[str] = field(default_factory=list)

    @property
    def identity(self) -> str:
        """Fixed identity for the call ledger: the pushed adapter ``repo/path@rev``, else the
        local adapter path."""
        ref = self.state.get("adapter_ref")
        repo = self.state.get("model_repo")
        if ref:
            return f"{repo}/{ref}" if repo else str(ref)
        return str(self.adapter or self.run_id)


# --- replies ----------------------------------------------------------------------------------


def sel_dir(runs_dir: Path, manifest: Mapping[str, Any]) -> Path:
    return runs_dir / "eval-select" / f"sel-{str(manifest['sha256'])[:12]}"


def _side(deps: RunDeps, role: str, run_id: str, root: Path) -> Side:
    state = _load_state(deps, run_id)
    return Side(role, run_id, state, root / run_id)


def _gen_state(side: Side) -> dict[str, Any] | None:
    path = side.gen_dir / STATE_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def submit_replies(
    deps: RunDeps, side: Side, selection: Path, manifest: Mapping[str, Any], parent: str, log: Log
) -> None:
    """Submit (once) the ``swift infer`` job for one side; a finished or queued job is reused.
    A failed or cancelled one is resubmitted."""
    prior = _gen_state(side)
    if prior is not None:
        status = deps.queue.status(prior["job_id"]).status
        if status not in (FAILED, CANCELLED):
            side.job_id, side.adapter = prior["job_id"], Path(prior["adapter"])
            log(f"{side.role} {side.run_id}: replies job {side.job_id} ({status}), reused")
            return
        log(f"{side.role} {side.run_id}: earlier job {prior['job_id']} {status}, resubmitting")
    require_train_done(deps, side.state)
    run_dir = deps.settings.cxv_runs_dir / side.run_id
    side.adapter = find_adapter(run_dir, None, deps.settings.cxv_runs_dir)
    doc = prepare_inputs(selection, side.gen_dir)
    if doc["eval_sha256"] != manifest["sha256"]:
        raise Refused("selection file changed while preparing inputs")
    (side.gen_dir / REPLIES_FILE).unlink(missing_ok=True)  # ms-swift appends to result_path
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    ctx = context_tags()
    ctx.setdefault("cxv.task", TASK)
    env = {k: v for k, v in capture_job_vars(_environ()).items() if k != "MLFLOW_RUN_ID"}
    env.update(job_context_env(ctx))
    env["CXV_PARENT_RUN_ID"] = parent
    job = deps.queue.submit(infer_argv(resolved, side.adapter, side.gen_dir), "swift", env)
    side.job_id = job.job_id
    state = {
        "run_id": side.run_id,
        "job_id": job.job_id,
        "adapter": str(side.adapter),
        "selection_sha256": manifest["sha256"],
        "params": infer_params(resolved),
    }
    tmp = side.gen_dir / f"{STATE_FILE}.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(side.gen_dir / STATE_FILE)
    log(f"{side.role} {side.run_id}: submitted swift infer job {job.job_id}")


def _environ() -> Mapping[str, str]:
    return os.environ


def wait_jobs(deps: RunDeps, sides: Sequence[Side], log: Log) -> dict[str, str]:
    """Poll until every side's job is terminal; ``{role: status}``."""
    last: dict[str, str] = {}
    while True:
        statuses = {s.role: deps.queue.status(str(s.job_id)).status for s in sides}
        for role, status in statuses.items():
            if last.get(role) != status:
                log(f"{role}: job {status}")
        last = statuses
        if all(st in _TERMINAL for st in statuses.values()):
            return statuses
        deps.sleep(deps.poll_s)


def load_replies(side: Side) -> list[dict[str, Any]]:
    """Items (id, reference, context) and the side's replies, think prefix stripped."""
    doc = json.loads((side.gen_dir / ITEMS_FILE).read_text())
    items: list[dict[str, Any]] = doc["items"]
    side.replies = read_replies(side.gen_dir / REPLIES_FILE, items)
    return items


# --- drift ------------------------------------------------------------------------------------


def drift_summary(path: Path, candidate_run_dir: Path) -> dict[str, Any]:
    """The candidate's tool-drift deltas vs base from a ``drift.py score`` report."""
    report = json.loads(path.read_text())
    if report.get("baseline") != "base":
        raise Refused(f"{path}: drift baseline is {report.get('baseline')!r}, not 'base'")
    root = candidate_run_dir.resolve()
    for name, model in report.get("models", {}).items():
        adapter = model.get("adapter")
        if name != "base" and adapter and Path(adapter).resolve().is_relative_to(root):
            delta = model.get("delta") or {}
            return {
                "report": str(path),
                "eval_sha256": report.get("eval_sha256"),
                "n_tool": report.get("counts", {}).get("tool"),
                "model": name,
                "adapter": adapter,
                "metrics": {m: delta[m] for m in DRIFT_METRICS if m in delta},
            }
    raise Refused(f"{path} has no model whose adapter is under {root}")


# --- judge ------------------------------------------------------------------------------------


def make_scorer(deps: RunDeps, backend: str, log: Log) -> tuple[Scorer, JudgeConfig]:
    settings = deps.settings
    cfg = JudgeConfig(backend=cast(JudgeBackend, backend), model=settings.cxv_judge_model or "none")
    if backend == CLI_BACKEND:
        scorer = select_l2.make_judge(
            cfg,
            settings.cxv_runs_dir,
            concurrency=settings.cxv_judge_concurrency,
            timeout_s=settings.cxv_claude_timeout_s,
            claude=settings.cxv_claude_bin,
        )
        assert isinstance(scorer, ClaudeCliJudge)
        log(f"select judge: claude_cli {scorer.check_ready().version}, model {cfg.model}")
        return scorer, cfg
    if settings.anthropic_api_key is None:
        raise JudgeAuthError("ANTHROPIC_API_KEY is not set; use --judge-backend claude_cli")
    client = make_client(settings.anthropic_api_key.get_secret_value())
    return select_l2.make_judge(cfg, settings.cxv_runs_dir, client=client), cfg


def pairs_of(items: Sequence[Mapping[str, Any]], cand: Side, ref: Side) -> list[select_l2.Pair]:
    return [
        select_l2.Pair(str(it["id"]), it["context"], c, r)
        for it, c, r in zip(items, cand.replies, ref.replies, strict=True)
    ]


# --- summary ----------------------------------------------------------------------------------


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{100 * float(x):.1f}%"


def summary_md(report: Mapping[str, Any]) -> str:
    c, r = report["candidate"], report["reference"]
    l1c, l1r = report["l1"]["candidate"], report["l1"]["reference"]
    sel = report["selection"]
    lines = [
        f"# Sweep selection: `{c['run_id']}` vs `{r['run_id']}`",
        "",
        f"- Selection set: `{sel['file']}` (sha256 `{sel['sha256'][:16]}`), {sel['n']} prompts "
        f"{sel['per_source']}, from {sel['dataset']} `{sel['source_file']}`.",
        f"- Candidate adapter `{c['identity']}`; reference adapter `{r['identity']}`.",
        "- Reference is a model, not the human reply: L2 reads as a relative human-likeness "
        "preference between the two.",
        "- The selection set comes from `sft/test`, which is also the training val_dataset: "
        "absolute numbers are optimistic; compare candidates on the same set only.",
    ]
    if report.get("sweep") or report.get("variant"):
        lines.append(f"- Sweep `{report.get('sweep')}`, variant `{report.get('variant')}`.")
    lines += ["", "## L1", "", "| | candidate | reference |", "|---|---|---|"]
    lines.append(f"| hard limits pass | {l1c['hard_pass']} | {l1r['hard_pass']} |")
    for name in select_l1.HARD_LIMITS:
        lines.append(f"| {name} | {l1c['hard'][name]['count']} | {l1r['hard'][name]['count']} |")
    for key in ("slop_rate", "markdown_share", "empty_rate", "pii_new_rate"):
        lines.append(f"| {key} | {_pct(l1c['rates'][key])} | {_pct(l1r['rates'][key])} |")
    for key in ("reply_chars_mean", "reply_chars_p90"):
        lines.append(f"| {key} | {l1c['rates'][key]:.0f} | {l1r['rates'][key]:.0f} |")
    lines += ["", "## Tool drift vs base", ""]
    d = report.get("drift")
    if not d:
        lines.append("Not provided (`--drift-report`).")
    else:
        lines.append(f"From `{Path(d['report']).name}` ({d['n_tool']} tool items):")
        lines += ["", "| metric | base | candidate | delta [95% CI] |", "|---|---|---|---|"]
        for m, v in d["metrics"].items():
            lines.append(
                f"| {m} | {_pct(v['a'])} | {_pct(v['b'])} | "
                f"{100 * v['delta']:+.1f} pp [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}] |"
            )
    lines += ["", "## L2 pairwise (candidate vs reference)", ""]
    l2 = report.get("l2")
    if not l2:
        lines.append("Not run (`--no-judge`).")
    else:
        ci = l2["win_rate_ci95"]
        ci_text = f"[{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "n/a"
        u = l2.get("usage") or {}
        lines += [
            f"- Win rate **{_pct(l2['win_rate'])}** {ci_text} over {l2['n_scored']} scored "
            f"prompts (failed as loss {_pct(l2['win_rate_failed_as_loss'])}, as win "
            f"{_pct(l2['win_rate_failed_as_win'])}); sign test p = "
            f"{'n/a' if l2['sign_test_p'] is None else format(l2['sign_test_p'], '.3g')}.",
            f"- W / T / L: {l2['wins']} / {l2['ties']} / {l2['losses']}; ties {l2['tie_kinds']}.",
            f"- Position flip rate {_pct(l2['position_flip_rate'])} (both A {l2['both_a']}, "
            f"both B {l2['both_b']}); longer reply wins {_pct(l2['longer_reply_wins_share'])} "
            "of decisive prompts.",
            f"- Complete: {l2['complete']}; selection eligible: {l2['selection_eligible']}; "
            f"failed prompts {l2['failed_prompts']} {l2['failed_verdicts_by_reason']}.",
            f"- Judge: {report['judge']['backend']} `{report['judge']['model']}`, system sha256 "
            f"`{report['judge']['system_sha256'][:16]}`. Calls this run {u.get('calls')} "
            f"(retries {u.get('retries')}), items judged {u.get('items_judged')}, stored "
            f"{u.get('items_stored')}; candidate total {u.get('calls_total')} of "
            f"{select_l2.CALL_CEILING}.",
            "- Differences under about 7 pp between candidates are within noise at 300 prompts.",
        ]
    if report.get("notes"):
        lines += ["", "## Notes", ""] + [f"- {n}" for n in report["notes"]]
    if report.get("mlflow_run_id"):
        lines += ["", f"MLflow run `{report['mlflow_run_id']}`."]
    return "\n".join(lines) + "\n"


# --- run --------------------------------------------------------------------------------------


def run_select(
    deps: RunDeps,
    opts: SelectOptions,
    log: Log,
    *,
    scorer: Scorer | None = None,
    sink: TraceSink | None = None,
) -> Result:
    try:
        return _run(deps, opts, log, scorer, sink)
    except (Refused, select_set.SelectionError, select_l2.CapExceeded, JudgeAuthError) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except JudgeLimitReached as exc:
        return EXIT_ERROR, {"status": "paused_usage_limit", "reset": exc.reset, "error": str(exc)}
    except JudgeError as exc:
        return EXIT_ERROR, {"status": "error", "error": str(exc)}
    except (OSError, ValueError, KeyError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _run(
    deps: RunDeps, opts: SelectOptions, log: Log, scorer: Scorer | None, sink: TraceSink | None
) -> Result:
    if opts.candidate == opts.reference:
        raise Refused("candidate and reference are the same run")
    if opts.judge and not opts.judge_backend:
        raise Refused("--judge-backend is required for L2 (claude_cli for selection)")
    _, manifest = select_set.load(opts.selection)
    root = sel_dir(deps.settings.cxv_runs_dir, manifest)
    cand = _side(deps, "candidate", opts.candidate, root)
    ref = _side(deps, "reference", opts.reference, root)
    tracker = cast(SelectTracker, deps.tracker)
    tracker.check_server()
    run_path = root / f"select-{cand.run_id}-vs-{ref.run_id}.json"
    prior = json.loads(run_path.read_text()) if run_path.is_file() else {}
    if prior.get("finished"):
        return EXIT_OK, {**prior["result"], "already_finished": True}
    eval_run = prior.get("mlflow_run_id")
    if not eval_run:
        tags = {
            **context_tags(),
            "cxv.kind": "eval",
            "cxv.eval": "select",
            "cxv.train.run_id": cand.run_id,
            "cxv.reference.run_id": ref.run_id,
            "cxv.selection_sha256": str(manifest["sha256"]),
        }
        tags.setdefault("cxv.task", TASK)
        for tag, value in (("cxv.sweep", opts.sweep), ("cxv.variant", opts.variant)):
            if value:
                tags[tag] = value
        tracker.experiment_id()
        eval_run = tracker.create_child_run(
            f"select-{cand.run_id}-vs-{ref.run_id}", str(cand.state["parent_run_id"]), tags
        )
        root.mkdir(parents=True, exist_ok=True)
        run_path.write_text(json.dumps({"mlflow_run_id": eval_run}, indent=2) + "\n")
    for side in (cand, ref):
        submit_replies(deps, side, opts.selection, manifest, eval_run, log)
    if not opts.wait:
        statuses = {s.role: deps.queue.status(str(s.job_id)).status for s in (cand, ref)}
        if any(st != DONE for st in statuses.values()):
            return EXIT_OK, {
                "status": "submitted",
                "jobs": {s.role: s.job_id for s in (cand, ref)},
                "mlflow_run_id": eval_run,
                "hint": "re-run the same command once the jobs are done",
            }
    statuses = wait_jobs(deps, (cand, ref), log)
    if any(st != DONE for st in statuses.values()):
        with suppress(Exception):
            tracker.set_tags(eval_run, {"cxv.failure": f"replies jobs {statuses}"[:500]})
        return EXIT_ERROR, {"status": "jobs_failed", "jobs": statuses, "mlflow_run_id": eval_run}
    items = load_replies(cand)
    if [it["id"] for it in load_replies(ref)] != [it["id"] for it in items]:
        raise Refused("reference replies do not match the selection items")
    l1_cand = select_l1.l1_report(items, cand.replies)
    l1_ref = select_l1.l1_report(items, ref.replies)
    drift = (
        drift_summary(opts.drift_report, deps.settings.cxv_runs_dir / cand.run_id)
        if opts.drift_report
        else None
    )
    l2_report: dict[str, Any] | None = None
    judge_meta: dict[str, Any] = {}
    if opts.judge:
        assert opts.judge_backend is not None
        cfg: JudgeConfig
        if scorer is None:
            scorer, cfg = make_scorer(deps, opts.judge_backend, log)
        else:
            cfg = JudgeConfig(
                backend=cast(JudgeBackend, opts.judge_backend),
                model=deps.settings.cxv_judge_model or "m",
            )
        observer = JudgeObserver(
            model=cfg.model,
            backend=cfg.backend,
            rubric_sha=select_l2.system_sha256(),
            sample=1.0,
            sink=sink or MlflowTraceSink(tracker.experiment_id(), eval_run),
            prefix="l2",
        )
        judging = select_l2.judge_pairs(
            pairs_of(items, cand, ref),
            scorer,
            select_l2.CallLedger(deps.settings.cxv_runs_dir),
            cand.identity,
            observer=observer,
        )
        l2_report = select_l2.l2_report(
            judging.results, seed=f"select:{manifest['sha256']}", usage=judging.usage()
        )
        judge_meta = {
            "backend": cfg.backend,
            "model": cfg.model,
            "system_sha256": select_l2.system_sha256(),
            "traced_calls": observer.calls,
        }
    report: dict[str, Any] = {
        "kind": "sweep_selection",
        "task": TASK,
        "selection": {
            k: manifest[k]
            for k in (
                "file",
                "sha256",
                "n",
                "per_source",
                "dataset",
                "source_file",
                "source_sha256",
                "seed",
            )
        },  # fmt: skip
        "candidate": {
            "run_id": cand.run_id,
            "identity": cand.identity,
            "adapter": str(cand.adapter),
        },
        "reference": {"run_id": ref.run_id, "identity": ref.identity, "adapter": str(ref.adapter)},
        "sweep": opts.sweep,
        "variant": opts.variant,
        "l1": {"candidate": l1_cand, "reference": l1_ref},
        "drift": drift,
        "l2": l2_report,
        "judge": judge_meta,
        "notes": list(opts.notes),
        "mlflow_run_id": eval_run,
    }
    metrics = {
        **select_l1.l1_metrics(l1_cand, "l1.cand."),
        **select_l1.l1_metrics(l1_ref, "l1.ref."),
        **(select_l2.l2_metrics(l2_report) if l2_report else {}),
    }
    if drift:
        for m, v in drift["metrics"].items():
            metrics[f"drift.{m}.delta"] = float(v["delta"])
            metrics[f"drift.{m}.candidate"] = float(v["b"])
    md = summary_md(report)
    params = {
        "selection_file": str(manifest["file"]),
        "selection_sha256": str(manifest["sha256"]),
        "selection_n": str(manifest["n"]),
        "dataset": str(manifest["dataset"]),
        "reference_run": ref.run_id,
        "candidate_adapter": cand.identity,
        "reference_adapter": ref.identity,
    }
    if judge_meta:
        params |= {f"judge_{k}": str(v) for k, v in judge_meta.items() if k != "traced_calls"}
    tracker.log_params(eval_run, params)
    tracker.log_metrics(eval_run, metrics)
    tracker.log_dict(eval_run, report, "select/report.json")
    tracker.log_text(eval_run, md, "select/summary.md")
    out_dir = opts.out_dir or root
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"select-{cand.run_id}-vs-{ref.run_id}.md"
    md_path.write_text(md, encoding="utf-8")
    if l2_report is not None and not l2_report["complete"]:
        tracker.set_tags(eval_run, {"cxv.select.complete": "false"})
        result = {"status": "incomplete", "summary": str(md_path), "mlflow_run_id": eval_run}
        run_path.write_text(json.dumps({"mlflow_run_id": eval_run}, indent=2) + "\n")
        return EXIT_ERROR, result
    tracker.finish_run_if_running(eval_run)
    result = {"status": "finished", "summary": str(md_path), "mlflow_run_id": eval_run}
    run_path.write_text(
        json.dumps({"mlflow_run_id": eval_run, "finished": True, "result": result}, indent=2) + "\n"
    )
    return EXIT_OK, result


__all__ = [
    "SelectOptions",
    "drift_summary",
    "run_select",
    "sel_dir",
    "summary_md",
]

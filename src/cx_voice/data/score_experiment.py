"""Score an explicit list of turns with a chosen batch size and model (task 1.5 follow-up).

For experiment grids (for example: the same 100 turns at batch sizes 1, 5, 20 on two models). It
is not part of ``cxv data build`` and nothing in the build imports it.

    uv run python -m cx_voice.data.score_experiment \\
        --conversations <file.jsonl> --ids <ids.txt> --batch-size 20 --model <model id> \\
        --out <dir> [--config configs/data/phase-minus-1.yaml] [--concurrency 4] \\
        [--baseline <results.json>] [--no-mlflow]

* ``--conversations``: JSONL of :class:`Conversation` (for example a build's cleaned and
  de-macroed stage output). Turn ids are the scorer's own ``custom_id`` values
  (:func:`cx_voice.data.score.custom_id_for`), one per line in ``--ids``; an id that is not an
  eligible turn of the input is an error (nothing is scored).
* ``--model`` and ``--batch-size`` override the config's ``score.judge`` (backend stays
  ``claude_cli``). Both are part of the judge-store digest, so every grid cell has its own store
  under ``<out>/store/`` and cells never mix. Re-running a cell resumes it; a usage limit (or any
  judge error) stops it cleanly with the same exit code as a build (1) and logs a KILLED MLflow
  run with the partial call counters and the verdicts stored so far.
* Output: ``<out>/results-<model>-b<size>.json`` (per-item custom_id, source, score, flags,
  the judge's reasons, batch size, per-item token share, plus the run summary; never turn text)
  and a one-line JSON
  summary on stdout.
* MLflow (unless ``--no-mlflow``): one run in the ``cx-voice`` experiment named
  ``judge-exp-<model>-b<size>-n<N>``, tags ``cxv.kind=experiment`` and
  ``cxv.experiment=judge-batch-model``, ``cxv.git_sha`` / ``cxv.git_dirty``, the scoring prompt
  version (``cxv.prompt.*`` tag and link, as in a build), params, metrics
  (:func:`summary_metrics`) and the results
  as the artifact ``results.json``. ``--baseline`` (a ``results-*.json`` of another cell) adds
  ``vs_baseline.*`` metrics (:func:`compare_to_baseline`).

This runs real ``claude -p`` calls on the subscription: run it yourself, deliberately.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cx_voice.common.config import DataConfig, JudgeConfig, load_data_config
from cx_voice.common.env import load_settings
from cx_voice.common.judge import JudgeError, JudgeItem, JudgeStore, Verdict
from cx_voice.common.judge_cli import CallStats, ClaudeCliJudge, JudgeLimitReached
from cx_voice.common.prompt_registry import JUDGE_TURN_SCORE, PromptDef, prompt_tags, sync_prompts
from cx_voice.common.schemas import Conversation
from cx_voice.common.tracking import Tracker, TrackingError
from cx_voice.data.clean import roles_by_source
from cx_voice.data.cli_ops import config_env
from cx_voice.data.score import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_TURN_CHARS,
    HARD_FLAGS,
    ScoreReport,
    ScoreVerdict,
    _collect_targets,
    build_spec,
    load_rubric,
    rubric_sha,
)
from cx_voice.ops.launcher import git_state

DEFAULT_CONFIG = "configs/data/phase-minus-1.yaml"
EXPERIMENT_TAGS = {"cxv.kind": "experiment", "cxv.experiment": "judge-batch-model"}


def with_judge(cfg: DataConfig, model: str, batch_size: int) -> DataConfig:
    """``cfg`` with a ``claude_cli`` judge on ``model`` and ``batch_size``."""
    judge = JudgeConfig(backend="claude_cli", model=model, batch_size=batch_size)
    return cfg.model_copy(update={"score": cfg.score.model_copy(update={"judge": judge})})


def select_items(
    convs: Sequence[Conversation], cfg: DataConfig, ids: Sequence[str]
) -> list[tuple[JudgeItem, str]]:
    """``(item, source)`` for exactly ``ids``, in order; ``JudgeError`` on unknown or repeats."""
    if len(set(ids)) != len(ids):
        raise JudgeError("duplicate id in --ids")
    targets = _collect_targets(
        list(convs),
        roles_by_source(cfg.sources),
        ScoreReport(),
        max_context_chars=DEFAULT_MAX_CONTEXT_CHARS,
        max_turn_chars=DEFAULT_MAX_TURN_CHARS,
    )
    by_id = {t.item.custom_id: (t.item, convs[t.conv].source) for t in targets}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise JudgeError(f"{len(missing)} id(s) are not eligible turns of the input: {missing[0]}")
    return [by_id[i] for i in ids]


class ExperimentStopped(JudgeError):
    """The judge stopped the cell (usage limit, auth, repeated failures).

    ``verdicts``: what the store holds for the cell's items; ``stats``: the real calls made;
    ``reset``: the limit's reset time when the text had one.
    """

    def __init__(
        self,
        message: str,
        verdicts: dict[str, Verdict],
        stats: CallStats,
        *,
        limit: bool,
        reset: str | None = None,
    ) -> None:
        super().__init__(message)
        self.verdicts, self.stats, self.limit, self.reset = verdicts, stats, limit, reset


def run_experiment(
    items: Sequence[JudgeItem],
    cfg: DataConfig,
    store_dir: Path,
    *,
    concurrency: int,
    timeout_s: float,
    claude: str,
) -> tuple[dict[str, Verdict], CallStats]:
    """Verdicts and the real-call stats of this run; the store is ``store_dir``.

    Raises :class:`ExperimentStopped` (a ``JudgeError``) with the partial verdicts and stats when
    the judge stops.
    """
    spec = build_spec(cfg.score)
    store = JudgeStore(store_dir / f"judge-{spec.digest()}", spec)
    judge = ClaudeCliJudge(
        spec, store=store, concurrency=concurrency, timeout_s=timeout_s, claude=claude
    )
    try:
        verdicts = judge.run(list(items))
    except JudgeError as exc:
        stored = {i.custom_id: v for i in items if (v := store.get(i)) is not None}
        reset = exc.reset if isinstance(exc, JudgeLimitReached) else None
        raise ExperimentStopped(
            str(exc), stored, judge.call_stats(), limit=isinstance(exc, JudgeLimitReached),
            reset=reset,
        ) from exc  # fmt: skip
    return verdicts, judge.call_stats()


# --- results ---------------------------------------------------------------------------------


def keep(row: Mapping[str, Any], min_score: float) -> bool:
    """Would the build keep this turn as an SFT target: scored, no hard flag, ``>= min_score``."""
    return bool(row["scored"]) and not row["hard_flag"] and float(row["score"]) >= min_score


def result_rows(
    verdicts: Mapping[str, Verdict], sources: Mapping[str, str], order: Sequence[str]
) -> list[dict[str, Any]]:
    """One JSON-ready row per id, in ``order`` (no turn text)."""
    rows: list[dict[str, Any]] = []
    for cid in order:
        v = verdicts.get(cid)
        if v is None:
            continue
        sv = ScoreVerdict.model_validate(v.payload) if v.payload is not None else None
        rows.append(
            {
                "custom_id": cid,
                "source": sources.get(cid, "unknown"),
                "scored": sv is not None,
                "score": sv.score if sv else None,
                "flags": list(sv.flags) if sv else [],
                "hard_flag": bool(sv and HARD_FLAGS.intersection(sv.flags)),
                "reasons": sv.reasons if sv else None,
                "reason": v.reason,
                "batch_size": v.batch_size,
                "usage": v.usage.to_json(),
                "thinking_tokens": v.thinking_tokens,
            }
        )
    return rows


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else 0.0


def summary_metrics(
    rows: Sequence[Mapping[str, Any]],
    stats: CallStats,
    *,
    batch_size: int,
    min_score: float,
    wall_seconds: float,
) -> dict[str, float]:
    """MLflow metrics of one cell.

    ``calls``, ``tokens_*`` and latency come from ``stats``: every real call this run made
    (batch, fallback and retry calls, failed ones included), counted once. A cell resumed from
    its store reports only the calls of the resumed part. ``fallback_items``: items of a batch
    that were retried as single calls.
    """
    n = len(rows)
    scored = [r for r in rows if r["scored"]]
    usage, calls = stats.usage, stats.calls
    total = usage.input_tokens + usage.cache_read_tokens + usage.cache_creation_tokens
    total += usage.output_tokens
    by_source: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_source[str(r["source"])].append(keep(r, min_score))
    out: dict[str, float] = {
        "n_items": float(n),
        "n_scored": float(len(scored)),
        "failed_items": float(n - len(scored)),
        "hard_flags": float(sum(bool(r["hard_flag"]) for r in rows)),
        "mean_score": sum(float(r["score"]) for r in scored) / len(scored) if scored else 0.0,
        "pass_rate": sum(keep(r, min_score) for r in rows) / n if n else 0.0,
        "fallback_items": float(stats.fallback_items),
        "fallback_rate": stats.fallback_items / n if n else 0.0,
        "calls": float(calls),
        "tokens_total": float(total),
        "tokens_output": float(usage.output_tokens),
        "tokens_per_item": total / n if n else 0.0,
        "tokens_per_call": total / calls if calls else 0.0,
        "latency_p50_s": _percentile(stats.latencies_s, 0.5),
        "latency_p95_s": _percentile(stats.latencies_s, 0.95),
        "wall_seconds": wall_seconds,
    }
    for source, flags in by_source.items():
        out[f"pass_rate.{source}"] = sum(flags) / len(flags)
    return out


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa of two binary labelings; 1.0 when both are constant and equal."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if math.isclose(pe, 1.0) else (po - pe) / (1 - pe)


def compare_to_baseline(
    rows: Sequence[Mapping[str, Any]], baseline: Sequence[Mapping[str, Any]], min_score: float
) -> dict[str, float]:
    """Agreement of this cell with a baseline cell on the ids both have.

    ``keep_agreement`` and ``kappa`` on the keep/drop decision (an unscored turn is a drop),
    ``score_mad`` the mean absolute score difference where both are scored, and
    ``hard_flag_recall``: of the turns the baseline hard-flagged, the share this cell flagged too
    (NaN-free: 1.0 when the baseline flagged none).
    """
    base = {str(r["custom_id"]): r for r in baseline}
    pairs = [(r, base[str(r["custom_id"])]) for r in rows if str(r["custom_id"]) in base]
    a = [keep(r, min_score) for r, _ in pairs]
    b = [keep(r, min_score) for _, r in pairs]
    both = [(float(r["score"]), float(o["score"])) for r, o in pairs if r["scored"] and o["scored"]]
    flagged = [r for r, o in pairs if o["hard_flag"]]
    return {
        "vs_baseline.n_common": float(len(pairs)),
        "vs_baseline.keep_agreement": sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
        if a
        else 0.0,
        "vs_baseline.kappa": cohen_kappa(a, b) if a else 0.0,
        "vs_baseline.score_mad": sum(abs(x - y) for x, y in both) / len(both) if both else 0.0,
        "vs_baseline.hard_flag_recall": (
            sum(bool(r["hard_flag"]) for r in flagged) / len(flagged) if flagged else 1.0
        ),
    }


def run_name(model: str, batch_size: int, n: int) -> str:
    return f"judge-exp-{model}-b{batch_size}-n{n}"


def log_experiment(
    tracker: Tracker,
    *,
    model: str,
    batch_size: int,
    concurrency: int,
    rubric: str,
    digest: str,
    rows: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, float],
    git: tuple[str, bool] | None = None,
    stop_reason: str = "completed",
    reset: str | None = None,
) -> str:
    """One run in the tracker's experiment; returns its id. Params carry no secrets.

    FINISHED for ``stop_reason="completed"``, else KILLED (a usage limit or judge error: the rows
    and metrics are the partial ones). ``git`` adds ``cxv.git_sha`` / ``cxv.git_dirty`` and the
    scoring-prompt link, as a build does.
    """
    n = len(rows)
    tags = {**EXPERIMENT_TAGS, "cxv.stop_reason": stop_reason}
    if reset:
        tags["cxv.limit_reset"] = reset[:100]
    if git is not None:
        tags.update({"cxv.git_sha": git[0], "cxv.git_dirty": str(git[1]).lower()})
    run_id = tracker.create_child_run(run_name(model, batch_size, n), tags=tags)
    try:
        if git is not None:
            _link_prompt(tracker, run_id, git)
        tracker.log_params(
            run_id,
            {
                "model": model,
                "batch_size": str(batch_size),
                "concurrency": str(concurrency),
                "rubric_sha": rubric,
                "judge_digest": digest,
                "n": str(n),
                "seed": digest,  # the batch grouping seed is the spec digest
            },
        )
        tracker.log_metrics(run_id, {k: v for k, v in metrics.items() if not math.isnan(v)})
        tracker.log_dict(run_id, {"items": list(rows)}, "results.json")
    except BaseException:
        tracker.finish_run(run_id, ok=False)
        raise
    tracker.end_run(run_id, "FINISHED" if stop_reason == "completed" else "KILLED")
    return run_id


def _link_prompt(tracker: Tracker, run_id: str, git: tuple[str, bool]) -> None:
    """Tag the run with the scoring-prompt version and link it; never fails the run."""
    try:
        synced = sync_prompts(
            tracker, git, [PromptDef(JUDGE_TURN_SCORE, load_rubric())],
            create=not git[1], move_alias=False,
        )  # fmt: skip
        tracker.set_tags(run_id, prompt_tags(synced))
        for p in synced.values():
            if p.version is not None:
                tracker.link_prompt_to_run(run_id, p.name, p.version)
    except TrackingError as exc:
        print(f"score_experiment: prompt link skipped ({type(exc).__name__})", file=sys.stderr)


# --- command line ----------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="score_experiment", description=__doc__.split("\n")[0])
    p.add_argument("--conversations", type=Path, required=True)
    p.add_argument(
        "--ids", type=Path, required=True, help="file with one scorer custom_id per line"
    )
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path(DEFAULT_CONFIG))
    p.add_argument("--concurrency", type=int, default=None)
    p.add_argument("--baseline", type=Path, default=None, help="results-*.json of another cell")
    p.add_argument("--no-mlflow", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 1 <= args.batch_size <= 50:
        print("--batch-size must be 1..50", file=sys.stderr)
        return 3
    settings = load_settings()
    cfg = with_judge(
        load_data_config(args.config, env=config_env(settings)), args.model, args.batch_size
    )
    convs = [
        Conversation.model_validate_json(ln)
        for ln in args.conversations.read_text("utf-8").splitlines()
        if ln
    ]
    ids = [ln.strip() for ln in args.ids.read_text("utf-8").splitlines() if ln.strip()]
    concurrency = args.concurrency or settings.cxv_judge_concurrency
    started = time.monotonic()
    try:
        picked = select_items(convs, cfg, ids)
        args.out.mkdir(parents=True, exist_ok=True)
        verdicts, stats = run_experiment(
            [i for i, _ in picked],
            cfg,
            args.out / "store",
            concurrency=concurrency,
            timeout_s=settings.cxv_claude_timeout_s,
            claude=settings.cxv_claude_bin,
        )
    except ExperimentStopped as exc:
        print(f"score_experiment: {exc}", file=sys.stderr)
        if not args.no_mlflow:
            _log_stopped(args, cfg, settings, picked, exc, concurrency, time.monotonic() - started)
        return 1
    except JudgeError as exc:
        print(f"score_experiment: {exc}", file=sys.stderr)
        return 1
    rows = result_rows(verdicts, {i.custom_id: s for i, s in picked}, ids)
    metrics = summary_metrics(
        rows,
        stats,
        batch_size=args.batch_size,
        min_score=cfg.score.min_score,
        wall_seconds=time.monotonic() - started,
    )
    if args.baseline is not None:
        base = json.loads(args.baseline.read_text("utf-8"))["items"]
        metrics.update(compare_to_baseline(rows, base, cfg.score.min_score))
    safe = "".join(c if c.isalnum() or c in "-." else "_" for c in args.model)
    path = args.out / f"results-{safe}-b{args.batch_size}.json"
    path.write_text(json.dumps({"items": rows, "metrics": metrics}, sort_keys=True), "utf-8")
    spec = build_spec(cfg.score)
    if not args.no_mlflow:
        tracker = Tracker(settings)
        tracker.check_server()
        log_experiment(
            tracker,
            model=args.model,
            batch_size=args.batch_size,
            concurrency=concurrency,
            rubric=rubric_sha(),
            digest=spec.digest(),
            rows=rows,
            metrics=metrics,
            git=git_state(Path(__file__).resolve().parents[3]),
        )
    print(json.dumps(metrics, sort_keys=True))
    return 0


def _log_stopped(
    args: argparse.Namespace,
    cfg: DataConfig,
    settings: Any,
    picked: Sequence[tuple[JudgeItem, str]],
    exc: ExperimentStopped,
    concurrency: int,
    wall_seconds: float,
) -> None:
    """KILLED run with the partial verdicts and call counters. Never raises."""
    rows = result_rows(
        exc.verdicts, {i.custom_id: s for i, s in picked}, [i.custom_id for i, _ in picked]
    )
    metrics = summary_metrics(
        rows, exc.stats, batch_size=args.batch_size, min_score=cfg.score.min_score,
        wall_seconds=wall_seconds,
    )  # fmt: skip
    metrics["n_planned"] = float(len(picked))
    try:
        tracker = Tracker(settings)
        tracker.check_server()
        log_experiment(
            tracker, model=args.model, batch_size=args.batch_size, concurrency=concurrency,
            rubric=rubric_sha(), digest=build_spec(cfg.score).digest(), rows=rows,
            metrics=metrics, git=git_state(Path(__file__).resolve().parents[3]),
            stop_reason="usage_limit" if exc.limit else "error", reset=exc.reset,
        )  # fmt: skip
    except Exception as err:  # the experiment's own failure stays the exit code
        print(f"score_experiment: MLflow run not logged ({type(err).__name__})", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())

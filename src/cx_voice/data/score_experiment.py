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
  under ``<out>/store/`` and cells never mix. Re-running a cell resumes it; a usage limit stops it
  cleanly with the same exit code as a build (1) and logs no MLflow run.
* Output: ``<out>/results-<model>-b<size>.json`` (per-item custom_id, source, score, flags,
  reasons, batch size, token usage, plus the run summary; never turn text) and a one-line JSON
  summary on stdout.
* MLflow (unless ``--no-mlflow``): one run in the ``cx-voice`` experiment named
  ``judge-exp-<model>-b<size>-n<N>``, tags ``cxv.kind=experiment`` and
  ``cxv.experiment=judge-batch-model``, params, metrics (:func:`summary_metrics`) and the results
  as the artifact ``results.json``. ``--baseline`` (a ``results-*.json`` of another cell) adds
  ``vs_baseline.*`` metrics (:func:`compare_to_baseline`).

This runs real ``claude -p`` calls on the subscription: run it yourself, deliberately.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cx_voice.common.config import DataConfig, JudgeConfig, load_data_config
from cx_voice.common.env import load_settings
from cx_voice.common.judge import JudgeError, JudgeItem, JudgeStore, Verdict, cli_usage
from cx_voice.common.judge_cli import ClaudeCliJudge
from cx_voice.common.schemas import Conversation
from cx_voice.common.tracking import Tracker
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
    rubric_sha,
)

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


class CallTimer:
    """``CallObserver`` that keeps start/end times per call (one call can serve many items)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: dict[int, float] = {}  # start_ns -> latency seconds

    def record(
        self,
        item: JudgeItem,
        verdict: Verdict,
        *,
        start_ns: int,
        end_ns: int | None = None,
        attempts: int = 1,
        timed: bool = True,
    ) -> None:
        end = end_ns if end_ns is not None else time.time_ns()
        with self._lock:
            self.calls[start_ns] = max(self.calls.get(start_ns, 0.0), (end - start_ns) / 1e9)


def run_experiment(
    items: Sequence[JudgeItem],
    cfg: DataConfig,
    store_dir: Path,
    *,
    concurrency: int,
    timeout_s: float,
    claude: str,
    timer: CallTimer | None = None,
) -> dict[str, Verdict]:
    """Score ``items`` with the judge ``cfg.score`` describes; the store is ``store_dir``."""
    spec = build_spec(cfg.score)
    store = JudgeStore(store_dir / f"judge-{spec.digest()}", spec)
    judge = ClaudeCliJudge(
        spec, store=store, concurrency=concurrency, timeout_s=timeout_s, claude=claude
    )
    judge.observer = timer
    return judge.run(list(items))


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
    verdicts: Mapping[str, Verdict],
    *,
    batch_size: int,
    min_score: float,
    call_latencies_s: Sequence[float],
    wall_seconds: float,
) -> dict[str, float]:
    """MLflow metrics of one cell.

    ``fallback_items``: verdicts from a single-item call in a batched run (a failed or partial
    batch; the last short group of a run also counts, at most one item per worker-free group).
    ``tokens_per_call`` is over real calls (a batch is one call).
    """
    n = len(rows)
    scored = [r for r in rows if r["scored"]]
    usage, calls, _ = cli_usage(verdicts.values())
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
        "fallback_items": float(sum(r["batch_size"] == 1 for r in rows) if batch_size > 1 else 0),
        "calls": float(calls),
        "tokens_total": float(total),
        "tokens_output": float(usage.output_tokens),
        "tokens_per_item": total / n if n else 0.0,
        "tokens_per_call": total / calls if calls else 0.0,
        "latency_p50_s": _percentile(call_latencies_s, 0.5),
        "latency_p95_s": _percentile(call_latencies_s, 0.95),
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
) -> str:
    """One FINISHED run in the tracker's experiment; returns its id. Params carry no secrets."""
    n = len(rows)
    run_id = tracker.create_child_run(run_name(model, batch_size, n), tags=EXPERIMENT_TAGS)
    try:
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
    tracker.finish_run(run_id)
    return run_id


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
    timer, started = CallTimer(), time.monotonic()
    try:
        picked = select_items(convs, cfg, ids)
        args.out.mkdir(parents=True, exist_ok=True)
        verdicts = run_experiment(
            [i for i, _ in picked],
            cfg,
            args.out / "store",
            concurrency=concurrency,
            timeout_s=settings.cxv_claude_timeout_s,
            claude=settings.cxv_claude_bin,
            timer=timer,
        )
    except JudgeError as exc:
        print(f"score_experiment: {exc}", file=sys.stderr)
        return 1
    rows = result_rows(verdicts, {i.custom_id: s for i, s in picked}, ids)
    metrics = summary_metrics(
        rows,
        verdicts,
        batch_size=args.batch_size,
        min_score=cfg.score.min_score,
        call_latencies_s=list(timer.calls.values()),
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
        )
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

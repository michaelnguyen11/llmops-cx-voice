"""`cxv` command line (docs/specs/specification.md section 1).

Exit codes: 0 success, 1 error, 2 gate failed, 3 refused (precondition not met).
Every command prints one JSON object to stdout. Commands whose task has not landed are stubs:
they print a JSON result naming the task and exit 1.
Training, export and serving are ms-swift commands in the swift image; this CLI never imports them.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from cx_voice import __version__
from cx_voice.common.config import load_serve_config
from cx_voice.common.env import Settings, SettingsError, load_settings
from cx_voice.ops.jobtrack import nvidia_smi_gpu_mem_gb, nvidia_smi_util
from cx_voice.ops.launcher import capture_job_vars
from cx_voice.ops.queue import Job, JobQueue, QueueLockTimeout, WorkerBusy, WorkerDeps
from cx_voice.ops.serve import ComposeServe

EXIT_OK, EXIT_ERROR, EXIT_GATE_FAILED, EXIT_REFUSED = 0, 1, 2, 3
DEFAULT_BASE_NAME = "qwen35-4b"  # registered model cx-voice-<base>; override with CXV_BASE_NAME


class JudgeBackendChoice(StrEnum):
    claude_cli = "claude_cli"
    anthropic = "anthropic"


app = typer.Typer(
    help="CX Voice: data, gates, lineage and GPU ops around ms-swift", no_args_is_help=True
)
data_app = typer.Typer(help="Dataset pipeline (M1)", no_args_is_help=True)
freeze_app = typer.Typer(help="Grounded eval freeze index (G.11)", no_args_is_help=True)
data_app.add_typer(freeze_app, name="freeze")
train_app = typer.Typer(help="ms-swift training runs with lineage (M2, M3)", no_args_is_help=True)
eval_app = typer.Typer(help="L1 checks, L2 judge, calibration (M4)", no_args_is_help=True)
gate_app = typer.Typer(help="Promotion gate (M4)", no_args_is_help=True)
serve_app = typer.Typer(help="Serving stages on cx-voice-serve (M5)", no_args_is_help=True)
feedback_app = typer.Typer(help="UAT feedback (M6)", no_args_is_help=True)
queue_app = typer.Typer(help="One-GPU job queue (ADR-011)", no_args_is_help=True)
prompts_app = typer.Typer(help="Prompt Registry mirror in MLflow", no_args_is_help=True)

for sub, name in (
    (data_app, "data"),
    (train_app, "train"),
    (eval_app, "eval"),
    (gate_app, "gate"),
    (serve_app, "serve"),
    (feedback_app, "feedback"),
    (queue_app, "queue"),
    (prompts_app, "prompts"),
):
    app.add_typer(sub, name=name)


class Image(StrEnum):
    swift = "swift"
    eval = "eval"


class Stage(StrEnum):
    uat = "uat"
    champion = "champion"


def _todo(command: str, task: str) -> NoReturn:
    typer.echo(json.dumps({"command": command, "status": "not_implemented", "task": task}))
    raise typer.Exit(EXIT_ERROR)


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[bool, typer.Option("--version", help="Print the version and exit")] = False,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit(EXIT_OK)


@data_app.command("build")
def data_build(
    config: Annotated[Path, typer.Option(help="configs/data/*.yaml")],
    eval_version: Annotated[int, typer.Option(help="Eval set version E (tag eval-vE)")] = 1,
    version: Annotated[
        str | None,
        typer.Option(help="Dataset tag vN or vN<letter>, e.g. v3b (default: next free vN)"),
    ] = None,
    no_score: Annotated[
        bool, typer.Option("--no-score", help="Build WITHOUT quality scores (scored=false)")
    ] = False,
    no_publish: Annotated[
        bool, typer.Option("--no-publish", help="Write files locally; no Hub or MLflow")
    ] = False,
    limit: Annotated[int | None, typer.Option(help="Rows per source (needs --no-publish)")] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Local output directory")] = None,
    freeze_unscored_eval: Annotated[
        bool,
        typer.Option(
            "--freeze-unscored-eval", help="Let an unscored build freeze a new eval-vE tag"
        ),
    ] = False,
    judge_backend: Annotated[
        JudgeBackendChoice | None,
        typer.Option(help="Override score.judge.backend (claude_cli = Claude subscription)"),
    ] = None,
    score_limit: Annotated[
        int | None,
        typer.Option(help="Pilot: score only the first N eligible turns (needs --no-publish)"),
    ] = None,
    label_limit: Annotated[
        int | None,
        typer.Option(help="Grounded pilot: label the first N turns of a stratified sample"),
    ] = None,
    label_all: Annotated[
        bool, typer.Option(help="Grounded: label every train turn (full run; owner approval)")
    ] = False,
    no_label: Annotated[bool, typer.Option(help="Grounded: retrieve only, skip labelling")] = False,
    judge_concurrency: Annotated[
        int | None, typer.Option(help="Parallel claude calls (default CXV_JUDGE_CONCURRENCY or 4)")
    ] = None,
    redact_workers: Annotated[
        int | None,
        typer.Option(
            help="Redaction processes (default CXV_REDACT_WORKERS or min(8, cpus - 2); 1 = serial)"
        ),
    ] = None,
    no_stage_cache: Annotated[
        bool, typer.Option(help="Recompute every stage instead of reusing <build dir>/.stages")
    ] = False,
    label_splits: Annotated[
        str,
        typer.Option(help="Grounded: splits to label, comma-separated of train,test,eval"),
    ] = "train",
    label_cache_only: Annotated[
        bool,
        typer.Option(
            help="Grounded: read labels from the label store only and fail on a miss; "
            "needs --no-score (the score stage would call claude)"
        ),
    ] = False,
    stored_only: Annotated[
        bool,
        typer.Option(
            "--stored-only",
            help="Score from verdicts already in the judge store only (no claude, no API call); "
            "unscored turns stay unscored and the build is PARTIAL (publishable without eval)",
        ),
    ] = False,
    replace_provisional_eval: Annotated[
        bool,
        typer.Option(
            "--replace-provisional-eval",
            help="Grounded: a scored build replaces the provisional freeze of this E",
        ),
    ] = False,
    allow_provisional: Annotated[
        bool,
        typer.Option(
            "--allow-provisional",
            help="Grounded publish: accept a provisional grounded eval (no eval tag is created)",
        ),
    ] = False,
    card_note: Annotated[
        list[str] | None,
        typer.Option(
            "--card-note",
            help="Line under the dataset card's banner (repeatable; no other effect)",
        ),
    ] = None,
    force_mem: Annotated[bool, FORCE_MEM] = False,
) -> None:
    """Load, clean, redact, de-macro, score, format, split, publish (Hub tag vN)."""
    from cx_voice.data import cli_ops
    from cx_voice.ops.hostmem import BUDGET_DATA_BUILD_GB

    settings = _settings()
    _mem_gate(settings, "data build", BUDGET_DATA_BUILD_GB, force_mem)
    opts = cli_ops.BuildOptions(
        config,
        eval_version,
        version,
        no_score,
        no_publish,
        limit,
        out_dir,
        freeze_unscored_eval,
        judge_backend.value if judge_backend else None,
        score_limit,
        label_limit,
        label_all,
        no_label,
        judge_concurrency,
        redact_workers,
        no_stage_cache,
        tuple(s.strip() for s in label_splits.split(",") if s.strip()),
        label_cache_only,
        stored_only,
        replace_provisional_eval=replace_provisional_eval,
        allow_provisional=allow_provisional,
        card_notes=tuple(card_note or ()),
    )
    code, payload = cli_ops.run_build(settings, opts, _err)
    _emit(payload, code)


def _err(message: str) -> None:
    typer.echo(message, err=True)


FORCE_MEM = typer.Option(
    "--force-mem", help="Start even if a running queue job would be pushed under the memory floor"
)


def _mem_gate(settings: Settings, name: str, budget_gb: float, force: bool) -> None:
    """Host-memory preflight of a host-heavy command (R.11); exit 3 when it would starve a job."""
    from cx_voice.ops import hostmem

    try:
        hostmem.preflight(
            name, budget_gb, settings, force=force, queue_root=settings.cxv_cache_dir, log=_err
        )
    except hostmem.HostMemRefused as exc:
        _emit({"status": "refused", "error": str(exc)}, EXIT_REFUSED)


@data_app.command("approve")
def data_approve(
    version: Annotated[str, typer.Argument(help="Dataset tag, e.g. v1")],
    allow_unscored: Annotated[
        bool, typer.Option("--allow-unscored", help="Approve a build that has no scores")
    ] = False,
    config: Annotated[Path | None, typer.Option(help="Data config naming the repo")] = None,
) -> None:
    """Mark a dataset version approved after sample review."""
    from cx_voice.data import cli_ops

    code, payload = cli_ops.run_approve(
        _settings(), version, allow_unscored, config=config or cli_ops.DEFAULT_CONFIG
    )
    _emit(payload, code)


@freeze_app.command("list")
def freeze_list() -> None:
    """Show the grounded eval freeze index ($CXV_RUNS_DIR/freeze/)."""
    from cx_voice.common.env import resolve_runs_dir
    from cx_voice.data import freeze_ops

    code, payload = freeze_ops.run_list(resolve_runs_dir())
    _emit(payload, code)


@freeze_app.command("register")
def freeze_register(
    eval_file: Annotated[Path, typer.Option("--eval", help="grounded/eval/eval-grounded-vE.jsonl")],
    mlflow_run: Annotated[str, typer.Option("--mlflow-run", help="MLflow run of the build")],
) -> None:
    """Register an eval frozen before the index existed, as provisional (migration)."""
    from cx_voice.data import freeze_ops

    code, payload = freeze_ops.run_register(_settings(), eval_file, mlflow_run)
    _emit(payload, code)


@freeze_app.command("mark-published")
def freeze_mark_published(
    version: Annotated[str, typer.Argument(help="Dataset tag, e.g. v2")],
    config: Annotated[Path | None, typer.Option(help="Data config naming the repo")] = None,
) -> None:
    """Record a publish whose index write failed (reads the Hub manifest and tags of vN)."""
    from cx_voice.data import cli_ops, freeze_ops

    code, payload = freeze_ops.run_mark_published(
        _settings(), version, config or cli_ops.DEFAULT_CONFIG
    )
    _emit(payload, code)


@train_app.command("run")
def train_run(
    swift_yaml: Annotated[Path, typer.Argument(help="configs/swift/*.yaml")],
    data: Annotated[str, typer.Option(help="Approved dataset tag vN")],
    adapter: Annotated[
        str | None, typer.Option(help="Adapter to start from: <path in model repo>[@<revision>]")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option(help="Download inputs, write resolved.yaml; no MLflow run, no job")
    ] = False,
    max_steps: Annotated[
        int | None, typer.Option(min=1, help="Inject max_steps (smoke or pilot run)")
    ] = None,
    push: Annotated[
        bool, typer.Option("--push/--no-push", help="Push the adapter to the model repo")
    ] = True,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Wait for the job")] = True,
    allow_unapproved_dataset: Annotated[
        bool,
        typer.Option(
            "--allow-unapproved-dataset",
            help="Experiment only: train on vN without approval; runs are tagged "
            "cxv.experiment_only=true and can never be promoted",
        ),
    ] = False,
    session: Annotated[
        str | None, typer.Option(help="Tag cxv.session (default: env CXV_SESSION)")
    ] = None,
    task: Annotated[
        str | None,
        typer.Option(help="Tag cxv.task (default: env CXV_TASK, else 2.3 for sft, 3.1 for rlhf)"),
    ] = None,
    pr: Annotated[str | None, typer.Option(help="Tag cxv.pr (default: env CXV_PR)")] = None,
    val_subset: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Evaluate during training on N seeded rows of the SFT val/test file "
            "(monitoring only, never for checkpoint selection) instead of the whole file",
        ),
    ] = None,
    max_seconds: Annotated[
        float | None,
        typer.Option(
            min=1,
            help="Hard stop: the queue worker stops the job after this many seconds of run time "
            "(job FAILED, timed_out; checkpoints already saved stay in the run dir)",
        ),
    ] = None,
    set_: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help="Override a swift YAML key for this run, key=value (repeatable). The key must "
            "be in the YAML and keep its type; tagged cxv.hp.<key>, recorded in lineage.json",
        ),
    ] = None,
    sweep: Annotated[str | None, typer.Option(help="Tag cxv.sweep on both runs")] = None,
    sweep_arm: Annotated[
        str | None, typer.Option("--sweep-arm", help="Tag cxv.sweep_arm on both runs")
    ] = None,
    no_base: Annotated[
        bool,
        typer.Option(
            "--no-base",
            help="Plain OPSD only: train on opsd/voice.jsonl alone, leave out opsd/base.jsonl "
            "(tagged cxv.opsd_base=off); refused for SFT and grounded runs",
        ),
    ] = False,
) -> None:
    """Inject run keys, open the MLflow parent run, queue `swift sft|rlhf`, push the adapter.

    A queue worker (the cxv-queue user service or `cxv queue worker`) must be running, or the job
    stays queued. Ctrl-C while waiting leaves the job alone; resume with `cxv train finish`.
    """
    from cx_voice.train import run as train

    opts = train.RunOptions(
        swift_yaml, data, adapter, dry_run, max_steps, push, wait,
        allow_unapproved_dataset, session, task, pr, val_subset, max_seconds,
        tuple(set_ or ()), sweep, sweep_arm, no_base,
    )  # fmt: skip
    code, payload = train.run_train(_train_deps(_settings()), opts, _err)
    _emit(payload, code)


@train_app.command("finish")
def train_finish(
    run_id: Annotated[str, typer.Argument(help="Train run id, e.g. sft-2026...")],
    checkpoint: Annotated[
        str | None,
        typer.Option(
            help="Keep this saved checkpoint (checkpoint-<N>) instead of the one with the lowest "
            "validation loss; on a finished run it replaces the pushed adapter"
        ),
    ] = None,
) -> None:
    """Close a train run: log metrics, push the adapter, end the MLflow parent run (idempotent)."""
    from cx_voice.train import run as train

    code, payload = train.finish_train(_train_deps(_settings()), run_id, _err, checkpoint)
    _emit(payload, code)


@train_app.command("generate")
def train_generate(
    run_id: Annotated[str, typer.Argument(help="Finished train run id (SFT or OPSD)")],
    adapter: Annotated[
        Path | None,
        typer.Option(
            help="Local adapter dir under $CXV_RUNS_DIR (default: the run's final checkpoint); "
            "another checkpoint is its own generation (gen-<run_id>@<dir name>)"
        ),
    ] = None,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Wait for the job")] = True,
    score_only: Annotated[
        bool,
        typer.Option("--score-only", help="Log the replies of an earlier --no-wait generation"),
    ] = False,
    allow_eval_mismatch: Annotated[
        bool,
        typer.Option(
            "--allow-eval-mismatch",
            help="OPSD run: generate even when its eval file differs from the one the start "
            "adapter's SFT run used (tagged cxv.eval_match=different)",
        ),
    ] = False,
    safety: Annotated[
        bool,
        typer.Option(
            "--safety",
            help="Generate on safety/prompts.jsonl of the run's dataset (hard-limit prompts of "
            "the gate) with the final adapter, into <run_dir>/safety/",
        ),
    ] = False,
    session: Annotated[
        str | None, typer.Option(help="Tag cxv.session (default: env CXV_SESSION)")
    ] = None,
    task: Annotated[
        str | None, typer.Option(help="Tag cxv.task (default: env CXV_TASK, else 2.2)")
    ] = None,
    pr: Annotated[str | None, typer.Option(help="Tag cxv.pr (default: env CXV_PR)")] = None,
) -> None:
    """Generate replies for the run's whole val file (queued `swift infer`), log them to MLflow.

    One eval run `gen-<run_id>` (`@<checkpoint>` for a non-final checkpoint) under the training
    run, one trace per reply, a replies artifact and metrics. An OPSD run generates on the voice
    test file of its dataset revision. A queue worker must be running. Ctrl-C leaves the job
    alone; resume with `--score-only` (and the same `--adapter` or `--safety`).
    """
    from cx_voice.train import generate as gen

    opts = gen.GenOptions(
        run_id, adapter, wait, score_only, allow_eval_mismatch, session, task, pr, safety
    )
    code, payload = gen.generate(_train_deps(_settings()), opts, _err)
    _emit(payload, code)


def _train_deps(settings: Settings) -> Any:
    from cx_voice.common.hub import HubClient
    from cx_voice.common.tracking import Tracker
    from cx_voice.data import cli_ops
    from cx_voice.train.run import RunDeps

    repo = Path(__file__).resolve().parents[2]
    return RunDeps(
        settings=settings,
        hub=HubClient(settings.hf_token.get_secret_value()),
        tracker=Tracker(settings),
        queue=_queue(settings),
        repo=repo,
        data_config=cli_ops.DEFAULT_CONFIG,
        grounded_data_config=repo / "configs" / "data" / "b2b-grounded.yaml",
        base_name=os.environ.get("CXV_BASE_NAME", DEFAULT_BASE_NAME),
    )


class ReplyViewChoice(StrEnum):
    raw = "raw"
    filtered = "filtered"


@eval_app.command("l2")
def eval_l2(
    candidate: Annotated[
        str,
        typer.Option(
            help="Candidate train run id, or `base` for the stock baseline report (with "
            "--base-of and no --baseline)"
        ),
    ],
    eval_file: Annotated[
        Path, typer.Option("--eval", help="The eval of record (eval-vE.jsonl); sha256 recorded")
    ],
    baseline: Annotated[
        str | None,
        typer.Option(
            help="Baseline train run id, or `base` for the candidate's stock base model (no "
            "adapter). Omit only with --candidate base"
        ),
    ] = None,
    base_of: Annotated[
        str | None,
        typer.Option(help="--candidate base: the train run whose base model and revision to judge"),
    ] = None,
    judge: Annotated[
        bool, typer.Option("--judge/--no-judge", help="Run the judge (else replies only)")
    ] = True,
    max_calls: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Hard cap on real judge calls of this run; required for any judge call "
            "(refused, exit 3, without it; the call estimate is printed first)",
        ),
    ] = None,
    extra_calls: Annotated[
        int,
        typer.Option(
            min=0,
            help="Owner-approved judge calls over each judged side's ledger ceiling, this run "
            "only (at most one side ceiling, else exit 3); --max-calls still caps the run",
        ),
    ] = 0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Sample and call estimate only: no jobs, no calls")
    ] = False,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Wait for the infer jobs")] = True,
    seed: Annotated[int, typer.Option(help="Sample seed")] = 42,
    n: Annotated[int, typer.Option("--n", min=1, help="Prompts in the sample")] = 320,
    eval_sha256: Annotated[
        str | None, typer.Option(help="Refuse unless the eval file has this sha256 (pin)")
    ] = None,
    stock_superiority: Annotated[
        bool,
        typer.Option(
            "--stock-superiority/--no-stock-superiority",
            help="Vs the stock model, HL must also be significantly better (owner Q4 default)",
        ),
    ] = True,
    drop_rule_vs_stock: Annotated[
        bool,
        typer.Option(
            "--drop-rule-vs-stock/--no-drop-rule-vs-stock",
            help="Apply the correctness / policy drop rules vs the stock model too (owner Q5 "
            "default); off: report only",
        ),
    ] = True,
    reply_view: Annotated[
        ReplyViewChoice,
        typer.Option(help="Judge the raw replies (default, owner Q6) or the output-filtered view"),
    ] = ReplyViewChoice.raw,
    temperature: Annotated[
        float, typer.Option(help="Decoding temperature of both sides (0 = greedy, the default)")
    ] = 0.0,
    top_p: Annotated[float | None, typer.Option(help="top_p (needs --temperature > 0)")] = None,
    engine_seed: Annotated[
        int | None, typer.Option(help="vLLM engine seed (required with --temperature > 0)")
    ] = None,
    force_mem: Annotated[bool, FORCE_MEM] = False,
) -> None:
    """Gate L2 judge: candidate and baseline each vs the gold reply on a seeded eval sample.

    Human-likeness (pairwise, both orders) and correctness / policy (1-5) per reply, a joint
    paired bootstrap of baseline - candidate, and the decision per check. Replies come from one
    queued greedy `swift infer` per model (never regenerated). The judge is `l2.judge` of
    configs/gates/thresholds.yaml (Claude CLI, no API key). Verdicts live only under
    `$CXV_RUNS_DIR/eval-gate/`; every call is traced. Exit 0 passed / finished / submitted,
    1 incomplete, paused by a usage limit (re-run to resume) or error, 2 a gate check failed
    (incl. insufficient_pairs), 3 refused.
    """
    from cx_voice.eval import gate_l2
    from cx_voice.ops.hostmem import BUDGET_EVAL_SELECT_GB

    _mem_gate(_settings(), "eval l2", BUDGET_EVAL_SELECT_GB, force_mem)
    opts = gate_l2.GateL2Options(
        candidate=candidate,
        baseline=baseline,
        eval_file=eval_file,
        judge=judge,
        max_calls=max_calls,
        extra_calls=extra_calls,
        dry_run=dry_run,
        wait=wait,
        seed=seed,
        n=n,
        base_of=base_of,
        eval_sha256=eval_sha256,
        stock_superiority=stock_superiority,
        drop_rule_vs_stock=drop_rule_vs_stock,
        reply_view="filtered" if reply_view == ReplyViewChoice.filtered else "raw",
        decoding=_decoding(temperature, top_p, engine_seed),
    )
    code, payload = gate_l2.run_gate_l2(_train_deps(_settings()), opts, _err)
    _emit(payload, code)


def _decoding(temperature: float, top_p: float | None, seed: int | None) -> Any:
    from cx_voice.eval.decoding import Decoding

    try:
        return Decoding(temperature, top_p, seed)
    except ValueError as exc:
        _emit({"status": "refused", "error": str(exc)}, 3)


@eval_app.command("select")
def eval_select(
    candidate: Annotated[str, typer.Option(help="Candidate train run id")],
    reference: Annotated[
        str,
        typer.Option(
            help="Reference train run id (e.g. pilot A), `base` for the candidate's base model "
            "with no adapter, or `human` for the gold human replies of the same rows"
        ),
    ],
    selection: Annotated[
        Path, typer.Option(help="Selection set JSONL from `python -m cx_voice.eval.select_set`")
    ],
    judge_backend: Annotated[
        JudgeBackendChoice | None,
        typer.Option(help="Required with --judge: claude_cli for selection"),
    ] = None,
    judge: Annotated[bool, typer.Option("--judge/--no-judge", help="Run the L2 judge")] = True,
    drift_report: Annotated[
        Path | None, typer.Option(help="drift.py score report (baseline base) with the candidate")
    ] = None,
    sweep: Annotated[str | None, typer.Option(help="Tag cxv.sweep")] = None,
    variant: Annotated[str | None, typer.Option(help="Tag cxv.variant")] = None,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Wait for the infer jobs")] = True,
    out_dir: Annotated[Path | None, typer.Option(help="Also write the summary here")] = None,
    note: Annotated[list[str] | None, typer.Option(help="Line for the summary's notes")] = None,
    temperature: Annotated[
        float, typer.Option(help="Candidate decoding temperature (0 = greedy, the default)")
    ] = 0.0,
    top_p: Annotated[
        float | None, typer.Option(help="Candidate top_p (needs --temperature > 0)")
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option(
            help="Candidate vLLM engine seed (required with, and only with, --temperature > 0)"
        ),
    ] = None,
    candidate_checkpoint: Annotated[
        str | None,
        typer.Option(
            help="Judge a saved checkpoint of the candidate run (checkpoint-<N>) instead of its "
            "final one; its own comparison (replies, eval run, state, call ceiling, tag "
            "cxv.checkpoint). The reference stays the run's final checkpoint"
        ),
    ] = None,
    gold_norm: Annotated[
        str | None,
        typer.Option(
            help="--reference human only: gold normalisation `v1` or `off`. Default: v1 for a new "
            "comparison, off for one already judged on the raw gold (never re-judged); v1 on such "
            "a candidate starts a separate comparison vs human@gold-v1 (new judge calls)"
        ),
    ] = None,
    allow_cross_dataset: Annotated[
        bool,
        typer.Option(
            "--allow-cross-dataset",
            help="Run a candidate trained on another dataset than the selection set's (its "
            "prompts may carry a system prompt it never trained on); refused by default",
        ),
    ] = False,
    force_mem: Annotated[bool, FORCE_MEM] = False,
) -> None:
    """Sweep selection: candidate vs reference on the selection set (L1, drift, L2 pairwise).

    Queues one `swift infer` per run (reused across comparisons), runs L1 on both, reads tool
    drift vs base from --drift-report, judges both orders (600 items, 660 real calls per
    comparison at most, every call traced) and logs one eval run under the candidate's training
    run plus a markdown summary. Re-run the same command to resume.
    """
    from cx_voice.eval import select
    from cx_voice.ops.hostmem import BUDGET_EVAL_SELECT_GB

    _mem_gate(_settings(), "eval select", BUDGET_EVAL_SELECT_GB, force_mem)
    opts = select.SelectOptions(
        candidate,
        reference,
        selection,
        judge_backend.value if judge_backend else None,
        judge=judge,
        drift_report=drift_report,
        sweep=sweep,
        variant=variant,
        wait=wait,
        out_dir=out_dir,
        notes=tuple(note or ()),
        decoding=_decoding(temperature, top_p, seed),
        candidate_checkpoint=candidate_checkpoint,
        gold_norm=gold_norm,
        allow_cross_dataset=allow_cross_dataset,
    )
    code, payload = select.run_select(_train_deps(_settings()), opts, _err)
    _emit(payload, code)


@eval_app.command("ifeval")
def eval_ifeval(
    run_id: Annotated[str, typer.Option("--run", help="Train run id (its adapter)")],
    base: Annotated[
        bool, typer.Option("--base", help="Evaluate the run's base model and revision instead")
    ] = False,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Wait for the job")] = True,
) -> None:
    """IFEval with a queued `swift eval` on the eval image (pinned google/IFEval, thinking off).

    Re-run the same command to resume; a finished result is reused. The gate compares
    `prompt_level_strict` with the base model's (`l1.ifeval_drop_max`).
    """
    from cx_voice.eval import ifeval

    opts = ifeval.IfevalOptions(run_id, base, wait)
    code, payload = ifeval.run_ifeval(_train_deps(_settings()), opts, _err)
    _emit(payload, code)


@eval_app.command("grounded")
def eval_grounded(
    eval_file: Annotated[Path, typer.Option("--eval", help="Eval JSONL with grounded items")],
    replies: Annotated[
        list[str], typer.Option(help="name=path of a {id, reply} JSONL; first = baseline")
    ],
    judge: Annotated[bool, typer.Option("--judge/--no-judge", help="Run the L2 judge")] = False,
    judge_limit: Annotated[
        int | None, typer.Option(help="Judge a seeded sample of N items (needs --judge)")
    ] = None,
    judge_model: Annotated[
        list[str] | None, typer.Option(help="Judge only these replies names (default all)")
    ] = None,
    judge_backend: Annotated[JudgeBackendChoice | None, typer.Option()] = None,
    judge_concurrency: Annotated[int | None, typer.Option()] = None,
    name: Annotated[str, typer.Option(help="Report name: grounded-compare-<name>.md")] = "latest",
    out_dir: Annotated[Path | None, typer.Option(help="Default reports/eval")] = None,
    note: Annotated[list[str] | None, typer.Option(help="Line for the report's notes")] = None,
    allow_provisional: Annotated[
        bool,
        typer.Option(
            "--allow-provisional",
            help="Accept a provisional, superseded or unregistered eval file (report is marked)",
        ),
    ] = False,
    force_mem: Annotated[bool, FORCE_MEM] = False,
) -> None:
    """Grounded L1 (+ L2) comparison of replies files on one eval set (G.7)."""
    from cx_voice.eval import cli_ops as eval_ops
    from cx_voice.ops.hostmem import BUDGET_EVAL_GROUNDED_GB, HostMemRefused, script_gate

    try:  # this command works without settings: an unloadable one skips the check
        script_gate("eval grounded", BUDGET_EVAL_GROUNDED_GB, force=force_mem, quiet=True)
    except HostMemRefused as exc:
        _emit({"status": "refused", "error": str(exc)}, EXIT_REFUSED)
    opts = eval_ops.GroundedOptions(
        eval_file,
        replies,
        judge,
        judge_limit,
        judge_backend.value if judge_backend else None,
        judge_concurrency,
        name,
        out_dir or eval_ops.DEFAULT_OUT_DIR,
        judge_models=tuple(judge_model or ()),
        notes=tuple(note or ()),
        allow_provisional=allow_provisional,
    )
    code, payload = eval_ops.run_grounded(opts, _err)
    _emit(payload, code)


@eval_app.command("calibrate")
def eval_calibrate(
    labels: Annotated[Path, typer.Option(help="Label JSONL (spec 5, Calibration and L3)")],
    store: Annotated[
        Path | None,
        typer.Option(
            help="Judge store to read, read-only (e.g. the gate's eval-gate/judge-<digest>/). Only "
            "verdicts its traced.json records count. Default: the calibration store "
            "$CXV_RUNS_DIR/calibration/judge-<digest>/"
        ),
    ] = None,
    allow_judge_calls: Annotated[
        int,
        typer.Option(
            min=0,
            help="Real judge calls this run may make for missing or untraced verdicts "
            "(calibration store only). Default 0: no call, missing verdicts are reported",
        ),
    ] = 0,
    out_dir: Annotated[
        Path | None,
        typer.Option(help="Local report dir (default $CXV_RUNS_DIR/calibration/calibrate-<sha8>)"),
    ] = None,
) -> None:
    """Judge-label agreement and position bias of the pairwise human-likeness judge (4.3).

    The judge is `l2.judge` of configs/gates/thresholds.yaml. The report names the label source:
    AI-made labels show consistency between models, not agreement with people. Reads stored
    verdicts only, unless --allow-judge-calls is given. Writes a top-level MLflow eval run
    calibrate-<labels sha8> (calibrate/report.json, calibrate/summary.md) and the same files
    locally. Exit 0 report written (pass or not), 1 error, incomplete or paused by a usage
    limit, 3 refused.
    """
    from cx_voice.eval import calibrate

    opts = calibrate.CalibrateOptions(labels, store, allow_judge_calls, out_dir)
    deps = _train_deps(_settings())
    code, payload = calibrate.run_calibrate(deps.settings, opts, _err, repo=deps.repo)
    _emit(payload, code)


@eval_app.command("calibrate-labels")
def eval_calibrate_labels(
    replies_dir: Annotated[
        list[Path],
        typer.Option(
            help="Replies dir of `cxv eval l2` (eval-gate/sample-*/<model>) or `cxv eval select` "
            "(eval-select/sel-*/<run>); repeatable, the pairs are drawn from them in turn"
        ),
    ],
    label_model: Annotated[
        list[str],
        typer.Option(
            help="Full id of a Claude model that labels; give it at least twice, all different "
            "from each other and from the judge model"
        ),
    ],
    max_calls: Annotated[
        int | None,
        typer.Option(min=1, help="Hard cap on real Claude calls of this run; required to label"),
    ] = None,
    n: Annotated[int, typer.Option("--n", help="Pairs to label (at least 100)")] = 100,
    repeats: Annotated[
        int, typer.Option(min=0, help="Pairs shown again in the swapped order")
    ] = 10,
    seed: Annotated[int, typer.Option(help="Seed of the sample and the slot orders")] = 42,
    out: Annotated[
        Path | None,
        typer.Option(help="Label file (default $CXV_RUNS_DIR/calibration/labels-ai-<sha8>.jsonl)"),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Pairs and call count only: no calls")
    ] = False,
) -> None:
    """AI-made labels for `cxv eval calibrate`: two Claude models label candidate-vs-gold pairs.

    Every label carries its source (ai:claude_cli:<model>); they are never human labels. The
    labellers never see a judge verdict. Exit 0 file written, 1 incomplete or paused by a usage
    limit (re-run to resume), 3 refused.
    """
    from cx_voice.eval import calibrate_labels

    opts = calibrate_labels.LabelOptions(
        tuple(replies_dir), tuple(label_model), max_calls, n, repeats, seed, out, dry_run
    )
    code, payload = calibrate_labels.run_labels(_train_deps(_settings()), opts, _err)
    _emit(payload, code)


@gate_app.command("run")
def gate_run(
    candidate: Annotated[str, typer.Option(help="Candidate train run id (finished, pushed)")],
    champion: Annotated[
        str,
        typer.Option(
            help="Reference model: the registry champion's train run id, or `base` (the stock base "
            "model) while the registry has no champion"
        ),
    ],
    brand_swap_report: Annotated[
        Path, typer.Option(help="`brand_swap score` report JSON of the candidate, with champion")
    ],
    drift_report: Annotated[Path, typer.Option(help="`drift score` report JSON (baseline base)")],
    l2_run: Annotated[str, typer.Option(help="MLflow run id of `cxv eval l2` for the candidate")],
    calibration_run: Annotated[
        str, typer.Option(help="MLflow run id of the passing `cxv eval calibrate`")
    ],
) -> None:
    """Check named evidence against configs/gates/thresholds.yaml; sets `candidate` on pass.

    Exit 0 pass (registered, alias set), 2 a check failed, 3 refused (precondition or missing
    evidence). Runs no GPU job and no judge call.
    """
    from cx_voice.eval import gate

    opts = gate.GateOptions(
        candidate,
        champion,
        brand_swap_report,
        drift_report,
        l2_run,
        calibration_run,
    )
    code, payload = gate.run_gate(_train_deps(_settings()), opts, _err)
    _emit(payload, code)


@app.command("publish")
def publish(
    wait: Annotated[
        bool, typer.Option("--wait/--no-wait", help="Wait for the queued swift export")
    ] = True,
    session: Annotated[
        str | None, typer.Option(help="Tag cxv.session (default: env CXV_SESSION)")
    ] = None,
    task: Annotated[
        str | None, typer.Option(help="Tag cxv.task (default: env CXV_TASK, else 5.1)")
    ] = None,
    pr: Annotated[str | None, typer.Option(help="Tag cxv.pr (default: env CXV_PR)")] = None,
) -> None:
    """Merge the `candidate` with `swift export` (queued), push adapter/, merged/ and the model
    card to the model repo as tag vK, set the MLflow version tags hub_tag and hub_model_revision.

    A queue worker must be running. Rerun to resume; `--no-wait` returns the export job id.
    """
    from cx_voice.common.hub import HubClient
    from cx_voice.common.tracking import Tracker
    from cx_voice.publish import model as pub

    settings = _settings()
    deps = pub.PublishDeps(
        settings=settings,
        hub=HubClient(settings.hf_token.get_secret_value()),
        tracker=Tracker(settings),
        queue=_queue(settings),
        repo=Path(__file__).resolve().parents[2],
        base_name=os.environ.get("CXV_BASE_NAME", DEFAULT_BASE_NAME),
        environ=os.environ,
    )
    code, payload = pub.run_publish(deps, pub.PublishOptions(wait, session, task, pr), _err)
    _emit(payload, code)


@serve_app.command("set-stage")
def serve_set_stage(
    stage: Annotated[Stage, typer.Argument()],
    version: Annotated[str, typer.Argument(help="Model tag vK")],
    ready_timeout: Annotated[
        float, typer.Option(min=1, help="Seconds to wait for cx-voice-uat (first download)")
    ] = 900.0,
    session: Annotated[
        str | None, typer.Option(help="Tag cxv.session (default: env CXV_SESSION)")
    ] = None,
    task: Annotated[
        str | None, typer.Option(help="Tag cxv.task (default: env CXV_TASK, else 5.2)")
    ] = None,
    pr: Annotated[str | None, typer.Option(help="Tag cxv.pr (default: env CXV_PR)")] = None,
) -> None:
    """Move an MLflow alias; for uat, restart cx-voice-serve on merged/ at vK, smoke-test it and
    only then move the alias. A failure restores the previous model (exit 1; 4 if that failed too).
    Rollback is `set-stage uat <previous vK>`."""
    from cx_voice.common.hub import HubClient
    from cx_voice.common.prompts import student_system
    from cx_voice.common.tracking import Tracker
    from cx_voice.ops import serve_stage as ss

    settings = _settings()
    repo = Path(__file__).resolve().parents[2]
    cfg = load_serve_config(repo / "configs" / "serve" / "serve.yaml")
    deps = ss.StageDeps(
        settings=settings,
        hub=HubClient(settings.hf_token.get_secret_value()),
        tracker=Tracker(settings),
        queue=_queue(settings),
        serve=ComposeServe(repo, dict(os.environ), cfg.port, cfg.host),
        smoke=ss.load_smoke(repo / ss.SMOKE_PATH, student_system()),
        base_name=os.environ.get("CXV_BASE_NAME", DEFAULT_BASE_NAME),
        environ=os.environ,
        host=cfg.host,
        port=cfg.port,
        ready_timeout_s=ready_timeout,
    )
    opts = ss.StageOptions(session, task, pr)
    ss.install_term_handler()
    code, payload = ss.run_set_stage(deps, stage.value, version, opts, _err)
    _emit(payload, code)


@feedback_app.command("export")
def feedback_export(since: Annotated[str, typer.Option(help="ISO date")]) -> None:
    """Export reviewed UAT feedback as a Hub dataset."""
    _todo("feedback export", "6.3")


@prompts_app.command("sync")
def prompts_sync() -> None:
    """Register changed prompts (student system, judge rubrics, persona) in MLflow."""
    from cx_voice.data import cli_ops

    code, payload = cli_ops.run_prompts_sync(_settings())
    _emit(payload, code)


def _emit(payload: dict[str, Any], code: int = EXIT_OK) -> NoReturn:
    typer.echo(json.dumps(payload))
    raise typer.Exit(code)


def _settings() -> Settings:
    try:
        return load_settings()
    except SettingsError as exc:
        _emit({"status": "error", "error": str(exc)}, EXIT_ERROR)


def _queue(settings: Settings) -> JobQueue:
    return JobQueue(settings.cxv_cache_dir)


def _job_json(job: Job) -> dict[str, Any]:
    return asdict(job)


def _worker_deps(settings: Settings) -> WorkerDeps:
    """Real worker dependencies: swift-serve compose control and the MLflow `uat` alias."""
    repo = Path(__file__).resolve().parents[2]
    base_env = dict(os.environ)
    serve_cfg = load_serve_config(repo / "configs" / "serve" / "serve.yaml")
    base = os.environ.get("CXV_BASE_NAME", DEFAULT_BASE_NAME)
    from cx_voice.common.tracking import Tracker  # mlflow is heavy: load it only for the worker

    tracker = Tracker(settings)
    return WorkerDeps(
        settings=settings,
        base_env=base_env,
        serve=ComposeServe(repo, base_env, serve_cfg.port, serve_cfg.host),
        uat_exists=lambda: tracker.alias_exists(base, "uat"),
        repo=repo,
        fail_run=tracker.fail_run_if_running,
        kill_run=tracker.kill_run_if_running,
        finish_run=tracker.finish_run_if_running,
        tag_run=tracker.set_tags,
        tracker=tracker,
        gpu_probe=nvidia_smi_util,
        gpu_mem_probe=nvidia_smi_gpu_mem_gb,
    )


@queue_app.command("submit")
def queue_submit(
    command: Annotated[list[str], typer.Argument(help="Command; put `--` before it")],
    image: Annotated[
        Image | None, typer.Option(help="Run in the swift image (eval: swift eval only)")
    ] = None,
    max_seconds: Annotated[
        float | None,
        typer.Option(min=1, help="Run-time limit: the worker stops the job (FAILED, timed_out)"),
    ] = None,
) -> None:
    """Queue a GPU job; jobs run one at a time under the watchdog."""
    settings = _settings()
    try:
        job = _queue(settings).submit(command, image, capture_job_vars(os.environ), max_seconds)
    except (ValueError, QueueLockTimeout) as exc:
        _emit({"status": "refused", "error": str(exc)}, EXIT_REFUSED)
    out: dict[str, object] = {"job_id": job.job_id, "status": job.status, "image": job.image}
    if max_seconds is not None:
        out["max_seconds"] = max_seconds
    _emit(out)


@queue_app.command("status")
def queue_status(job_id: str) -> None:
    """Show one job."""
    try:
        job = _queue(_settings()).status(job_id)
    except KeyError as exc:
        _emit({"status": "error", "error": str(exc.args[0])}, EXIT_ERROR)
    _emit(_job_json(job))


@queue_app.command("list")
def queue_list() -> None:
    """List jobs, oldest first."""
    _emit({"jobs": [_job_json(j) for j in _queue(_settings()).list()]})


@queue_app.command("cancel")
def queue_cancel(job_id: str) -> None:
    """Cancel a queued job or stop a running one."""
    try:
        job = _queue(_settings()).cancel(job_id)
    except KeyError as exc:
        _emit({"status": "error", "error": str(exc.args[0])}, EXIT_ERROR)
    except (ValueError, QueueLockTimeout) as exc:
        _emit({"status": "refused", "error": str(exc)}, EXIT_REFUSED)
    _emit(_job_json(job))


@queue_app.command("worker")
def queue_worker(
    once: Annotated[bool, typer.Option(help="Drain the queue, then exit")] = False,
) -> None:
    """Run queued jobs FIFO; stop cx-voice-serve first, restart it if alias `uat` exists."""
    settings = _settings()
    try:
        code = _queue(settings).worker(_worker_deps(settings), once=once)
    except WorkerBusy as exc:
        _emit({"status": "refused", "error": str(exc)}, EXIT_REFUSED)
    _emit({"status": "stopped" if code == EXIT_OK else "refused_jobs"}, code)


if __name__ == "__main__":
    app()

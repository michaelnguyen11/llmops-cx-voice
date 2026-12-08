"""`cxv` command line (docs/specs/specification.md section 1).

Exit codes: 0 success, 1 error, 2 gate failed, 3 refused (precondition not met).
Every command is a stub until its task lands: it prints a JSON result naming the task and exits 1.
Training, export and serving are ms-swift commands in the swift image; this CLI never imports them.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from cx_voice import __version__

EXIT_OK, EXIT_ERROR, EXIT_GATE_FAILED, EXIT_REFUSED = 0, 1, 2, 3

app = typer.Typer(
    help="CX Voice: data, gates, lineage and GPU ops around ms-swift", no_args_is_help=True
)
data_app = typer.Typer(help="Dataset pipeline (M1)", no_args_is_help=True)
train_app = typer.Typer(help="ms-swift training runs with lineage (M2, M3)", no_args_is_help=True)
eval_app = typer.Typer(help="L1 checks, L2 judge, calibration (M4)", no_args_is_help=True)
gate_app = typer.Typer(help="Promotion gate (M4)", no_args_is_help=True)
serve_app = typer.Typer(help="Serving stages on cx-voice-serve (M5)", no_args_is_help=True)
feedback_app = typer.Typer(help="UAT feedback (M6)", no_args_is_help=True)
queue_app = typer.Typer(help="One-GPU job queue (R.6)", no_args_is_help=True)

for sub, name in (
    (data_app, "data"),
    (train_app, "train"),
    (eval_app, "eval"),
    (gate_app, "gate"),
    (serve_app, "serve"),
    (feedback_app, "feedback"),
    (queue_app, "queue"),
):
    app.add_typer(sub, name=name)


class Image(StrEnum):
    swift = "swift"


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
def data_build(config: Annotated[Path, typer.Option(help="configs/data/*.yaml")]) -> None:
    """Load, clean, redact, de-macro, score, format, split, publish (Hub tag vN)."""
    _todo("data build", "1.1-1.7")


@data_app.command("approve")
def data_approve(version: Annotated[str, typer.Argument(help="Dataset tag, e.g. v1")]) -> None:
    """Mark a dataset version approved after sample review."""
    _todo("data approve", "1.7")


@train_app.command("run")
def train_run(
    swift_yaml: Annotated[Path, typer.Argument(help="configs/swift/*.yaml")],
    data: Annotated[str, typer.Option(help="Approved dataset tag vN")],
    adapter: Annotated[str | None, typer.Option(help="Adapter to start from")] = None,
    dry_run: Annotated[bool, typer.Option(help="Resolve and check only")] = False,
) -> None:
    """Inject run keys, open the MLflow parent run, queue `swift sft|rlhf`, push the adapter."""
    _todo("train run", "2.1")


@eval_app.command("l1")
def eval_l1(candidate: Annotated[str, typer.Option()]) -> None:
    """Generate replies with `swift infer` and run the L1 checks."""
    _todo("eval l1", "4.1")


@eval_app.command("l2")
def eval_l2(
    candidate: Annotated[str, typer.Option()],
    baseline: Annotated[str, typer.Option()],
) -> None:
    """Pairwise LLM judge, both orders."""
    _todo("eval l2", "4.2")


@eval_app.command("calibrate")
def eval_calibrate(labels: Annotated[Path, typer.Option()]) -> None:
    """Judge-human agreement and position bias."""
    _todo("eval calibrate", "4.3")


@gate_app.command("run")
def gate_run(candidate: Annotated[str, typer.Option()]) -> None:
    """L1 -> L2 -> decision against configs/gates/thresholds.yaml; sets `candidate` on pass."""
    _todo("gate run", "4.4")


@app.command("publish")
def publish() -> None:
    """Merge with `swift export`, push adapter/ and merged/ to the Hub at tag vK."""
    _todo("publish", "5.1")


@serve_app.command("set-stage")
def serve_set_stage(
    stage: Annotated[Stage, typer.Argument()],
    version: Annotated[str, typer.Argument(help="Model tag vK")],
) -> None:
    """Move an MLflow alias; for uat, restart cx-voice-serve on merged/ at vK."""
    _todo("serve set-stage", "5.2")


@feedback_app.command("export")
def feedback_export(since: Annotated[str, typer.Option(help="ISO date")]) -> None:
    """Export reviewed UAT feedback as a Hub dataset."""
    _todo("feedback export", "6.3")


@queue_app.command("submit")
def queue_submit(
    command: Annotated[list[str], typer.Argument(help="Command; put `--` before it")],
    image: Annotated[Image | None, typer.Option(help="Run in the swift image")] = None,
) -> None:
    """Queue a GPU job; jobs run one at a time under the watchdog."""
    _todo("queue submit", "R.6")


@queue_app.command("status")
def queue_status(job_id: str) -> None:
    """Show one job."""
    _todo("queue status", "R.6")


@queue_app.command("list")
def queue_list() -> None:
    """List jobs, oldest first."""
    _todo("queue list", "R.6")


@queue_app.command("cancel")
def queue_cancel(job_id: str) -> None:
    """Cancel a queued job or stop a running one."""
    _todo("queue cancel", "R.6")


@queue_app.command("worker")
def queue_worker() -> None:
    """Run queued jobs FIFO; stop cx-voice-serve first, restart it if alias `uat` exists."""
    _todo("queue worker", "R.6")


if __name__ == "__main__":
    app()

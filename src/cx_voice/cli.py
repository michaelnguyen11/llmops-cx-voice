"""`cxv` command line (docs/specs/specification.md, section 1).

Exit codes: 0 success, 1 error, 2 gate failed, 3 refused (precondition not met).
Commands are stubs until their milestone lands; each raises NotImplementedError with its task id.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

app = typer.Typer(help="CX Voice LLMOps loop", no_args_is_help=True)
data_app = typer.Typer(help="Dataset pipeline (M1)", no_args_is_help=True)
train_app = typer.Typer(help="Fine-tuning (M2, M3)", no_args_is_help=True)
eval_app = typer.Typer(help="Evaluation (M4)", no_args_is_help=True)
gate_app = typer.Typer(help="Gates (M4)", no_args_is_help=True)
serve_app = typer.Typer(help="Serving stages (M5)", no_args_is_help=True)
feedback_app = typer.Typer(help="UAT feedback (M6)", no_args_is_help=True)
queue_app = typer.Typer(help="One-GPU job queue", no_args_is_help=True)

app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")
app.add_typer(eval_app, name="eval")
app.add_typer(gate_app, name="gate")
app.add_typer(serve_app, name="serve")
app.add_typer(feedback_app, name="feedback")
app.add_typer(queue_app, name="queue")

EXIT_OK, EXIT_ERROR, EXIT_GATE_FAILED, EXIT_REFUSED = 0, 1, 2, 3


def _todo(task: str) -> None:
    raise NotImplementedError(f"Not implemented yet: see implementation plan task {task}")


@data_app.command("build")
def data_build(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Load, clean, redact, de-macro, score, format, split, publish."""
    _todo("1.1-1.7")


@data_app.command("approve")
def data_approve(version: str) -> None:
    """Set the `approved` alias on a dataset version after sample review."""
    _todo("1.7")


@train_app.command("sft")
def train_sft(
    model: Annotated[Path, typer.Option(exists=True)],
    config: Annotated[Path, typer.Option(exists=True)],
    data: Annotated[str, typer.Option()] = "approved",
) -> None:
    """Train the voice LoRA with Unsloth (sft container)."""
    _todo("2.1")


@train_app.command("opd")
def train_opd(
    model: Annotated[Path, typer.Option(exists=True)],
    config: Annotated[Path, typer.Option(exists=True)],
    data: Annotated[str, typer.Option()] = "approved",
) -> None:
    """Train the student LoRA with TRL on-policy distillation (opd container)."""
    _todo("3.1")


@eval_app.command("l1")
def eval_l1(candidate: str) -> None:
    """Run L1 automated checks."""
    _todo("4.1")


@eval_app.command("l2")
def eval_l2(candidate: str, champion: str = "champion") -> None:
    """Run the pairwise L2 judge via Ollama."""
    _todo("4.2")


@eval_app.command("calibrate")
def eval_calibrate(labels: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Judge-human agreement and position-bias report."""
    _todo("4.3")


@gate_app.command("run")
def gate_run(
    config: Annotated[Path, typer.Option(exists=True)] = Path("configs/gates/thresholds.yaml"),
    candidate: Annotated[str, typer.Option()] = "latest",
) -> None:
    """L1 -> L2 -> decision. Sets the `candidate` alias only on pass."""
    _todo("4.4")


@app.command("publish")
def publish(candidate: Annotated[str, typer.Option()] = "candidate") -> None:
    """Merge LoRA, export GGUF + Modelfile, push a version tag to the Hub."""
    _todo("5.1-5.2")


@serve_app.command("set-stage")
def serve_set_stage(stage: str, version: str) -> None:
    """Move an MLflow registry alias and (re)create cx-voice:<stage> in Ollama."""
    _todo("5.3")


@feedback_app.command("export")
def feedback_export(since: Annotated[str, typer.Option()]) -> None:
    """Export reviewed UAT feedback as a Hub dataset."""
    _todo("6.3")


@queue_app.command("submit")
def queue_submit(
    command: Annotated[list[str], typer.Argument(help="Command line; put `--` before it")],
    image: Annotated[
        str | None,
        typer.Option(help="Run in the cx-voice-<image>:latest container (sft or opd)"),
    ] = None,
) -> None:
    """Queue a job; jobs run one at a time. With --image the worker builds the `docker run`."""
    from cx_voice.ops.queue import JobQueue

    try:
        typer.echo(JobQueue().submit(command, image=image))
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_ERROR) from exc


def _fmt_job(job: Any) -> str:
    code = "-" if job.exit_code is None else str(job.exit_code)
    where = f"[{job.image}] " if job.image else ""
    return f"{job.job_id}  {job.status:<9} exit={code:<4} {where}{' '.join(job.command)}"


@queue_app.command("status")
def queue_status(job_id: Annotated[str, typer.Argument()]) -> None:
    """Show one job (exit 1 if unknown)."""
    from cx_voice.ops.queue import JobQueue

    try:
        job = JobQueue().status(job_id)
    except KeyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_ERROR) from exc
    typer.echo(_fmt_job(job))
    if job.image_id:
        typer.echo(f"image: {job.image_id}")
    if job.note:
        typer.echo(f"note: {job.note}")


@queue_app.command("list")
def queue_list() -> None:
    """List all jobs, oldest first."""
    from cx_voice.ops.queue import JobQueue

    for job in JobQueue().list():
        typer.echo(_fmt_job(job))


@queue_app.command("cancel")
def queue_cancel(job_id: Annotated[str, typer.Argument()]) -> None:
    """Cancel a queued job, or SIGTERM a running one."""
    from cx_voice.ops.queue import JobQueue

    try:
        job = JobQueue().cancel(job_id)
    except KeyError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_ERROR) from exc
    typer.echo(_fmt_job(job))


@queue_app.command("worker")
def queue_worker(
    poll_s: Annotated[float, typer.Option(help="Idle poll interval, seconds")] = 2.0,
    once: Annotated[bool, typer.Option(help="Drain the queue and exit")] = False,
) -> None:
    """Run queued jobs FIFO, one at a time, under the memory watchdog."""
    from cx_voice.ops.queue import ComposeControl, JobQueue

    try:
        code = JobQueue().worker(ComposeControl(), poll_s=poll_s, once=once)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(EXIT_REFUSED) from exc
    if code:
        raise typer.Exit(code)


if __name__ == "__main__":
    app()

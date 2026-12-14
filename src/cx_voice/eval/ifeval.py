"""IFEval for sweep selection (task 4.1, gate: drop vs base <= ``l1.ifeval_drop_max``).

* **Data.** ``google/IFEval`` ``ifeval_input_data.jsonl`` (apache-2.0), pinned to ``REVISION`` and
  downloaded once into ``$CXV_RUNS_DIR/eval-data/ifeval-<rev12>/default_train.jsonl`` (the name
  evalscope's local loader looks for: subset ``default``, split ``train``), with a manifest that
  records the revision and sha256. evalscope's ModelScope default (``opencompass/ifeval``) is never
  used: the job passes ``--eval_dataset_args {"ifeval": {"local_path": <dir>}}``
  (``evalscope/api/benchmark/meta.py`` ``_update``).
* **Job.** One queued ``swift eval`` on the ``eval`` image (``cx-voice-swift:eval``), thinking off,
  vLLM, temperature 0, the same model / revision / LoRA settings as ``drift.infer_command``; the
  base model is the same command without ``--adapters``. Output under
  ``$CXV_RUNS_DIR/eval-ifeval/<name>/`` (``--eval_output_dir``, ``--result_path``).
  ``swift eval`` deploys the model and evalscope calls it as a service; an unnamed ``--adapters``
  puts ``AdapterRequest('_lora', ...)`` on every request (93e0f54 ``swift/pipelines/infer/infer.py``
  ``SwiftInfer.__init__``, inherited by ``SwiftDeploy``), so the LoRA answers, never the base.
  ms-swift 93e0f54 also appends ``eval_result.jsonl`` to the adapter directory, or to
  ``result/<model>`` in the container's working directory (the repo; ``result/`` is gitignored)
  for the base model (``swift/arguments/eval_args.py`` ``_init_result_path``); we read
  evalscope's own report.
* **Score.** ``<eval_output_dir>/**/reports/**/ifeval.json``: the four IFEval metrics, of which
  ``prompt_level_strict`` is the one the gate compares.

Host code only: nothing here imports ``swift``, ``vllm`` or ``evalscope``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, cast

import yaml

from cx_voice.common.config import L1Thresholds
from cx_voice.common.env import context_tags
from cx_voice.common.tracking import TrackingError, TrackingServerError
from cx_voice.eval import drift
from cx_voice.ops.launcher import capture_job_vars
from cx_voice.ops.queue import CANCELLED, DONE, FAILED, QUEUED, RUNNING
from cx_voice.train.generate import find_adapter, require_train_done
from cx_voice.train.run import (
    _TERMINAL,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_REFUSED,
    Refused,
    Result,
    RunDeps,
    _load_state,
    job_context_env,
)

REPO_ID: Final = "google/IFEval"
FILENAME: Final = "ifeval_input_data.jsonl"
REVISION: Final = "966cd89545d6b6acfd7638bc708b98261ca58e84"
"""Checked 2026-12-14 (HfApi().dataset_info): the only data file, 541 prompts."""
GATE_METRIC: Final = "prompt_level_strict"
METRICS: Final = (
    "prompt_level_strict",
    "inst_level_strict",
    "prompt_level_loose",
    "inst_level_loose",
)
MAX_TOKENS: Final = 2048
"""IFEval asks for essays of several hundred words; 512 (drift's limit) would truncate them."""
REPORT_FILE: Final = "ifeval.json"


class IfevalError(ValueError):
    """Missing data, a bad report or a precondition that is not met."""


class Downloader(Protocol):
    def __call__(self, repo_id: str, filename: str, *, repo_type: str, revision: str) -> str: ...


def data_dir(runs_dir: Path) -> Path:
    return runs_dir / "eval-data" / f"ifeval-{REVISION[:12]}"


def fetch(runs_dir: Path, download: Downloader) -> dict[str, Any]:
    """The pinned IFEval file under ``data_dir`` (downloaded once); returns its manifest."""
    target = data_dir(runs_dir)
    manifest_path = target / "manifest.json"
    data = target / "default_train.jsonl"
    if manifest_path.is_file() and data.is_file():
        manifest: dict[str, Any] = json.loads(manifest_path.read_text())
        if hashlib.sha256(data.read_bytes()).hexdigest() != manifest.get("sha256"):
            raise IfevalError(f"{data} does not match its manifest: remove {target} and re-run")
        return manifest
    src = Path(download(REPO_ID, FILENAME, repo_type="dataset", revision=REVISION))
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line]
    if not rows or not all(
        {"key", "prompt", "instruction_id_list", "kwargs"} <= set(r) for r in rows
    ):
        raise IfevalError(f"{REPO_ID}@{REVISION[:12]} {FILENAME} is not the IFEval input format")
    target.mkdir(parents=True, exist_ok=True)
    tmp = data.with_suffix(".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(data)
    manifest = {
        "repo": REPO_ID,
        "file": FILENAME,
        "revision": REVISION,
        "license": "apache-2.0",
        "n": len(rows),
        "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def eval_argv(
    model: str,
    revision: str,
    adapter: Path | None,
    data: Path,
    out_dir: Path,
    lora_rank: int = 64,
) -> list[str]:
    """``swift eval`` for the ``eval`` image; ``adapter=None`` evaluates the base model."""
    lora = (
        ["--adapters", str(adapter), "--vllm_max_lora_rank", str(max(16, lora_rank))]
        if adapter is not None
        else []
    )
    return [
        "swift", "eval",
        "--model", model,
        "--model_revision", revision,
        "--use_hf", "true",
        *lora,
        "--infer_backend", "vllm",
        "--vllm_gpu_memory_utilization", str(drift.VLLM_GPU_MEMORY_UTILIZATION),
        "--vllm_max_model_len", str(drift.VLLM_MAX_MODEL_LEN),
        "--vllm_limit_mm_per_prompt", drift.VLLM_LIMIT_MM,
        "--enable_thinking", "false",
        "--eval_backend", "Native",
        "--eval_dataset", "ifeval",
        "--eval_dataset_args", json.dumps({"ifeval": {"local_path": str(data)}}),
        "--eval_generation_config", json.dumps({"max_tokens": MAX_TOKENS, "temperature": 0}),
        "--eval_output_dir", str(out_dir / "evalscope"),
        "--result_path", str(out_dir / "deploy_result.jsonl"),
        "--external_plugins", "plugins/gb10_conv3d_no_cudnn.py",
    ]  # fmt: skip


def _metric_scores(report: Mapping[str, Any]) -> dict[str, float]:
    """``{metric: score}`` from an evalscope report.

    Report schema v2 (evalscope 1.15.1, ``evalscope/report/report.py`` ``Metric``):
    ``metrics: [{identity: {name, aggregation, dimensions}, legacy_name, score, ...}]``; v1 had
    ``{name, score}``. A metric split by dimensions (per subset) never overrides the overall one.
    """
    out: dict[str, float] = {}
    overall: set[str] = set()
    for m in report.get("metrics") or []:
        if not isinstance(m, Mapping) or m.get("score") is None:
            continue
        ident = m.get("identity")
        if isinstance(ident, Mapping):
            name, dims = ident.get("name"), ident.get("dimensions") or {}
        else:
            name, dims = m.get("name"), {}
        if name not in METRICS or (name in overall and dims):
            continue
        out[str(name)] = float(m["score"])
        if not dims:
            overall.add(str(name))
    return out


def read_report(out_dir: Path) -> dict[str, Any]:
    """The newest ``ifeval.json`` evalscope wrote under ``out_dir/evalscope``."""
    found = sorted(
        (out_dir / "evalscope").glob(f"**/reports/**/{REPORT_FILE}"),
        key=lambda p: p.stat().st_mtime,
    )
    if not found:
        raise IfevalError(f"no evalscope {REPORT_FILE} under {out_dir / 'evalscope'}")
    raw = json.loads(found[-1].read_text())
    scores = _metric_scores(raw)
    if GATE_METRIC not in scores:
        raise IfevalError(f"{found[-1]} has no {GATE_METRIC} score")
    return {"report": str(found[-1]), "scores": scores, "n": raw.get("num") or raw.get("n")}


def compare(
    candidate: Mapping[str, Any], base: Mapping[str, Any], drop_max: float
) -> dict[str, Any]:
    """Drop of the gate metric vs base and whether it is within ``drop_max``."""
    c, b = float(candidate["scores"][GATE_METRIC]), float(base["scores"][GATE_METRIC])
    return {
        "metric": GATE_METRIC,
        "candidate": c,
        "base": b,
        "drop": b - c,
        "drop_max": drop_max,
        "pass": b - c <= drop_max,
    }


# --- queued job + MLflow (``cxv eval ifeval``) -------------------------------------------------


@dataclass(frozen=True)
class IfevalOptions:
    run_id: str
    """A train run: its adapter, or with ``base`` its base model and revision."""
    base: bool = False
    wait: bool = True


def ifeval_dir(runs_dir: Path, name: str) -> Path:
    return runs_dir / "eval-ifeval" / name


def base_name(model: str, revision: str) -> str:
    return f"base-{model.split('/')[-1].lower()}-{revision[:8]}"


def drop_max(repo: Path) -> float:
    """``l1.ifeval_drop_max`` of ``configs/gates/thresholds.yaml`` (gates are code)."""
    raw = yaml.safe_load((repo / "configs" / "gates" / "thresholds.yaml").read_text())
    return float(L1Thresholds.model_validate(raw["l1"]).ifeval_drop_max)


def run_ifeval(deps: RunDeps, opts: IfevalOptions, log: Callable[[str], None]) -> Result:
    try:
        return _run_ifeval(deps, opts, log)
    except (Refused, IfevalError) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except TrackingServerError as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (TrackingError, OSError, KeyError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _target(
    deps: RunDeps, opts: IfevalOptions
) -> tuple[str, dict[str, Any], Path | None, str | None]:
    """``(name, resolved swift config, adapter or None, parent MLflow run)``. With ``base`` the
    run's own base model and revision (as ``drift.py plan --base``), without its adapter."""
    runs_dir = deps.settings.cxv_runs_dir
    state = _load_state(deps, opts.run_id)
    run_dir = runs_dir / opts.run_id
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    if opts.base:
        return (
            base_name(str(resolved["model"]), str(resolved["model_revision"])),
            resolved,
            None,
            None,
        )
    require_train_done(deps, state)
    adapter = find_adapter(run_dir, None, runs_dir)
    return opts.run_id, resolved, adapter, str(state["parent_run_id"])


def _save(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _job_status(deps: RunDeps, job_id: str | None) -> str | None:
    if not job_id:
        return None
    try:
        return str(deps.queue.status(job_id).status)
    except KeyError:
        return None


def _submit(
    deps: RunDeps,
    name: str,
    resolved: Mapping[str, Any],
    adapter: Path | None,
    parent: str | None,
    out: Path,
    previous: Mapping[str, Any],
) -> dict[str, Any]:
    """A new eval run (params first), then the queued job, then the state file."""
    tracker = cast(Any, deps.tracker)
    tracker.check_server()
    manifest = fetch(deps.settings.cxv_runs_dir, _hf_download(deps))
    out.mkdir(parents=True, exist_ok=True)
    tags = {
        **context_tags(),
        "cxv.kind": "eval",
        "cxv.eval": "ifeval",
        "cxv.ifeval.target": name,
        "cxv.ifeval.data_revision": REVISION,
    }
    tags.setdefault("cxv.task", "4.1")
    attempts = [*previous.get("attempts", [])]
    if previous.get("mlflow_run_id"):
        attempts.append({"mlflow_run_id": previous["mlflow_run_id"], "job_id": previous["job_id"]})
        tags["cxv.ifeval.previous_run"] = str(previous["mlflow_run_id"])
    # One eval run per job: a closed (failed / killed) run never receives a later result.
    eval_run = tracker.create_child_run(f"ifeval-{name}", parent, tags)
    model, revision = str(resolved["model"]), str(resolved["model_revision"])
    tracker.log_params(
        eval_run,
        {
            "model": model,
            "model_revision": revision,
            "adapter": str(adapter),
            "ifeval_revision": REVISION,
            "ifeval_sha256": str(manifest["sha256"]),
            "ifeval_n": str(manifest["n"]),
            "max_tokens": str(MAX_TOKENS),
            "enable_thinking": "false",
        },
    )
    argv = eval_argv(
        model,
        revision,
        adapter,
        data_dir(deps.settings.cxv_runs_dir),
        out,
        int(resolved.get("lora_rank", 64)),
    )
    env = {k: v for k, v in capture_job_vars(os.environ).items() if k != "MLFLOW_RUN_ID"}
    env.update(job_context_env(tags))
    env["CXV_PARENT_RUN_ID"] = eval_run
    try:
        job = deps.queue.submit(argv, "eval", env)
    except Exception:
        with suppress(Exception):
            tracker.fail_run_if_running(eval_run)
        raise
    state = {
        "name": name,
        "job_id": job.job_id,
        "mlflow_run_id": eval_run,
        "adapter": str(adapter) if adapter else None,
        "data": manifest,
        "model": model,
        "model_revision": revision,
        "max_tokens": MAX_TOKENS,
        "attempts": attempts,
    }
    _save(out / "state.json", state)
    tracker.set_tags(eval_run, {"cxv.ifeval.job": job.job_id})
    return state


def _run_ifeval(deps: RunDeps, opts: IfevalOptions, log: Callable[[str], None]) -> Result:
    name, resolved, adapter, parent = _target(deps, opts)
    # The data revision and token limit are part of the result's identity: a base result made
    # with other settings is never the baseline of a new candidate.
    out = ifeval_dir(deps.settings.cxv_runs_dir, name) / f"{REVISION[:12]}-t{MAX_TOKENS}"
    result_path = out / "result.json"
    if result_path.is_file():
        return EXIT_OK, {**json.loads(result_path.read_text()), "already_finished": True}
    tracker = cast(Any, deps.tracker)
    state_path = out / "state.json"
    state: dict[str, Any] = json.loads(state_path.read_text()) if state_path.is_file() else {}
    prior_status = _job_status(deps, state.get("job_id"))
    if prior_status in (None, FAILED, CANCELLED):
        if state.get("mlflow_run_id"):  # its job ended while nobody waited: close its run first
            with suppress(Exception):
                old = str(state["mlflow_run_id"])
                if prior_status == CANCELLED:
                    tracker.kill_run_if_running(old)
                else:
                    tracker.fail_run_if_running(old)
        state = _submit(deps, name, resolved, adapter, parent, out, state)
        log(f"ifeval {name}: submitted swift eval job {state['job_id']}")
    run_id, job_id = str(state["mlflow_run_id"]), str(state["job_id"])
    while True:
        status = _job_status(deps, job_id)
        if status in _TERMINAL or status is None or not opts.wait:
            break
        deps.sleep(deps.poll_s)
    if status in (QUEUED, RUNNING):
        return EXIT_OK, {"status": "submitted", "job_id": job_id, "name": name}
    if status != DONE:
        with suppress(Exception):
            if status == CANCELLED:
                tracker.kill_run_if_running(run_id)
            else:
                tracker.fail_run_if_running(run_id)
        hint = "re-run the same command to resubmit"
        return EXIT_ERROR, {"status": status, "job_id": job_id, "name": name, "hint": hint}
    try:
        report = read_report(out)
        expected = int(state["data"]["n"])
        if report["n"] is not None and int(report["n"]) != expected:
            raise IfevalError(f"evalscope scored {report['n']} prompts, the data has {expected}")
    except (IfevalError, OSError, ValueError) as exc:
        with suppress(Exception):
            tracker.set_tags(run_id, {"cxv.failure": str(exc)[:500]})
            tracker.fail_run_if_running(run_id)
        return EXIT_ERROR, {"status": "error", "error": str(exc), "job_id": job_id, "name": name}
    result = {
        "status": "finished",
        "name": name,
        "adapter": state["adapter"],
        "data_revision": REVISION,
        "data_sha256": state["data"]["sha256"],
        "max_tokens": MAX_TOKENS,
        "job_id": job_id,
        "mlflow_run_id": run_id,
        "attempts": state.get("attempts", []),
        **report,
    }
    metrics = {f"ifeval.{k}": v for k, v in report["scores"].items()}
    if report["n"] is not None:
        metrics["ifeval.n"] = float(report["n"])
    tracker.log_metrics(run_id, metrics)
    tracker.log_dict(run_id, result, "ifeval/result.json")
    tracker.log_dict(run_id, json.loads(Path(report["report"]).read_text()), "ifeval/ifeval.json")
    tracker.finish_run_if_running(run_id)
    _save(result_path, result)
    return EXIT_OK, result


def _hf_download(deps: RunDeps) -> Downloader:
    def download(repo_id: str, filename: str, *, repo_type: str, revision: str) -> str:
        from huggingface_hub import hf_hub_download

        return str(hf_hub_download(repo_id, filename, repo_type=repo_type, revision=revision))

    return download


__all__ = [
    "GATE_METRIC",
    "IfevalError",
    "IfevalOptions",
    "REVISION",
    "compare",
    "data_dir",
    "drop_max",
    "eval_argv",
    "fetch",
    "ifeval_dir",
    "read_report",
    "run_ifeval",
]

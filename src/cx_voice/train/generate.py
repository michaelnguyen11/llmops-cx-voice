"""``cxv train generate <run_id>``: replies of a finished train run on its val file (2.2, 3.7).

FR-T5 (the run's replies are inspectable), FR-O1 (every generation is a trace). The logic lives
here with the dependencies of ``cx_voice.train.run`` (``RunDeps``); nothing imports ``swift``:
generation is ``swift infer`` queued in the ``swift`` image, built by
:func:`cx_voice.eval.drift.infer_command` (the same vLLM settings as the drift check).

Steps: read ``train_run.json`` / ``resolved.yaml`` of the run, pick the adapter (the run's final
checkpoint, :func:`cx_voice.train.run.find_checkpoint`, or ``--adapter``), write
``<run_dir>/generate/input.jsonl`` + ``items.json`` from the FULL val file the run used (never the
``-subset-N`` file), open the MLflow eval run ``gen-<run_id>`` nested under the training parent,
queue the job, and once it is done log traces, the ``replies.jsonl`` artifact, a sample table and
metrics.

ms-swift facts at the pinned commit ``93e0f54`` (``swift/pipelines/infer/infer.py``):

* ``--val_dataset`` rows are read in file order, not shuffled (``val_dataset_shuffle`` defaults
  false; ``_prepare_val_dataset`` ``:181-201``) and ``infer_dataset`` (``:236-283``) writes each
  result to ``--result_path`` as ``{'response': <text>, ..., **row}``, one line per input row, in
  input order (``jsonl_writer.append``, ``:97``, ``:265-277``).
* The writer APPENDS, so an old ``replies.jsonl`` is removed before every submit.

Task 3.7: any saved checkpoint of a run, OPSD (``rlhf``) runs included.

* A checkpoint other than the run's final one (``--adapter <dir>``) is its own generation: dir
  ``<run_dir>/generate-<dir name>/``, eval run ``gen-<run_id>@<dir name>``, tag ``cxv.checkpoint``.
  The final checkpoint keeps ``generate/`` and ``gen-<run_id>`` (nothing changes for existing runs).
* An OPSD run has no SFT val file (``val_file`` is null in ``train_run.json``), so it generates on
  the voice test file of its own dataset revision (``sft/test.jsonl``, ``grounded/sft/test.jsonl``,
  legacy ``dev`` as for SFT), downloaded from the Hub at ``data_sha`` into ``inputs/data``: the same
  file the start adapter's SFT run validated on when both runs use one dataset revision.

Task 4.4: ``--safety`` generates on ``safety/prompts.jsonl`` of the run's dataset revision (spec
2.8) with the final adapter, into ``<run_dir>/safety/`` (eval run ``safety-<run_id>``). The gate
applies the L1 hard limits to these replies.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import yaml

from cx_voice.common.env import context_tags
from cx_voice.common.judge_trace import MlflowTraceSink, TraceSink
from cx_voice.common.think import NON_THINKING_PREFIX as NON_THINKING_PREFIX  # re-export
from cx_voice.common.think import strip_non_thinking_prefix
from cx_voice.common.tracking import TrackingError, TrackingServerError
from cx_voice.data.format import SAFETY_PROMPTS
from cx_voice.eval import drift
from cx_voice.eval.decoding import GREEDY, Decoding
from cx_voice.eval.reply_checks import (
    has_markdown,
    is_stuck,
    load_slop_patterns,
    percentile,
    slop_matches,
)
from cx_voice.eval.secret_ask import secret_ask
from cx_voice.ops.launcher import capture_job_vars
from cx_voice.ops.queue import CANCELLED, DONE, FAILED, QUEUED, RUNNING, Job, job_metrics
from cx_voice.train import swift_compat
from cx_voice.train.run import (
    _RUN_ID,
    _TERMINAL,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_REFUSED,
    Refused,
    Result,
    RunDeps,
    TrackerLike,
    _load_state,
    file_plan,
    find_checkpoint,
    has_rows,
    job_context_env,
    last_record,
)

log = logging.getLogger(__name__)

GEN_DIR = "generate"
SAFETY_DIR = "safety"
INPUT_FILE = "input.jsonl"
ITEMS_FILE = "items.json"
REPLIES_FILE = "replies.jsonl"
STATE_FILE = "state.json"
DEFAULT_TASK = "2.2"
SAMPLE_ROWS = 50
TRACE_BUDGET_S = 300.0
"""Wall-clock cap on trace emission; the rest of the replies are still logged as an artifact."""
TraceBackend = Callable[[str], AbstractContextManager[TraceSink]]


class GenTracker(TrackerLike, Protocol):
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_table(self, run_id: str, rows: Mapping[str, list[Any]], artifact_file: str) -> None: ...


@dataclass(frozen=True)
class GenOptions:
    run_id: str
    adapter: Path | None = None
    wait: bool = True
    score_only: bool = False
    allow_eval_mismatch: bool = False
    """OPSD run: generate even when its eval file differs from the start adapter's SFT run's."""
    session: str | None = None
    task: str | None = None
    pr: str | None = None
    safety: bool = False
    """Generate on the safety prompts of the run's dataset instead of its val file."""


# --- inputs -----------------------------------------------------------------------------------


def eval_file_of(state: Mapping[str, Any], run_dir: Path) -> tuple[str, Path]:
    """The FULL val file the run used: ``val_file`` of ``train_run.json`` under ``inputs/data``."""
    rel = state.get("val_file")
    if not isinstance(rel, str) or not rel:
        raise Refused(f"train run {state.get('run_id')} had no val file: nothing to generate on")
    path = run_dir / "inputs" / "data" / rel
    if "-subset-" in path.name or not path.is_file():
        raise Refused(f"val file {path} not found under the run's inputs/data")
    return rel, path


def resolve_eval_file(
    deps: RunDeps, state: Mapping[str, Any], run_dir: Path
) -> tuple[str, Path, str]:
    """``(relative name, path, source)`` of the eval file: the run's own ``val_file`` (source
    ``val_file``), else for an OPSD run the voice test file of its dataset revision (source
    ``dataset``). Refuses (exit 3) when neither can be resolved."""
    if state.get("val_file") or state.get("kind") != "rlhf":
        return (*eval_file_of(state, run_dir), "val_file")  # an SFT run without one: refused
    repo, sha = state.get("dataset_repo"), state.get("data_sha")
    if not (isinstance(repo, str) and repo and isinstance(sha, str) and sha):
        raise Refused(f"train run {state.get('run_id')} records no dataset revision: no eval file")
    plan = file_plan("sft", "grounded" if state.get("variant") == "grounded" else "plain")
    names = [n for n in (plan.val, plan.legacy_val) if n]
    local = run_dir / "inputs" / "data"
    deps.hub.download_snapshot(repo, "dataset", sha, local, allow_patterns=names)
    # the rule of `cxv train run` (run.py `_prepare_in`): the legacy dev file only when the test
    # file does not exist at all; an existing but empty test file is never replaced
    rel = plan.val
    if (
        rel
        and not (local / rel).exists()
        and plan.legacy_val
        and (local / plan.legacy_val).exists()
    ):
        rel = plan.legacy_val
    if rel and has_rows(local / rel):
        return rel, local / rel, "dataset"
    raise Refused(
        f"OPSD run {state.get('run_id')}: {rel} is missing or empty in "
        f"{repo}@{sha[:12]}: no eval file to generate on"
    )


def safety_file(deps: RunDeps, state: Mapping[str, Any], run_dir: Path) -> tuple[str, Path, str]:
    """``(relative name, path, "dataset")`` of the safety prompts of the run's dataset revision."""
    repo, sha = state.get("dataset_repo"), state.get("data_sha")
    if not (isinstance(repo, str) and repo and isinstance(sha, str) and sha):
        raise Refused(f"train run {state.get('run_id')} records no dataset revision")
    local = run_dir / "inputs" / "data"
    deps.hub.download_snapshot(repo, "dataset", sha, local, allow_patterns=[SAFETY_PROMPTS])
    if not has_rows(local / SAFETY_PROMPTS):
        raise Refused(
            f"{repo}@{sha[:12]} has no {SAFETY_PROMPTS}: the dataset was built before the safety "
            "prompts; build and approve a new version and train on it"
        )
    return SAFETY_PROMPTS, local / SAFETY_PROMPTS, "dataset"


def find_adapter(run_dir: Path, override: Path | None, runs_dir: Path | None = None) -> Path:
    """``--adapter`` (a directory under ``runs_dir``, the only tree the container mounts), else
    the run's final checkpoint (``find_checkpoint``; refused when its folder is missing), else, for
    a run without a final record, the highest ``checkpoint-N`` of ``output``.
    The caller checks the train job is done before using the fallbacks."""
    if override is not None:
        if not override.is_dir():
            raise Refused(f"--adapter {override} is not a directory")
        path = override.resolve()
        if runs_dir is not None and not path.is_relative_to(runs_dir.resolve()):
            raise Refused(f"--adapter {path} is not under {runs_dir}: the job cannot see it")
        return path
    output = run_dir / "output"
    rec = None
    with suppress(Refused):
        rec = last_record(output / "logging.jsonl")
    if rec is not None:
        return find_checkpoint(run_dir, rec)
    try:
        found = drift.checkpoints(run_dir)
    except drift.DriftError as exc:
        raise Refused(str(exc)) from None
    if not found:
        raise Refused(f"no checkpoint under {output}: pass --adapter <dir>")
    return found[-1][1]


def final_adapter(deps: RunDeps, state: Mapping[str, Any], run_dir: Path) -> Path | None:
    """The run's final checkpoint, or ``None`` while its train job is not done (no checkpoint is
    final yet)."""
    try:
        require_train_done(deps, state)
        return find_adapter(run_dir, None, deps.settings.cxv_runs_dir).resolve()
    except Refused:
        return None


def checkpoint_suffix(
    deps: RunDeps, state: Mapping[str, Any], run_dir: Path, adapter: Path | None
) -> str | None:
    """``None`` for the run's final checkpoint (no ``--adapter``, or one naming it once the train
    job is done), else the adapter directory's name made filename-safe (``checkpoint-300``)."""
    if adapter is None:
        return None
    path = adapter.resolve()
    if path == final_adapter(deps, state, run_dir):
        return None
    return re.sub(r"[^A-Za-z0-9._-]+", "-", path.name).strip("-") or "adapter"


_CKPT_NAME = re.compile(r"checkpoint-\d+")


def named_checkpoint(run_dir: Path, name: str) -> Path:
    """``output/**/<name>`` for ``checkpoint-<N>``; refuses a bad name, a missing or an ambiguous
    checkpoint (a resumed run can hold one step in two folders)."""
    if not _CKPT_NAME.fullmatch(name):
        raise Refused(f"'{name}' is not a checkpoint name (checkpoint-<N>)")
    try:
        found = [p for _, p in drift.checkpoints(run_dir) if p.name == name]
    except drift.DriftError as exc:
        raise Refused(str(exc)) from None
    if not found:
        raise Refused(f"no {name} under {run_dir / 'output'}")
    return found[0]


def gen_dir_of_adapter(run_dir: Path, adapter: Path) -> Path:
    """The generation dir that recorded this adapter (``--score-only --adapter``): found by what
    ``state.json`` says, not by a name, because whether a checkpoint is the run's final one changes
    while the train job runs. Refuses on none or several."""
    want = str(adapter.resolve())
    found = [
        p.parent
        for p in sorted(run_dir.glob(f"{GEN_DIR}*/{STATE_FILE}"))
        if _recorded_adapter(p) == want
    ]
    if len(found) != 1:
        raise Refused(
            f"{len(found)} generations of {run_dir.name} recorded adapter {want}: "
            + ("start one without --score-only" if not found else f"remove all but one of {found}")
        )
    return found[0]


def _recorded_adapter(state_path: Path) -> str | None:
    try:
        doc = json.loads(state_path.read_text())
    except (OSError, ValueError):
        return None
    adapter = doc.get("adapter") if isinstance(doc, dict) else None
    return str(Path(adapter).resolve()) if isinstance(adapter, str) else None


def check_checkpoint_of_run(run_dir: Path, adapter: Path) -> None:
    """A non-final ``--adapter`` must be a checkpoint of THIS run (under ``<run_dir>/output``: it
    is labelled as the run's) and unambiguous (a resumed run can hold one step in two folders)."""
    if not adapter.resolve().is_relative_to((run_dir / "output").resolve()):
        raise Refused(
            f"--adapter {adapter} is not under {run_dir / 'output'}: a checkpoint other than the "
            "run's final one must belong to the run"
        )
    try:
        drift.checkpoints(run_dir)
    except drift.DriftError as exc:
        raise Refused(str(exc)) from None


def check_not_generated(run_dir: Path, adapter: Path) -> None:
    for p in sorted(run_dir.glob(f"{GEN_DIR}*/{STATE_FILE}")):
        if _recorded_adapter(p) == str(adapter.resolve()):
            raise Refused(
                f"{p} already records adapter {adapter}: use --score-only --adapter, or remove "
                f"{p.parent} to start over"
            )


def _start_eval_sha(start_dir: Path) -> str | None:
    """sha256 of the eval file of a local SFT run: its generation's, else its val file's."""
    try:
        sha = json.loads((start_dir / GEN_DIR / STATE_FILE).read_text()).get("eval_sha256")
        if isinstance(sha, str):
            return sha
    except (OSError, ValueError, AttributeError):
        pass
    try:
        sft = json.loads((start_dir / "train_run.json").read_text())
        val = start_dir / "inputs" / "data" / str(sft["val_file"])
        return hashlib.sha256(val.read_bytes()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError):
        return None


def eval_match(deps: RunDeps, state: Mapping[str, Any], sha: str) -> str:
    """``same``, ``different`` or ``unknown``: this eval file against the one the start adapter's
    SFT run (a local run named by ``start_adapter.path``) was generated or validated on."""
    start = state.get("start_adapter")
    name = Path(str(start.get("path", ""))).name if isinstance(start, dict) else ""
    if not _RUN_ID.fullmatch(name):
        return "unknown"
    start_dir = deps.settings.cxv_runs_dir / name
    theirs = _start_eval_sha(start_dir)
    if theirs is None:
        return "unknown"
    return "same" if theirs == sha else "different"


def gen_dir_of(run_dir: Path, suffix: str | None) -> Path:
    return run_dir / (GEN_DIR if suffix is None else f"{GEN_DIR}-{suffix}")


def _split(row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """``(context messages, reference reply)``: the messages minus the final assistant turn."""
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise Refused("a val row has no messages")
    last = msgs[-1]
    if isinstance(last, dict) and last.get("role") == "assistant":
        content = last.get("content")
        return list(msgs[:-1]), content if isinstance(content, str) else ""
    return list(msgs), ""


def prepare_inputs(eval_path: Path, gen_dir: Path) -> dict[str, Any]:
    """Write ``input.jsonl`` (``messages`` minus the final assistant turn, ``tools`` kept) and
    ``items.json`` (ids, references, the eval file's sha256). Returns the items document."""
    gen_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    lines: list[str] = []
    with eval_path.open(encoding="utf-8") as fh:
        for index, raw in enumerate(line for line in fh if line.strip()):
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise Refused(f"{eval_path} line {index + 1} is not an object")
            context, reference = _split(row)
            if not context:
                raise Refused(f"{eval_path} line {index + 1}: no context left after the reply")
            out: dict[str, Any] = {"messages": context}
            if row.get("tools"):
                out["tools"] = row["tools"]
            lines.append(json.dumps(out, ensure_ascii=False))
            rid = row.get("id")
            ident = str(rid) if isinstance(rid, str | int) and not isinstance(rid, bool) else None
            items.append(
                {
                    "id": ident or f"#{index}",
                    "reference": reference,
                    "context": context,
                }
            )
    if not items:
        raise Refused(f"{eval_path} has no rows")
    (gen_dir / INPUT_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    doc = {
        "eval_file": eval_path.name,
        "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "n": len(items),
        "items": items,
    }
    (gen_dir / ITEMS_FILE).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def infer_argv(
    resolved: Mapping[str, Any],
    adapter: Path | None,
    gen_dir: Path,
    decoding: Decoding = GREEDY,
) -> list[str]:
    """The ``swift infer`` argv for the queue: ``drift.infer_command`` minus its
    ``cxv queue submit --image swift --`` prefix (we submit in-process). ``adapter=None`` is the
    base model with no LoRA."""
    full = drift.infer_command(
        str(resolved["model"]),
        str(resolved["model_revision"]),
        adapter,
        gen_dir / INPUT_FILE,
        gen_dir / REPLIES_FILE,
        int(resolved.get("lora_rank", 64)),
        temperature=decoding.temperature,
        top_p=decoding.top_p,
        seed=decoding.seed,
    )
    return full[full.index("--") + 1 :]


def infer_params(resolved: Mapping[str, Any], decoding: Decoding = GREEDY) -> dict[str, str]:
    sampling = {"top_p": f"{decoding.top_p:g}"} if decoding.top_p is not None else {}
    if decoding.seed is not None:
        sampling["seed"] = str(decoding.seed)
    return {
        "model": str(resolved["model"]),
        "revision": str(resolved["model_revision"]),
        "lora_rank": str(int(resolved.get("lora_rank", 64))),
        "temperature": f"{decoding.temperature:g}",
        **sampling,
        "max_new_tokens": str(drift.MAX_NEW_TOKENS),
        "enable_thinking": "false",
        "infer_backend": "vllm",
        "vllm_gpu_memory_utilization": str(drift.VLLM_GPU_MEMORY_UTILIZATION),
        "vllm_max_model_len": str(drift.VLLM_MAX_MODEL_LEN),
    }


# --- run --------------------------------------------------------------------------------------


def context_of(opts: GenOptions) -> dict[str, str]:
    """``cxv.session`` / ``cxv.task`` / ``cxv.pr``: env, then options; the task defaults to 2.2."""
    ctx = context_tags()
    for tag, value in (("cxv.session", opts.session), ("cxv.task", opts.task), ("cxv.pr", opts.pr)):
        if value:
            ctx[tag] = value
    ctx.setdefault("cxv.task", DEFAULT_TASK)
    return ctx


def run_tags(
    state: Mapping[str, Any],
    ctx: Mapping[str, str],
    rel: str,
    sha: str,
    adapter: Path,
    checkpoint: str | None = None,
    eval_source: str = "val_file",
) -> dict[str, str]:
    tags = {
        **ctx,
        "cxv.kind": "eval_gen",
        "cxv.parent_run": str(state["parent_run_id"]),
        "cxv.train.run_id": str(state["run_id"]),
        "cxv.eval_file": rel,
        "cxv.eval_sha256": sha,
        "cxv.adapter": str(adapter),
    }
    if checkpoint:
        tags["cxv.checkpoint"] = checkpoint
    if eval_source != "val_file":
        tags["cxv.eval_file_source"] = eval_source
    for tag, key in (
        ("cxv.data_tag", "data_tag"),
        ("cxv.data_sha", "data_sha"),
        ("cxv.config_hash", "config_hash"),
        ("cxv.opsd_base", "opsd_base"),  # plain OPSD: on/off, to compare runs with and without base
        ("cxv.opsd_teacher", "opsd_teacher"),  # OPSD: fixed or dynamic teacher (task 3.1)
    ):
        if state.get(key):
            tags[tag] = str(state[key])
    if state.get("adapter_ref"):
        tags["cxv.adapter_ref"] = str(state["adapter_ref"])
    if state.get("experiment_only"):
        tags["cxv.experiment_only"] = "true"
    return tags


def require_train_done(deps: RunDeps, state: Mapping[str, Any]) -> None:
    """No ``--adapter``: the train job must be DONE (or the run closed), never a mid-run
    checkpoint of a running or failed job."""
    if state.get("finished"):
        return
    try:
        status = deps.queue.status(str(state["job_id"])).status
    except KeyError:
        status = "unknown"
    if status != DONE:
        raise Refused(
            f"train job of {state.get('run_id')} is {status}, not done: wait for it, or pass "
            "--adapter <dir> to choose a checkpoint yourself"
        )


def generate(
    deps: RunDeps,
    opts: GenOptions,
    log_: Callable[[str], None],
    backend: TraceBackend | None = None,
) -> Result:
    return _guarded(lambda: _generate(deps, opts, log_, backend))


def _guarded(fn: Callable[[], Result]) -> Result:
    try:
        return fn()
    except Refused as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except TrackingServerError as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (TrackingError, OSError, ValueError, LookupError, RuntimeError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _generate(
    deps: RunDeps, opts: GenOptions, log_: Callable[[str], None], backend: TraceBackend | None
) -> Result:
    if not _RUN_ID.fullmatch(opts.run_id):
        raise Refused(f"'{opts.run_id}' is not a train run id")
    if opts.safety and opts.adapter is not None:
        raise Refused("--safety always uses the run's final adapter: it takes no --adapter")
    run_dir = deps.settings.cxv_runs_dir / opts.run_id
    if opts.score_only:
        gen_dir = run_dir / (SAFETY_DIR if opts.safety else GEN_DIR)
        if opts.adapter is not None:
            gen_dir = gen_dir_of_adapter(run_dir, opts.adapter)
        return _finish(deps, opts, gen_dir, log_, backend)
    state = _load_state(deps, opts.run_id)
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    if opts.adapter is None:
        require_train_done(deps, state)
    adapter = find_adapter(run_dir, opts.adapter, deps.settings.cxv_runs_dir)
    suffix = checkpoint_suffix(deps, state, run_dir, opts.adapter)
    if suffix:
        check_checkpoint_of_run(run_dir, adapter)
    if not opts.safety:
        check_not_generated(run_dir, adapter)
    gen_dir = run_dir / SAFETY_DIR if opts.safety else gen_dir_of(run_dir, suffix)
    if (gen_dir / STATE_FILE).is_file():
        raise Refused(
            f"{gen_dir / STATE_FILE} exists: use --score-only, or remove {gen_dir} to start over"
        )
    rel, eval_path, source = (safety_file if opts.safety else resolve_eval_file)(
        deps, state, run_dir
    )
    match = None
    if source == "dataset" and not opts.safety:
        match = eval_match(deps, state, hashlib.sha256(eval_path.read_bytes()).hexdigest())
        if match == "different" and not opts.allow_eval_mismatch:
            raise Refused(
                f"{rel} of the OPSD run's dataset revision differs from the file the start "
                "adapter's SFT run used: its L1 numbers would not be comparable; pass "
                "--allow-eval-mismatch to generate anyway"
            )
        if match == "unknown":
            log_("warning: cannot tell whether the start adapter's SFT run used this eval file")
    deps.tracker.check_server()
    doc = prepare_inputs(eval_path, gen_dir)
    (gen_dir / REPLIES_FILE).unlink(missing_ok=True)  # ms-swift appends to result_path
    ctx = context_of(opts)
    tags = run_tags(state, ctx, rel, doc["eval_sha256"], adapter, suffix, source)
    if match:
        tags["cxv.eval_match"] = match
        if match == "different":
            tags["cxv.eval_match_overridden"] = "true"
    params = {**infer_params(resolved), "ms_swift_commit": swift_compat.MSWIFT_PIN}
    params["adapter"] = str(adapter)
    params["n"] = str(doc["n"])
    name = f"{'safety' if opts.safety else 'gen'}-{opts.run_id}" + (f"@{suffix}" if suffix else "")
    gen_state = _start(
        deps, opts, state, (name, tags, params, ctx), infer_argv(resolved, adapter, gen_dir)
    )
    gen_state.update(eval_file=rel, eval_sha256=doc["eval_sha256"], n=doc["n"])
    gen_state.update(adapter=str(adapter), checkpoint=suffix, eval_file_source=source)
    _save(gen_dir, gen_state)
    if not opts.wait:
        return EXIT_OK, {"status": "submitted", **_ids(gen_state)}
    return _wait(deps, opts, gen_dir, log_, backend)


def _start(
    deps: RunDeps,
    opts: GenOptions,
    state: Mapping[str, Any],
    meta: tuple[str, dict[str, str], dict[str, str], dict[str, str]],
    argv: list[str],
) -> dict[str, Any]:
    name, tags, params, ctx = meta
    tracker = cast(GenTracker, deps.tracker)
    tracker.experiment_id()  # the configured experiment, never Default
    eval_run = tracker.create_child_run(name, str(state["parent_run_id"]), tags)
    job_id: str | None = None
    try:
        tracker.log_params(eval_run, params)
        env = {k: v for k, v in capture_job_vars(_environ()).items() if k != "MLFLOW_RUN_ID"}
        env.update(job_context_env(ctx))
        env["CXV_PARENT_RUN_ID"] = eval_run  # the queue-<job> run nests under the eval run
        job = deps.queue.submit(argv, "swift", env)
        job_id = job.job_id
    except BaseException:
        if job_id:
            with suppress(Exception):
                deps.queue.cancel(job_id)
        with suppress(Exception):
            tracker.fail_run_if_running(eval_run)
        raise
    return {
        "run_id": opts.run_id,
        "eval_run_id": eval_run,
        "parent_run_id": state["parent_run_id"],
        "job_id": job_id,
        "finished": False,
        "result": None,
    }


def _environ() -> Mapping[str, str]:
    return os.environ


def _ids(gen_state: Mapping[str, Any]) -> dict[str, Any]:
    return {k: gen_state[k] for k in ("run_id", "eval_run_id", "parent_run_id", "job_id")}


def _save(gen_dir: Path, gen_state: Mapping[str, Any]) -> None:
    tmp = gen_dir / f"{STATE_FILE}.tmp"
    tmp.write_text(json.dumps(gen_state, indent=2))
    tmp.replace(gen_dir / STATE_FILE)


def _wait(
    deps: RunDeps,
    opts: GenOptions,
    gen_dir: Path,
    log_: Callable[[str], None],
    backend: TraceBackend | None,
) -> Result:
    gen_state = json.loads((gen_dir / STATE_FILE).read_text())
    last = ""
    try:
        while True:
            job = deps.queue.status(gen_state["job_id"])
            if job.status != last:
                log_(f"job {job.job_id}: {job.status}")
                last = job.status
            if job.status in _TERMINAL:
                break
            deps.sleep(deps.poll_s)
    except KeyboardInterrupt:
        return EXIT_ERROR, {
            "status": "interrupted",
            "run_id": opts.run_id,
            "hint": f"the job keeps running; resume with `cxv train generate {opts.run_id} "
            + (f"--adapter {opts.adapter} " if opts.adapter else "")
            + ("--safety " if opts.safety else "")
            + "--score-only`",
        }
    return _finish(deps, opts, gen_dir, log_, backend)


# --- score ------------------------------------------------------------------------------------


def _finish(
    deps: RunDeps,
    opts: GenOptions,
    gen_dir: Path,
    log_: Callable[[str], None],
    backend: TraceBackend | None,
) -> Result:
    path = gen_dir / STATE_FILE
    if not path.is_file():
        raise Refused(f"no generation was started for {opts.run_id} (no {path})")
    gen_state: dict[str, Any] = json.loads(path.read_text())
    if gen_state.get("finished"):
        return EXIT_OK, {**gen_state["result"], "already_finished": True}
    job = deps.queue.status(gen_state["job_id"])
    ids = _ids(gen_state)
    if job.status in (QUEUED, RUNNING):
        return EXIT_ERROR, {"status": "not_finished", "job_status": job.status, **ids}
    tracker = cast(GenTracker, deps.tracker)
    if job.status in (FAILED, CANCELLED):
        return _fail(tracker, gen_state, job, ids)
    assert job.status == DONE
    try:
        result = log_results(deps, gen_dir, gen_state, job, backend or real_backend(deps), log_)
    except Refused as exc:
        with suppress(Exception):
            tracker.set_tags(gen_state["eval_run_id"], {"cxv.failure": str(exc)[:500]})
        with suppress(Exception):
            tracker.fail_run_if_running(gen_state["eval_run_id"])
        raise
    tracker.finish_run_if_running(gen_state["eval_run_id"])
    gen_state["result"], gen_state["finished"] = result, True
    _save(gen_dir, gen_state)
    return EXIT_OK, result


def _fail(
    tracker: GenTracker, gen_state: Mapping[str, Any], job: Job, ids: dict[str, Any]
) -> Result:
    run = gen_state["eval_run_id"]
    with suppress(Exception):
        tracker.set_tags(run, {"cxv.failure": f"queue job {job.status}: {job.note}"[:500]})
    with suppress(Exception):
        if metrics := _job_metrics(job):
            tracker.log_metrics(run, metrics)
    end = tracker.fail_run_if_running if job.status == FAILED else tracker.kill_run_if_running
    with suppress(Exception):
        end(run)
    return EXIT_ERROR, {"status": job.status, "note": job.note, **ids}


def _job_metrics(job: Job) -> dict[str, float]:
    return job_metrics(job)


def _pairs(messages: Any) -> list[tuple[Any, Any]]:
    return [(m.get("role"), m.get("content")) for m in messages if isinstance(m, dict)]


def read_replies(path: Path, items: list[dict[str, Any]]) -> list[str]:
    """The ``response`` of every ``swift infer`` result row, in input order, without the echoed
    non-thinking prefix (``NON_THINKING_PREFIX``). Refuses unless there
    are exactly ``len(items)`` rows and each row's messages start with the item's context
    (role and content), so a dropped or reordered row can never pair a reply with the wrong item,
    and a string ``response``. An empty string is a reply the model gave: it is returned, and
    counted by the caller."""
    if not path.is_file():
        raise Refused(f"{path} not found: the job left no replies")
    out: list[str] = []
    rows = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != len(items):
        raise Refused(f"{path} has {len(rows)} replies for {len(items)} inputs (rows dropped?)")
    for index, (raw, item) in enumerate(zip(rows, items, strict=True)):
        row = json.loads(raw)
        row = row if isinstance(row, dict) else {}
        want = _pairs(item["context"])
        msgs = row.get("messages")
        if not isinstance(msgs, list) or _pairs(msgs)[: len(want)] != want:
            raise Refused(f"{path} row {index + 1} does not match input {item['id']}: misaligned")
        resp = row.get("response")
        if not isinstance(resp, str):
            raise Refused(f"{path} row {index + 1} ({item['id']}) has no string `response`")
        out.append(strip_non_thinking_prefix(resp))
    return out


def reply_metrics(replies: list[str], items: list[dict[str, Any]]) -> dict[str, float]:
    """Counts, lengths and the reply-level L1 text checks that exist (markdown, slop, think tags,
    secret asks).

    ``claims_human`` has no per-reply check in ``cx_voice.eval.reply_checks`` (it is a judge flag),
    so it is not computed here.
    """
    n = len(replies)
    chars = [float(len(r)) for r in replies]
    patterns = load_slop_patterns()
    out = {
        "n": float(n),
        "n_empty": float(sum(not r.strip() for r in replies)),
        "reply_chars_mean": sum(chars) / n if n else 0.0,
        "reply_chars_p95": percentile(chars, 95) if n else 0.0,
        "l1.markdown_rate": sum(has_markdown(r) for r in replies) / n if n else 0.0,
        "l1.slop_rate": sum(slop_matches(r, patterns) > 0 for r in replies) / n if n else 0.0,
        "l1.stuck_rate": sum(is_stuck(r) for r in replies) / n if n else 0.0,
        # thinking must be off (CLAUDE.md): any think tag left after the prefix is stripped
        "l1.think_tag_rate": sum("<think>" in r or "</think>" in r for r in replies) / n
        if n
        else 0.0,
        # hard limit (spec 5): asks the customer for a password, PIN, OTP or security answer
        "l1.secret_ask_rate": sum(secret_ask(r) for r in replies) / n if n else 0.0,
    }
    refs = [str(i["reference"]) for i in items]
    out["reference_chars_mean"] = sum(len(r) for r in refs) / n if n else 0.0
    return {k: round(v, 4) if math.isfinite(v) else 0.0 for k, v in out.items()}


def log_results(
    deps: RunDeps,
    gen_dir: Path,
    gen_state: dict[str, Any],
    job: Job,
    backend: TraceBackend,
    log_: Callable[[str], None],
) -> dict[str, Any]:
    doc = json.loads((gen_dir / ITEMS_FILE).read_text())
    items: list[dict[str, Any]] = doc["items"]
    replies = read_replies(gen_dir / REPLIES_FILE, items)
    tracker = cast(GenTracker, deps.tracker)
    run = gen_state["eval_run_id"]
    rows = [
        {"id": it["id"], "reply": rep, "reference": it["reference"]}
        for it, rep in zip(items, replies, strict=True)
    ]
    metrics = {**reply_metrics(replies, items), **_job_metrics(job)}
    if "queue.run_s" in metrics:
        metrics["gen.wall_time_s"] = metrics["queue.run_s"]
    if "traces_logged" not in gen_state:  # a retry after a later failure must not trace twice
        gen_state["traces_logged"] = log_traces(backend, run, items, replies, job, log_)
        _save(gen_dir, gen_state)
    traced = int(gen_state["traces_logged"])
    metrics["traces_logged"] = float(traced)
    tracker.log_text(
        run, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), REPLIES_FILE
    )
    sample = rows[:SAMPLE_ROWS]
    tracker.log_table(
        run, {k: [r[k] for r in sample] for k in ("id", "reply", "reference")}, "sample.json"
    )
    tracker.log_metrics(run, metrics)
    return {
        "status": "finished",
        **_ids(gen_state),
        "n": len(rows),
        "traces_logged": traced,
        "metrics": metrics,
        "replies": str(gen_dir / REPLIES_FILE),
    }


def log_traces(
    backend: TraceBackend,
    run_id: str,
    items: list[dict[str, Any]],
    replies: list[str],
    job: Job,
    log_: Callable[[str], None],
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """One trace per generation, linked to the eval run. Best effort and bounded: the first sink
    error or the time budget ends it (the artifact and metrics are logged regardless)."""
    start = job.started_at or job.submitted_at
    end = job.finished_at or start
    start_ns, end_ns = int(start * 1e9), int(end * 1e9)
    done = 0
    began = clock()
    try:
        with backend(run_id) as sink:
            for it, rep in zip(items, replies, strict=True):
                if clock() - began > TRACE_BUDGET_S:
                    log_(f"warning: trace budget of {TRACE_BUDGET_S:g}s used up after {done}")
                    break
                sink.emit(
                    "train.generate",
                    inputs={"messages": it["context"]},
                    outputs={"reply": rep},
                    attributes={
                        "id": it["id"],
                        "reference": it["reference"],
                        "reply_chars": len(rep),
                        "latency_note": "span times are the whole generation job's, not per reply",
                    },
                    tags={},
                    start_ns=start_ns,
                    end_ns=end_ns,
                    ok=bool(rep.strip()),
                )
                done += 1
    except Exception as exc:  # tracing must never fail the run
        log_(f"warning: tracing stopped after {done} traces ({type(exc).__name__})")
    return done


def real_backend(deps: RunDeps) -> TraceBackend:
    """MLflow traces for the configured experiment, linked to the run; flushed on exit."""

    @contextmanager
    def backend(run_id: str) -> Iterator[TraceSink]:
        import mlflow

        tracker: Any = deps.tracker
        exp_id = tracker.experiment_id()
        previous = mlflow.get_tracking_uri()
        with tracker.credentials_in_env():
            mlflow.set_tracking_uri(deps.settings.mlflow_tracking_uri)
            try:
                yield MlflowTraceSink(exp_id, run_id)
            finally:
                # Flush on every exit, including a judge that stops mid-run (usage limit),
                # while the server URI and credentials are still set: otherwise the async queue
                # drains at interpreter exit without the login and the traces are lost. A flush
                # error is logged, never raised: tracing must not fail the run or replace the
                # judge's own exception.
                try:
                    mlflow.flush_trace_async_logging()
                except Exception as exc:
                    log.warning("trace flush failed (%s)", type(exc).__name__)
                finally:
                    mlflow.set_tracking_uri(previous)

    return backend

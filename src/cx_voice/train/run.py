"""``cxv train run`` and ``cxv train finish`` (task 2.1; spec 1 and 3.3; FR-T1, FR-T2, FR-T5).

The logic lives here with injectable dependencies (Hub, tracker, queue, clock, git and image
lookups); ``cx_voice.cli`` only wires the real ones. Nothing here imports ``swift``: training is
``swift sft|rlhf <resolved.yaml>`` queued in the ``swift`` image.

ms-swift facts at the pinned commit ``93e0f54`` this module relies on:

* ``swift sft|rlhf <file.yaml>`` takes the YAML positionally (``swift/cli/main.py:38-71``).
* The HF ``MLflowCallback`` resumes the run named by env ``MLFLOW_RUN_ID`` and logs every
  ``TrainingArguments`` field as a param into it (transformers ``integration_utils.py:1342``,
  ``:1367-1400``). MLflow params are immutable, so our own config params go on the PARENT run and
  the child run is left to ms-swift.
* ms-swift always saves the last step (``swift/trainers/patcher.py:66-71``) and, on finish, appends
  to ``<output_dir>/logging.jsonl`` a record with ``last_model_checkpoint``,
  ``best_model_checkpoint``, ``best_metric``, ``global_step``, ``log_history`` and ``memory``
  (``swift/pipelines/train/sft.py:212-235``). Checkpoint dirs are ``checkpoint-<step>``
  (``swift/trainers/mixin.py:626``).
* A non-empty ``val_dataset`` forces ``split_dataset_ratio=0``
  (``swift/arguments/base_args/data_args.py:129-135``); ``add_version`` defaults to true
  (``swift/arguments/sft_args.py:162``); ``logging_dir`` defaults to ``<output_dir>/runs``
  (``sft_args.py:398-401``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml

from cx_voice.common.config import (
    DataConfig,
    load_data_config,
    load_gates,
    load_yaml,
    run_config_hash,
)
from cx_voice.common.env import CONTEXT_ENV, Settings, context_tags
from cx_voice.common.hub import RepoType
from cx_voice.common.lineage import LineageRecord
from cx_voice.common.swift_config import check_swift_config
from cx_voice.common.tracking import TrackingError, TrackingServerError
from cx_voice.data.cli_ops import config_env
from cx_voice.ops.launcher import docker_prefix, git_state, resolve_image_id
from cx_voice.ops.queue import (
    CANCELLED,
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    TRAIN_PARENT_ENV,
    Job,
    JobQueue,
    fmt_seconds,
)
from cx_voice.train import swift_compat

EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 3
DATASET_VERSION_TAG = "cxv.dataset_version"  # not `dataset_version`: `cxv data approve` searches it
POLL_S = 10.0
DEFAULT_TASK = {"sft": "2.3", "rlhf": "3.1"}
Kind = Literal["sft", "rlhf"]
UNRECORDED = "unrecorded"  # a dataset manifest from before task 3.6 has no `persona`
Result = tuple[int, dict[str, Any]]
Log = Callable[[str], None]
_VERSION = re.compile(r"^v\d+[a-z]?$")  # vN, or vN plus a letter (experiment variant)
_RUN_ID = re.compile(r"^(sft|rlhf)-\d{8}T\d{6}Z-[0-9a-f]{6}$")
_NUMBER = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*(GiB|GB|MiB|MB)?\s*$", re.IGNORECASE)
# args.json and training_args.bin hold host and container paths (output_dir, model_dir);
# lineage.json and resolved.yaml carry the provenance without them. eval_result.jsonl is what
# `swift eval` (cxv eval ifeval) appends to the adapter dir, with host paths.
_PUSH_DROP_FILES = (
    "optimizer.pt",
    "scheduler.pt",
    "args.json",
    "training_args.bin",
    "eval_result.jsonl",
)
_TERMINAL = frozenset({DONE, FAILED, CANCELLED})


class Refused(Exception):  # noqa: N818 - a precondition result (exit 3), not an error
    """A precondition is not met (exit 3)."""

    def __init__(self, message: str, errors: list[str] | None = None) -> None:
        super().__init__(message)
        self.errors = errors


class HubLike(Protocol):
    def list_tags(self, repo_id: str, repo_type: RepoType) -> list[str]: ...
    def resolve_revision(self, repo_id: str, repo_type: RepoType, revision: str) -> str: ...
    def repo_exists(self, repo_id: str, repo_type: RepoType) -> bool: ...
    def read_file(self, repo_id: str, repo_type: RepoType, path: str, revision: str) -> bytes: ...
    def download_snapshot(
        self,
        repo_id: str,
        repo_type: RepoType,
        revision: str,
        local_dir: Path,
        allow_patterns: list[str] | None = None,
    ) -> Path: ...
    def upload_folder(
        self,
        repo_id: str,
        repo_type: RepoType,
        folder: Path,
        message: str,
        path_in_repo: str | None = None,
    ) -> str: ...


class TrackerLike(Protocol):
    def check_server(self, timeout_s: int = 10) -> None: ...
    def experiment_id(self) -> str: ...
    def create_child_run(
        self, name: str, parent_run_id: str | None = None, tags: Mapping[str, str] | None = None
    ) -> str: ...
    def log_config(self, run_id: str, config: Mapping[str, Any], config_hash: str) -> None: ...
    def log_lineage(self, run_id: str, lineage: LineageRecord) -> None: ...
    def log_dataset_input(
        self, run_id: str, name: str, digest: str, source_uri: str, *, context: str = "training"
    ) -> None: ...
    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None: ...
    def log_metrics(self, run_id: str, metrics: Mapping[str, float], step: int = 0) -> None: ...
    def log_text(self, run_id: str, text: str, artifact_file: str) -> None: ...
    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None: ...
    def find_run_by_tag(self, key: str, value: str) -> str | None: ...
    def get_run_tags(self, run_id: str) -> dict[str, str]: ...
    def fail_run_if_running(self, run_id: str) -> bool: ...
    def kill_run_if_running(self, run_id: str) -> bool: ...
    def finish_run_if_running(self, run_id: str) -> bool: ...


@dataclass(frozen=True)
class RunOptions:
    swift_yaml: Path
    data: str
    adapter: str | None = None
    dry_run: bool = False
    max_steps: int | None = None
    push: bool = True
    wait: bool = True
    allow_unapproved: bool = False
    session: str | None = None
    task: str | None = None
    pr: str | None = None
    val_subset: int | None = None
    """Mid-training evals on N seeded rows of the SFT val/test file (monitoring only)."""
    max_seconds: float | None = None
    """Queue run-time limit: the worker stops the job after this many seconds (timed_out)."""
    overrides: tuple[str, ...] = ()
    """``key=value`` overrides of the swift YAML (``--set``); see ``parse_overrides``."""
    sweep: str | None = None
    """Tag ``cxv.sweep`` on both runs (e.g. ``r1``)."""
    sweep_arm: str | None = None
    """Tag ``cxv.sweep_arm`` on both runs (the arm within the sweep, e.g. ``r1a``)."""
    no_base: bool = False
    """Leave ``opsd/base.jsonl`` out of a plain OPSD run (3.1); refused for SFT, grounded."""


@dataclass
class RunDeps:
    settings: Settings
    hub: HubLike
    tracker: TrackerLike
    queue: JobQueue
    repo: Path
    data_config: Path
    base_name: str
    grounded_data_config: Path | None = None
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    sleep: Callable[[float], None] = time.sleep
    token: Callable[[], str] = lambda: secrets.token_hex(3)
    git: Callable[[Path], tuple[str, bool]] = git_state
    image_id: Callable[[], str] = lambda: _image_id()
    poll_s: float = POLL_S

    def data_config_for(self, variant: str) -> Path:
        """Data config whose hash goes into ``config_hash``: by variant (grounded or plain)."""
        if variant == "grounded" and self.grounded_data_config is not None:
            return self.grounded_data_config
        return self.data_config

    @property
    def model_repo(self) -> str:
        return f"{self.settings.hf_org}/cx-voice-{self.base_name}"


@dataclass(frozen=True)
class DataConfigChoice:
    """The data config whose hash goes into the run's ``config_hash`` (task 1.6)."""

    path: Path
    config: DataConfig
    matched: bool
    """``True``: its ``data_config_hash`` equals the dataset manifest's ``config_hash`` (the config
    that built the dataset). ``False``: no repo config matched (or the manifest has no hash), so
    the variant default was used, as before."""


def choose_data_config(
    deps: RunDeps, variant: str, dataset_hash: str | None, env: Mapping[str, str]
) -> DataConfigChoice:
    """The repo data config that built the dataset: the one whose ``data_config_hash`` (with
    ``env``) is the manifest's ``config_hash``. The variant default is tried first, then
    ``configs/data/*.yaml`` in name order; a config that does not load is skipped. Without a
    match (or a hash) the variant default is used and ``matched`` is ``False``."""
    from cx_voice.data.format import data_config_hash  # format imports cx_voice.train

    default = deps.data_config_for(variant)
    fallback = load_data_config(default, env=env)
    if not dataset_hash:
        return DataConfigChoice(default, fallback, False)
    if data_config_hash(fallback) == dataset_hash:
        return DataConfigChoice(default, fallback, True)
    for path in sorted((deps.repo / "configs" / "data").glob("*.yaml")):
        if path.resolve() == default.resolve():
            continue
        try:
            cfg = load_data_config(path, env=env)
        except Exception:  # an unrelated config that does not validate cannot have built it
            continue
        if data_config_hash(cfg) == dataset_hash:
            return DataConfigChoice(path, cfg, True)
    return DataConfigChoice(default, fallback, False)


def _repo_rel(repo: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return str(path)


def _image_id() -> str:
    """Image id of the swift image, ``unknown`` if docker cannot be asked."""
    try:
        return resolve_image_id(docker_prefix(os.environ), "swift")
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class FilePlan:
    dataset: tuple[str, ...]
    val: str | None
    legacy_val: str | None = None
    """Pre-1.6 name of the val file (``dev.jsonl``), used only when the revision has no ``val``."""
    optional: tuple[str, ...] = ()
    """Train files added to ``dataset`` when the revision has rows in them (task 3.2:
    ``sft/base.jsonl``, the xLAM tool rows); missing or empty: left out, with a note."""


@dataclass(frozen=True)
class DatasetStatus:
    repo: str
    version: str
    sha: str
    approved: bool  # the true approval state (Hub tags + MLflow tag), whatever the flag says
    partial: bool | None  # None: the manifest does not say
    config_hash: str | None = None  # data config hash recorded in the dataset manifest
    persona: dict[str, str] | None = None  # manifest `persona` (task 3.6): version, sha256


@dataclass(frozen=True)
class AdapterRef:
    path: str
    revision: str
    sha: str
    clean: bool = True  # its lineage.json says approved, not partial, not experiment-only
    partial: bool | None = None

    def as_json(self, repo: str) -> dict[str, Any]:
        return {"repo": repo, "path": self.path, "revision": self.revision, "sha": self.sha}


@dataclass(frozen=True)
class Provenance:
    """What the run's tags say about its data: drives the promotion guard."""

    experiment_only: bool
    dataset_approved: bool
    partial: bool | None
    reasons: tuple[str, ...] = ()


@dataclass
class Prepared:
    run_id: str
    kind: Kind
    variant: str
    run_dir: Path
    resolved: dict[str, Any]
    config_hash: str
    lineage: LineageRecord
    status: DatasetStatus
    files: list[str]
    injected: list[str]
    val_note: str | None
    train_files: list[str]
    """Dataset-relative files in ``dataset`` (task 3.2: ``sft/base.jsonl`` when it has rows)."""
    data_note: str | None
    val_file: str | None
    val_legacy: bool
    adapter_sha: str | None
    original_yaml: str
    prov: Provenance
    start_adapter: dict[str, Any] | None
    val_subset: dict[str, Any] | None = None  # the record kept in train_run.json
    val_subset_doc: dict[str, Any] | None = None  # the record plus the row ids (artifact)
    tags: dict[str, str] = field(default_factory=dict)
    overrides: dict[str, Any] = field(default_factory=dict)  # --set, applied to resolved.yaml
    teacher_adapter: dict[str, Any] | None = None
    """Fixed-teacher OPSD (3.1): the frozen teacher's adapter, always the start adapter."""
    data_config: str | None = None
    """Repo-relative data config hashed into ``config_hash`` (task 1.6)."""
    data_config_matched: bool | None = None
    """Its hash equals the dataset manifest's ``config_hash`` (it built the dataset)."""


# --- planning ---------------------------------------------------------------------------------


def kind_of(cfg: Mapping[str, Any]) -> Kind:
    return "rlhf" if cfg.get("rlhf_type") else "sft"


def variant_of(swift_yaml: Path) -> str:
    return "grounded" if swift_yaml.stem.endswith("-grounded") else "plain"


MIXED_BASE_MESSAGE = (
    "plain OPSD with opsd/base.jsonl crashes at the first micro-batch that mixes voice and base "
    f"rows at the pinned ms-swift ({swift_compat.MSWIFT_PIN[:7]}): the GKD helper encodes a "
    "teacher view for every row (swift/rlhf_trainers/gkd_helpers.py:65-76), base rows have "
    "teacher_messages=None (swift/rl_core/data.py:97-98,117) and "
    "swift/rlhf_trainers/utils.py:903 raises. Use --no-base. The refusal lifts on its own when "
    "MSWIFT_PIN changes (src/cx_voice/train/swift_compat.py); bump the pin only after "
    "tests/test_smoke_opsd.py::test_opsd_smoke_mixed_rows passes on the new commit"
)


def file_plan(kind: Kind, variant: str, no_base: bool = False) -> FilePlan:
    """Dataset files to inject (spec 3.3); ``variant`` is ``grounded`` or ``plain``.

    ``no_base`` (plain OPSD only; ``--no-base``) leaves ``opsd/base.jsonl`` out."""
    pre = "grounded/" if variant == "grounded" else ""
    if kind == "sft":
        # grounded SFT has no tool file (the grounded build writes none under grounded/)
        optional = () if variant == "grounded" else ("sft/base.jsonl",)
        return FilePlan(
            (f"{pre}sft/train.jsonl",), f"{pre}sft/test.jsonl", f"{pre}sft/dev.jsonl", optional
        )
    if variant == "grounded":
        return FilePlan(("grounded/opsd/voice.jsonl",), None)
    if no_base:
        return FilePlan(("opsd/voice.jsonl",), None)
    return FilePlan(("opsd/voice.jsonl", "opsd/base.jsonl"), None)


def opsd_teacher_state_of(teacher_adapter: Mapping[str, Any] | None) -> str:
    """``fixed`` (frozen start-adapter teacher, task 3.1) or ``dynamic`` (the student itself)."""
    return "fixed" if teacher_adapter else "dynamic"


def opsd_teacher_state(prep: Prepared) -> str:
    return opsd_teacher_state_of(prep.teacher_adapter)


def opsd_base_state(kind: Kind, variant: str, train_files: Sequence[str]) -> str | None:
    """``on`` / ``off`` for a plain OPSD run (is ``opsd/base.jsonl`` trained on); else ``None``."""
    if kind != "rlhf" or variant != "plain":
        return None
    return "on" if "opsd/base.jsonl" in train_files else "off"


def has_rows(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        return any(line.strip() for line in fh)


def _row_id(line: str, index: int) -> str:
    """The row's ``id`` field, else ``#<0-based line index>``."""
    try:
        row = json.loads(line)
    except ValueError:
        row = None
    rid = row.get("id") if isinstance(row, dict) else None
    return str(rid) if isinstance(rid, str | int) and not isinstance(rid, bool) else f"#{index}"


def make_val_subset(
    src: Path, rel: str, n: int, seed: int
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Pick ``n`` rows of the SFT val/test file with ``random.Random(seed)``, kept in file order.

    Deterministic: the same file, seed and ``n`` give the same rows. ms-swift has no eval-only
    mode and evaluates all of ``val_dataset`` at every eval step
    (``swift/arguments/base_args/base_args.py:438-444``, ``data_args.py:129-135``), so the subset
    is written as its own file. ``n >= rows``: the whole file is used. Returns
    ``(path to inject, record, record with ids)``.
    """
    lines = [(i, ln) for i, ln in enumerate(src.read_text().splitlines()) if ln.strip()]
    total = len(lines)
    whole = n >= total
    chosen = (
        lines if whole else [lines[i] for i in sorted(random.Random(seed).sample(range(total), n))]
    )
    path = src
    if not whole:
        path = src.with_name(f"{src.stem}-subset-{n}.jsonl")
        path.write_text("".join(f"{ln}\n" for _, ln in chosen))
    record: dict[str, Any] = {
        "n": n,
        "seed": seed,
        "source_file": rel,
        "rows_total": total,
        "rows_selected": len(chosen),
        "whole_file": whole,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    ids = [_row_id(ln, i) for i, ln in chosen]
    return path, record, {**record, "ids": ids}


# Keys --set may not change:
# - cxv injects them (spec 3.3; use --max-steps for max_steps);
# - a hard rule fixes them (use_hf, thinking off, the pinned base model);
# - the data or the pipeline depends on them: loss_scale (rows are one target turn with the history
#   as context, built for last_round, spec 2.2; another strategy would train the turns the build
#   excluded as targets), rlhf_type / tuner_type (the file plan, push, generate and drift assume
#   this algorithm and a LoRA adapter), remove_unused_columns (OPSD needs its extra columns).
# `seed` and `data_seed` may be overridden (seed replicates; set both): the --val-subset rows are
# picked with the checked-in YAML's seed, so every replicate is monitored on the same rows. At
# 93e0f54 `seed` drives init/dropout (pipelines/base.py:24-28) and the OPSD sampler
# (rlhf_trainers/gkd_trainer.py:86-94; OPSD order also depends on the data_seed load shuffle,
# base_args.py:432-436); `data_seed` (pinned 42 by ms-swift, data_args.py:93, not
# falling back to `seed` as plain HF does) drives the SFT sampler (trainers/mixin.py:1486-1497,
# dataloader/shard.py:28).
NO_OVERRIDE = frozenset(
    {
        "dataset", "val_dataset", "adapters", "output_dir", "run_name", "logging_dir",
        "add_version", "max_steps", "use_hf", "enable_thinking", "model", "model_revision",
        "loss_scale", "rlhf_type", "tuner_type", "remove_unused_columns",
        "teacher_model", "teacher_model_revision", "teacher_model_type", "teacher_adapters",
        "model_type",
    }
)  # fmt: skip
# The fixed-teacher keys (task 3.1) are in NO_OVERRIDE too: `teacher_model*` must equal `model*`
# (`model_type` too, so a --set cannot split the student's type from the teacher's)
# (`check_fixed_teacher`) and `teacher_adapters` is injected from `--adapter`.
# LoRA shape: refused with --adapter (ms-swift loads the start adapter as it is and ignores these;
# the tags and resolved.yaml would then record a shape that was not trained).
LORA_SHAPE = frozenset({"lora_rank", "lora_alpha", "target_modules"})
# May only be lowered: unified memory, an out-of-memory hangs the whole GB10.
LOWER_ONLY = frozenset({"vllm_gpu_memory_utilization"})
_SCALARS = (bool, int, float, str)


def parse_overrides(cfg: Mapping[str, Any], raw: tuple[str, ...]) -> dict[str, Any]:
    """``key=value`` pairs to apply to the swift YAML. The key must already be in the YAML (a
    typo never adds a key ms-swift ignores) and not in ``NO_OVERRIDE``; the value is read as YAML
    and must keep the key's type (an int may stand for a float). Refused on any problem."""
    out: dict[str, Any] = {}
    for item in raw:
        key, sep, text = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise Refused(f"--set {item!r}: expected key=value")
        if key in out:
            raise Refused(f"--set {key}: given twice")
        if key in NO_OVERRIDE:
            raise Refused(f"--set {key}: not overridable (injected by cxv or fixed by a hard rule)")
        if key not in cfg:
            raise Refused(f"--set {key}: not a key of the swift YAML")
        try:
            value = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise Refused(f"--set {key}: cannot read {text!r} ({exc})") from None
        old = cfg[key]
        if not isinstance(old, _SCALARS) or not isinstance(value, _SCALARS):
            raise Refused(f"--set {key}: only scalar values can be overridden")
        if isinstance(old, bool) or isinstance(value, bool):
            ok = isinstance(old, bool) and isinstance(value, bool)
        elif isinstance(old, float):
            if isinstance(value, str) and "_" not in value:  # YAML 1.1 reads 5e-5 as a str
                with suppress(ValueError):
                    value = float(value)
            ok = isinstance(value, int | float) and math.isfinite(value)
            value = float(value) if ok else value
        else:
            ok = type(value) is type(old)
        if not ok:
            raise Refused(
                f"--set {key}={text}: expected {type(old).__name__} like the YAML ({old!r})"
            )
        if isinstance(value, int | float) and not isinstance(value, bool) and value <= 0:
            raise Refused(f"--set {key}={text}: must be above 0")
        if key in LOWER_ONLY and value > old:
            raise Refused(f"--set {key}={text}: may only be lowered (the YAML has {old!r})")
        out[key] = value
    return out


def check_fixed_teacher(cfg: Mapping[str, Any], adapter: str | None) -> bool:
    """Fixed-teacher OPSD (task 3.1): ``True`` when the config sets ``teacher_model``.

    ms-swift 93e0f54 (swift/arguments/rlhf_args.py:403-434) with ``teacher_model == model``, LoRA
    and no ``teacher_adapters`` makes the teacher ``disable_adapter()``, i.e. base Qwen, which would
    undo the voice; with ``teacher_adapters`` it loads a separate frozen copy
    (swift/pipelines/train/rlhf.py:85-112). So a start adapter is required, and the teacher must
    be the student's base (same tokenizer, ms-swift's teacher rule): ``teacher_model``,
    ``teacher_model_revision`` and ``teacher_model_type`` (rlhf_args.py:71-75) must each be set
    and equal the student's. ms-swift infers an unset teacher type on its own
    (pipelines/train/rlhf.py:72-74, :136), which failed for a local dir on the GB10 smoke.
    Raises ``Refused``."""
    if "teacher_model" not in cfg:
        return False
    if cfg.get("rlhf_type") != "gkd":
        raise Refused("teacher_model is only for OPSD (rlhf_type gkd) configs")
    for key in ("model", "model_revision", "model_type"):
        teacher = cfg.get(f"teacher_{key}")
        if teacher is None or teacher != cfg.get(key):
            raise Refused(
                f"teacher_{key} {teacher!r} must equal {key} {cfg.get(key)!r}: the frozen teacher "
                "is the student's base plus the start adapter (same tokenizer)"
            )
    if not adapter:
        raise Refused(
            "a config with teacher_model needs --adapter: the frozen teacher is the start adapter; "
            "without one ms-swift would use base Qwen as the teacher and undo the voice"
        )
    return True


def load_swift(deps: RunDeps, path: Path) -> dict[str, Any]:
    try:
        cfg = load_yaml(path, env=config_env(deps.settings, no_score=True))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise Refused(f"cannot load {path}: {exc}", [str(exc)]) from None
    errors = check_swift_config(cfg)
    if errors:
        raise Refused(f"{path} is not a valid ms-swift config", errors)
    return cfg


def _manifest(deps: RunDeps, repo: str, sha: str) -> dict[str, Any]:
    """``manifest.json`` at the dataset sha; empty when absent or unreadable."""
    try:
        data = json.loads(deps.hub.read_file(repo, "dataset", "manifest.json", sha))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def check_dataset(deps: RunDeps, repo: str, version: str, allow_unapproved: bool) -> DatasetStatus:
    """``vN`` must exist. ``vN-approved`` must point at the same commit and the MLflow build run
    must carry ``approved=true`` (what ``approve()`` sets): refused when not, unless
    ``allow_unapproved``, which still records the true state."""
    if not _VERSION.fullmatch(version):
        raise Refused(f"'{version}' is not a dataset version (expected vN)")
    tags = deps.hub.list_tags(repo, "dataset")
    if version not in tags:
        raise Refused(f"{repo} has no tag {version}")
    sha = deps.hub.resolve_revision(repo, "dataset", version)
    try:
        problem = _approval_problem(deps, repo, version, tags, sha)
    except Exception as exc:  # non-fatal with the flag, fatal without it
        problem = f"cannot check approval ({type(exc).__name__})"
    if problem and not allow_unapproved:
        raise Refused(problem)
    manifest = _manifest(deps, repo, sha)
    chash = manifest.get("config_hash")
    build = manifest.get("build")
    # `cxv data build --stored-only` writes the flag as `build.partial` (PARTIAL v1); a top-level
    # `partial` is also read. True anywhere wins (fail towards "partial").
    flags = [manifest.get("partial"), build.get("partial") if isinstance(build, dict) else None]
    bools = [f for f in flags if isinstance(f, bool)]
    partial = (True in bools) if bools else None
    return DatasetStatus(
        repo,
        version,
        sha,
        problem is None,
        partial,
        chash if isinstance(chash, str) else None,
        _persona(manifest.get("persona")),
    )


def _persona(raw: Any) -> dict[str, str] | None:
    """The manifest's ``persona`` record when well formed (string ``version`` and ``sha256``)."""
    if not isinstance(raw, dict):
        return None
    version, sha = raw.get("version"), raw.get("sha256")
    if not isinstance(version, str) or not isinstance(sha, str):
        return None
    return {"version": version, "sha256": sha}


def _approval_problem(
    deps: RunDeps, repo: str, version: str, tags: list[str], sha: str
) -> str | None:
    approved = f"{version}-approved"
    if approved not in tags:
        return (
            f"{repo} has no tag {approved}: run `cxv data approve {version}` "
            "(or --allow-unapproved-dataset for an experiment-only run)"
        )
    if deps.hub.resolve_revision(repo, "dataset", approved) != sha:
        return f"{approved} and {version} point at different commits"
    build = deps.tracker.find_run_by_tag("dataset_version", version)
    if build is None or deps.tracker.get_run_tags(build).get("approved") != "true":
        return f"the MLflow build run of {version} is not tagged approved=true"
    return None


def check_model_repo(deps: RunDeps) -> None:
    """Never creates the repo: that needs owner approval."""
    if not deps.hub.repo_exists(deps.model_repo, "model"):
        raise Refused(
            f"model repo {deps.model_repo} does not exist and cxv never creates it "
            "(owner approval needed); ask the owner or use --no-push"
        )


def _adapter_lineage_clean(deps: RunDeps, path: str, sha: str) -> tuple[bool, bool | None]:
    """``(clean, partial)`` from ``<path>/lineage.json`` at the adapter commit. Fails closed:
    a missing or unreadable file, or one without ``dataset_approved: true``, is not clean."""
    try:
        data = json.loads(deps.hub.read_file(deps.model_repo, "model", f"{path}/lineage.json", sha))
    except Exception:
        return False, None
    if not isinstance(data, dict):
        return False, None
    partial = data.get("dataset_partial")
    clean = (
        data.get("dataset_approved") is True
        and data.get("experiment_only") is not True
        and partial is not True
    )
    return clean, partial if isinstance(partial, bool) else None


def resolve_adapter(deps: RunDeps, ref: str) -> AdapterRef:
    """``<path>[@<revision>]`` in the model repo, resolved to a commit sha, with the provenance
    its pushed ``lineage.json`` records."""
    path, _, rev = ref.partition("@")
    rev = rev or "main"
    segments = path.split("/")
    if not path or ref.startswith("/") or any(seg in ("", ".", "..") for seg in segments):
        raise Refused(
            f"adapter ref '{ref}': the path must be relative, without empty, '.' or '..' segments"
        )
    if not deps.hub.repo_exists(deps.model_repo, "model"):
        raise Refused(f"adapter {ref}: model repo {deps.model_repo} does not exist")
    try:
        sha = deps.hub.resolve_revision(deps.model_repo, "model", rev)
    except Exception:
        raise Refused(f"adapter {ref}: revision {rev} not found in {deps.model_repo}") from None
    clean, partial = _adapter_lineage_clean(deps, path, sha)
    return AdapterRef(path, rev, sha, clean, partial)


def provenance(status: DatasetStatus, flag: bool, adapter: AdapterRef | None) -> Provenance:
    """Experiment-only when the flag is given or the start adapter is not clean; the run then
    counts as unapproved even if its own dataset is approved (no laundering via ``--adapter``)."""
    reasons: list[str] = []
    if flag:
        reasons.append("unapproved_dataset" if not status.approved else "flag")
    if adapter is not None and not adapter.clean:
        reasons.append("start_adapter")
    dirty_adapter = adapter is not None and not adapter.clean
    partial = status.partial
    if adapter is not None and adapter.partial is True:
        partial = True
    return Provenance(
        experiment_only=bool(reasons),
        dataset_approved=status.approved and not dirty_adapter,
        partial=partial,
        reasons=tuple(reasons),
    )


def new_run_id(deps: RunDeps, kind: Kind) -> str:
    return f"{kind}-{deps.now().astimezone(UTC):%Y%m%dT%H%M%SZ}-{deps.token()}"


def inject_keys(
    cfg: Mapping[str, Any],
    run_dir: Path,
    run_id: str,
    kind: Kind,
    dataset: list[str],
    val: list[str],
    adapter: str | None,
    max_steps: int | None,
    teacher_adapter: str | None = None,
) -> dict[str, Any]:
    """The checked-in config plus the keys of spec 3.3."""
    out = dict(cfg)
    out["dataset"] = dataset
    if val:
        out["val_dataset"] = val
    if adapter:
        out["adapters"] = [adapter]
    if teacher_adapter:
        out["teacher_adapters"] = [teacher_adapter]
    out["output_dir"] = str(run_dir / "output")
    out["run_name"] = f"swift-{kind}-{run_id}"
    out["logging_dir"] = str(run_dir / "logs")
    out["add_version"] = False
    if max_steps is not None:
        out["max_steps"] = max_steps
    return out


def _download(deps: RunDeps, status: DatasetStatus, run_dir: Path, patterns: list[str]) -> Path:
    local = run_dir / "inputs" / "data"
    deps.hub.download_snapshot(status.repo, "dataset", status.sha, local, allow_patterns=patterns)
    return local


def prepare(
    deps: RunDeps, opts: RunOptions, cfg: dict[str, Any], status: DatasetStatus
) -> Prepared:
    """Download inputs, inject keys, write ``resolved.yaml`` and ``lineage.json``.

    Removes the run directory again if anything refuses or fails.
    """
    subset_seed = int(cfg["seed"])  # the checked-in seed: replicates share the val-subset rows
    overrides = parse_overrides(cfg, opts.overrides)
    shape = sorted(LORA_SHAPE & set(overrides))
    if shape and opts.adapter:
        raise Refused(
            f"--set {', '.join(shape)} with --adapter: the start adapter keeps its own LoRA shape"
        )
    if overrides:
        cfg = {**cfg, **overrides}
        errors = check_swift_config(cfg)
        if errors:
            raise Refused("--set makes the ms-swift config invalid", errors)
    kind, variant = kind_of(cfg), variant_of(opts.swift_yaml)
    if check_fixed_teacher(cfg, opts.adapter) and variant != "plain":
        raise Refused("the fixed teacher (teacher_model) is only for plain OPSD configs (task 3.1)")
    if opts.no_base and (kind != "rlhf" or variant != "plain"):
        raise Refused(
            "--no-base is only for plain OPSD runs (rlhf_type set, file stem not ending "
            f"-grounded); this is a {variant} {kind} run"
        )
    plan = file_plan(kind, variant, opts.no_base)
    if "opsd/base.jsonl" in plan.dataset and swift_compat.mixed_base_broken():
        raise Refused(MIXED_BASE_MESSAGE)
    adapter = resolve_adapter(deps, opts.adapter) if opts.adapter else None
    prov = provenance(status, opts.allow_unapproved, adapter)
    run_id = new_run_id(deps, kind)
    run_dir = deps.settings.cxv_runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        return _prepare_in(
            deps,
            opts,
            cfg,
            (status, prov),
            plan,
            adapter,
            (run_id, kind, variant),
            run_dir,
            overrides,
            subset_seed,
        )
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise


def _prepare_in(
    deps: RunDeps,
    opts: RunOptions,
    cfg: dict[str, Any],
    provenance_: tuple[DatasetStatus, Provenance],
    plan: FilePlan,
    adapter: AdapterRef | None,
    ids: tuple[str, Kind, str],
    run_dir: Path,
    overrides: dict[str, Any] | None = None,
    subset_seed: int | None = None,
) -> Prepared:
    status, prov = provenance_
    run_id, kind, variant = ids
    patterns = [*plan.dataset, *plan.optional, *(f for f in (plan.val, plan.legacy_val) if f)]
    data_dir = _download(deps, status, run_dir, patterns)
    for rel in plan.dataset:
        if not has_rows(data_dir / rel):
            raise Refused(f"dataset {status.version} has no rows in required file {rel}")
    val_note = None
    val: list[str] = []
    val_rel, legacy = plan.val, False
    # Narrow legacy shim (#76): a revision with no test file at all, but the pre-1.6 dev file,
    # uses dev. A test file that exists (even empty) is never replaced by dev.
    if (
        plan.val
        and plan.legacy_val
        and not (data_dir / plan.val).exists()
        and (data_dir / plan.legacy_val).exists()
    ):
        val_rel, legacy = plan.legacy_val, True
    val_file: str | None = None
    subset: tuple[dict[str, Any], dict[str, Any]] | None = None
    if val_rel:
        if has_rows(data_dir / val_rel):
            val_path = data_dir / val_rel
            val_file = val_rel
            if legacy:
                val_note = f"dataset predates task 1.6 (dev->test rename): using legacy {val_rel}"
            if opts.val_subset is not None:
                val_path, rec, doc = make_val_subset(
                    val_path,
                    val_rel,
                    opts.val_subset,
                    int(cfg["seed"]) if subset_seed is None else subset_seed,
                )
                subset = (rec, doc)
                if rec["whole_file"]:
                    whole = (
                        f"--val-subset {opts.val_subset} >= {rec['rows_total']} rows: "
                        f"the whole {val_rel} is used"
                    )
                    val_note = f"{val_note}; {whole}" if val_note else whole
            val = [str(val_path)]
        else:
            which = " (legacy pre-1.6 file)" if legacy else ""
            val_note = f"{val_rel}{which} is missing or empty: no val_dataset"
    if opts.val_subset is not None and subset is None:
        ignored = "--val-subset ignored: this run has no val file"
        val_note = f"{val_note}; {ignored}" if val_note else ignored
    adapter_local: str | None = None
    adapter_sha: str | None = None
    if adapter:
        path, adapter_sha = adapter.path, adapter.sha
        adir = run_dir / "inputs" / "adapter"
        deps.hub.download_snapshot(
            deps.model_repo, "model", adapter_sha, adir, allow_patterns=[f"{path}/*"]
        )
        if not (adir / path).is_dir():
            raise Refused(f"adapter {opts.adapter}: no folder {path} in {deps.model_repo}")
        adapter_local = str(adir / path)
    extra = [rel for rel in plan.optional if has_rows(data_dir / rel)]
    absent = [rel for rel in plan.optional if rel not in extra]
    data_note = f"no rows in {', '.join(absent)}: not part of the training data" if absent else None
    dataset = [str(data_dir / rel) for rel in (*plan.dataset, *extra)]
    fixed_teacher = "teacher_model" in cfg  # check_fixed_teacher: the start adapter is the teacher
    resolved = inject_keys(
        cfg,
        run_dir,
        run_id,
        kind,
        dataset,
        val,
        adapter_local,
        opts.max_steps,
        adapter_local if fixed_teacher else None,
    )
    injected = [k for k in resolved if k not in cfg or resolved[k] != cfg[k]]
    (run_dir / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    env = config_env(deps.settings, no_score=True)
    choice = choose_data_config(deps, variant, status.config_hash, env)
    gates = load_gates(deps.repo / "configs" / "gates" / "thresholds.yaml", env=env)
    chash = run_config_hash(resolved, choice.config, gates)
    git_sha, dirty = deps.git(deps.repo)
    lineage = LineageRecord(
        dataset_repo=status.repo,
        dataset_revision=status.sha,
        base_model=str(cfg["model"]),
        base_revision=str(cfg["model_revision"]),
        config_hash=chash,
        ms_swift_commit=swift_compat.MSWIFT_PIN,
        image_digest=deps.image_id(),
        seed=int(cfg["seed"]),
        git_sha=git_sha,
        git_dirty=dirty,
    )
    files = [*plan.dataset, *extra, *([val_rel] if val_rel and val else [])]
    prep = Prepared(
        run_id=run_id,
        kind=kind,
        variant=variant,
        run_dir=run_dir,
        resolved=resolved,
        config_hash=chash,
        lineage=lineage,
        status=status,
        files=files,
        injected=injected,
        val_note=val_note,
        train_files=[*plan.dataset, *extra],
        data_note=data_note,
        val_file=val_file,
        val_legacy=legacy and bool(val),
        adapter_sha=adapter_sha,
        original_yaml=opts.swift_yaml.read_text(),
        prov=prov,
        start_adapter=adapter.as_json(deps.model_repo) if adapter else None,
        teacher_adapter=adapter.as_json(deps.model_repo) if adapter and fixed_teacher else None,
        val_subset=subset[0] if subset else None,
        val_subset_doc=subset[1] if subset else None,
        overrides=dict(overrides or {}),
    )
    prep.data_config = _repo_rel(deps.repo, choice.path)
    prep.data_config_matched = choice.matched
    prep.tags = run_tags(opts, prep)
    if prep.val_subset_doc:
        (run_dir / "val_subset_ids.json").write_text(json.dumps(prep.val_subset_doc, indent=2))
    (run_dir / "lineage.json").write_text(json.dumps(lineage_json(prep), indent=2))
    return prep


def lineage_json(prep: Prepared) -> dict[str, Any]:
    """Lineage record plus the data-status flags that block promotion and the start adapter."""
    out: dict[str, Any] = prep.lineage.model_dump(mode="json")
    out["experiment_only"] = prep.prov.experiment_only
    out["dataset_approved"] = prep.prov.dataset_approved
    if prep.prov.partial is not None:
        out["dataset_partial"] = prep.prov.partial
    if prep.prov.reasons:
        out["experiment_only_reason"] = ",".join(prep.prov.reasons)
    if prep.start_adapter:
        out["start_adapter"] = prep.start_adapter
    if prep.teacher_adapter:
        out["teacher_adapter"] = prep.teacher_adapter
    out["val_file"] = prep.val_file
    if prep.data_config is not None:
        out["data_config"] = prep.data_config
        out["data_config_matched"] = prep.data_config_matched
    out["val_legacy_split"] = prep.val_legacy
    out["train_files"] = prep.train_files
    if (base := opsd_base_state(prep.kind, prep.variant, prep.train_files)) is not None:
        out["opsd_base"] = base
    if prep.val_subset:
        out["val_subset"] = {
            k: prep.val_subset[k] for k in ("n", "seed", "source_file", "rows_total", "sha256")
        }
    if prep.kind == "rlhf":
        out["persona"] = prep.status.persona  # None: the dataset manifest does not record it
    if "data_seed" in prep.resolved:  # data order (sampler shuffle); seed is the lineage record's
        out["data_seed"] = int(prep.resolved["data_seed"])
    if prep.overrides:
        out["overrides"] = prep.overrides
    return out


def run_context(opts: RunOptions, kind: Kind) -> dict[str, str]:
    """``cxv.session`` / ``cxv.task`` / ``cxv.pr``: ``context_tags()`` (env ``CXV_SESSION`` /
    ``CXV_TASK`` / ``CXV_PR``, which the Tracker also puts on every run) overridden by the
    explicit options; the task falls back to the default of the run kind."""
    ctx = context_tags()
    for tag, value in (("cxv.session", opts.session), ("cxv.task", opts.task), ("cxv.pr", opts.pr)):
        if value:
            ctx[tag] = value
    ctx.setdefault("cxv.task", DEFAULT_TASK[kind])
    return ctx


def job_context_env(tags: Mapping[str, str]) -> dict[str, str]:
    """The context as ``CXV_SESSION`` / ``CXV_TASK`` / ``CXV_PR`` for the queue job's env."""
    return {name: tags[tag] for name, tag in CONTEXT_ENV.items() if tag in tags}


def run_tags(opts: RunOptions, prep: Prepared) -> dict[str, str]:
    """Tags shared by the parent and the child run (owner rule: session, task, PR, data status)."""
    prov = prep.prov
    tags = {
        **run_context(opts, prep.kind),
        "cxv.dataset_approved": "true" if prov.dataset_approved else "false",
    }
    if prov.experiment_only:
        tags["cxv.experiment_only"] = "true"
        tags["cxv.experiment_only_reason"] = ",".join(prov.reasons)
    if prov.partial is not None:
        tags["cxv.dataset_partial"] = "true" if prov.partial else "false"
    tags["cxv.train_files"] = ",".join(prep.train_files)
    if prep.data_config is not None:  # task 1.6: which data config the config_hash covers
        tags["cxv.data_config"] = prep.data_config
        tags["cxv.data_config_matched"] = "true" if prep.data_config_matched else "false"
    if (base := opsd_base_state(prep.kind, prep.variant, prep.train_files)) is not None:
        tags["cxv.opsd_base"] = base
    if opts.sweep:
        tags["cxv.sweep"] = opts.sweep
    if opts.sweep_arm:
        tags["cxv.sweep_arm"] = opts.sweep_arm
    for key, value in prep.overrides.items():
        tags[f"cxv.hp.{key}"] = str(value)
    if prep.val_file:
        tags["cxv.val_file"] = prep.val_file
        tags["cxv.val_legacy_split"] = "true" if prep.val_legacy else "false"
    if prep.kind == "rlhf":  # task 3.6: the teacher persona every OPSD run trained with
        persona = prep.status.persona
        tags["cxv.persona_version"] = persona["version"] if persona else UNRECORDED
        tags["cxv.persona_sha256"] = persona["sha256"] if persona else UNRECORDED
        tags["cxv.opsd_teacher"] = opsd_teacher_state(prep)
    return tags


# --- run --------------------------------------------------------------------------------------


def run_train(deps: RunDeps, opts: RunOptions, log: Log) -> Result:
    try:
        return _run(deps, opts, log)
    except Refused as exc:
        payload: dict[str, Any] = {"status": "refused", "error": str(exc)}
        if exc.errors:
            payload["errors"] = exc.errors
        return EXIT_REFUSED, payload
    except TrackingServerError as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (TrackingError, OSError, ValueError, LookupError, RuntimeError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _run(deps: RunDeps, opts: RunOptions, log: Log) -> Result:
    if opts.max_steps is not None and opts.max_steps < 1:
        raise Refused("--max-steps must be at least 1")
    if opts.val_subset is not None and opts.val_subset < 1:
        raise Refused("--val-subset must be at least 1")
    if opts.max_seconds is not None and not opts.max_seconds > 0:
        raise Refused("--max-seconds must be above 0")
    cfg = load_swift(deps, opts.swift_yaml)
    check_fixed_teacher(cfg, opts.adapter)  # before any server contact, download or run dir
    deps.tracker.check_server()
    variant = variant_of(opts.swift_yaml)
    env = config_env(deps.settings, no_score=True)
    data_cfg = load_data_config(deps.data_config_for(variant), env=env)
    status = check_dataset(deps, data_cfg.output_repo, opts.data, opts.allow_unapproved)
    if opts.push:
        check_model_repo(deps)
    prep = prepare(deps, opts, cfg, status)
    if prep.status.config_hash and not prep.data_config_matched:
        log(
            f"warning: no data config in configs/data has the dataset's config_hash "
            f"{prep.status.config_hash}; config_hash uses {prep.data_config}"
        )
    if prep.prov.experiment_only:
        log(f"warning: experiment-only run ({','.join(prep.prov.reasons)}); never promotable")
    if opts.dry_run:
        return EXIT_OK, _dry_payload(prep)
    ids = _start(deps, opts, prep)
    if not opts.wait:
        return EXIT_OK, {**_base_payload(prep), **ids, "status": "submitted"}
    return _wait_then_finish(deps, prep.run_id, log)


def _base_payload(prep: Prepared) -> dict[str, Any]:
    note: dict[str, Any] = {"val_note": prep.val_note} if prep.val_note else {}
    if prep.overrides:
        note["overrides"] = prep.overrides
    if prep.data_note:
        note["data_note"] = prep.data_note
    return {
        **note,
        "train_files": prep.train_files,
        "opsd_base": opsd_base_state(prep.kind, prep.variant, prep.train_files),
        "run_id": prep.run_id,
        "kind": prep.kind,
        "variant": prep.variant,
        "run_dir": str(prep.run_dir),
        "resolved": str(prep.run_dir / "resolved.yaml"),
        "config_hash": prep.config_hash,
        "data_config": prep.data_config,
        "data_config_matched": prep.data_config_matched,
        "dataset_repo": prep.status.repo,
        "dataset_sha": prep.status.sha,
        "dataset_approved": prep.prov.dataset_approved,
        "experiment_only": prep.prov.experiment_only,
        "start_adapter": prep.start_adapter,
        "teacher_adapter": prep.teacher_adapter,
        "val_subset": prep.val_subset,
        "val_file": prep.val_file,
        "val_legacy_split": prep.val_legacy,
    }


def _dry_payload(prep: Prepared) -> dict[str, Any]:
    out = {**_base_payload(prep), "status": "dry_run", "injected": prep.injected}
    out["files"] = prep.files
    return out


def _state_path(run_dir: Path) -> Path:
    return run_dir / "train_run.json"


def _save_state(run_dir: Path, state: Mapping[str, Any]) -> None:
    tmp = _state_path(run_dir).with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(_state_path(run_dir))


def _create_runs(deps: RunDeps, opts: RunOptions, prep: Prepared) -> tuple[str, str]:
    """Parent and child run, both in the configured experiment (``create_child_run`` uses
    ``tracker.experiment_id()``). A failure after the parent exists ends it FAILED."""
    t, st = deps.tracker, prep.status
    t.experiment_id()  # the configured experiment, never Default
    ptags = {
        **prep.tags,
        "cxv.kind": "train",
        "cxv.train.kind": prep.kind,
        "cxv.train.run_id": prep.run_id,
        "cxv.train.variant": prep.variant,
        DATASET_VERSION_TAG: st.version,
        "cxv.dataset_repo": st.repo,
        "cxv.base_model": prep.lineage.base_model,
        "cxv.base_revision": prep.lineage.base_revision,
    }
    if st.config_hash:
        ptags["cxv.dataset_config_hash"] = st.config_hash
    if prep.start_adapter:
        sa = prep.start_adapter
        ptags["cxv.start_adapter_ref"] = f"{sa['path']}@{sa['sha']}"
        ptags["cxv.start_adapter_repo"] = str(sa["repo"])
    if prep.teacher_adapter:
        ta = prep.teacher_adapter
        ptags["cxv.teacher_adapter_ref"] = f"{ta['path']}@{ta['sha']}"
        ptags["cxv.teacher_adapter_repo"] = str(ta["repo"])
    if opts.max_steps is not None:
        ptags["cxv.max_steps"] = str(opts.max_steps)
    if opts.max_seconds is not None:
        ptags["cxv.max_seconds"] = fmt_seconds(opts.max_seconds)
    if prep.val_subset:
        ptags["cxv.val_subset"] = str(prep.val_subset["n"])
    parent = t.create_child_run(f"train-{prep.kind}-{prep.run_id}", tags=ptags)
    child: str | None = None
    try:
        t.log_config(parent, prep.resolved, prep.config_hash)
        t.log_lineage(parent, prep.lineage)
        t.log_text(parent, prep.original_yaml, "swift_config.yaml")
        if prep.val_subset_doc:
            t.log_dict(parent, prep.val_subset_doc, "val_subset_ids.json")
        t.log_dataset_input(
            parent,
            name=f"cx-voice-data:{st.version}",
            digest=st.sha[:12],
            source_uri=f"hf://datasets/{st.repo}@{st.sha}",
        )
        ctags = {**prep.tags, "cxv.kind": "train.swift", "cxv.train.run_id": prep.run_id}
        child = t.create_child_run(f"swift-{prep.kind}-{prep.run_id}", parent, ctags)
    except BaseException:
        t.fail_run_if_running(parent)
        raise
    return parent, child


def _start(deps: RunDeps, opts: RunOptions, prep: Prepared) -> dict[str, str]:
    parent, child = _create_runs(deps, opts, prep)
    job_id: str | None = None
    try:
        job = deps.queue.submit(
            ["swift", prep.kind, str(prep.run_dir / "resolved.yaml")],
            "swift",
            {
                "MLFLOW_RUN_ID": child,
                "CXV_PARENT_RUN_ID": parent,
                TRAIN_PARENT_ENV: parent,  # the queue ends it if the job fails or is cancelled
                **job_context_env(prep.tags),
            },
            max_seconds=opts.max_seconds,
        )
        job_id = job.job_id
        _save_state(prep.run_dir, _initial_state(deps, opts, prep, parent, child, job_id))
    except BaseException:
        if job_id:
            with suppress(Exception):
                deps.queue.cancel(job_id)
        for run in (parent, child):
            with suppress(Exception):
                deps.tracker.fail_run_if_running(run)
        raise
    return {"parent_run_id": parent, "child_run_id": child, "job_id": job_id}


def _initial_state(
    deps: RunDeps, opts: RunOptions, prep: Prepared, parent: str, child: str, job_id: str
) -> dict[str, Any]:
    return {
        "run_id": prep.run_id,
        "kind": prep.kind,
        "variant": prep.variant,
        "parent_run_id": parent,
        "child_run_id": child,
        "job_id": job_id,
        "data_tag": prep.status.version,
        "data_sha": prep.status.sha,
        "dataset_repo": prep.status.repo,
        "experiment_only": prep.prov.experiment_only,
        "experiment_only_reason": ",".join(prep.prov.reasons) or None,
        "dataset_approved": prep.prov.dataset_approved,
        "dataset_partial": prep.prov.partial,
        "start_adapter": prep.start_adapter,
        "teacher_adapter": prep.teacher_adapter,
        "opsd_teacher": opsd_teacher_state(prep) if prep.kind == "rlhf" else None,
        "partial_logged": False,
        "max_steps": opts.max_steps,
        "max_seconds": opts.max_seconds,
        "overrides": prep.overrides,
        "train_files": prep.train_files,
        "opsd_base": opsd_base_state(prep.kind, prep.variant, prep.train_files),
        "val_subset": prep.val_subset,
        "val_file": prep.val_file,
        "val_legacy_split": prep.val_legacy,
        "push": opts.push,
        "model_repo": deps.model_repo,
        "config_hash": prep.config_hash,
        "created_at": deps.now().astimezone(UTC).isoformat(),
        "metrics_logged": False,
        "checkpoint": None,
        "adapter_ref": None,
        "finished": False,
        "result": None,
    }


def _wait_then_finish(deps: RunDeps, run_id: str, log: Log) -> Result:
    last = ""
    try:
        job_id = _load_state(deps, run_id)["job_id"]
        while True:
            job = deps.queue.status(job_id)
            if job.status != last:
                log(f"job {job_id}: {job.status}")
                last = job.status
            if job.status in _TERMINAL:
                break
            deps.sleep(deps.poll_s)
    except KeyboardInterrupt:
        return EXIT_ERROR, {
            "status": "interrupted",
            "run_id": run_id,
            "hint": f"the job keeps running; resume with `cxv train finish {run_id}`",
        }
    return finish_train(deps, run_id, log)


# --- finish -----------------------------------------------------------------------------------


def _load_state(deps: RunDeps, run_id: str) -> dict[str, Any]:
    if not _RUN_ID.fullmatch(run_id):
        raise Refused(f"'{run_id}' is not a train run id")
    path = _state_path(deps.settings.cxv_runs_dir / run_id)
    if not path.is_file():
        raise Refused(f"no train_run.json for {run_id} under {deps.settings.cxv_runs_dir}")
    state: dict[str, Any] = json.loads(path.read_text())
    return state


def finish_train(deps: RunDeps, run_id: str, log: Log, checkpoint: str | None = None) -> Result:
    """``checkpoint`` (``checkpoint-<N>``): keep this one instead of :func:`find_checkpoint`'s
    choice; on a finished run it replaces the pushed adapter."""
    try:
        return _finish(deps, run_id, log, checkpoint)
    except Refused as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except KeyError as exc:
        return EXIT_ERROR, {"status": "error", "error": str(exc.args[0])}
    except (TrackingError, OSError, ValueError, LookupError, RuntimeError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _ids(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "run_id": state["run_id"],
        "job_id": state["job_id"],
        "parent_run_id": state["parent_run_id"],
        "child_run_id": state["child_run_id"],
    }


def _choose_checkpoint(deps: RunDeps, state: dict[str, Any], run_dir: Path, name: str) -> None:
    """Record ``name`` as the run's final checkpoint. When another one was pushed or finished,
    open the run again so that it is pushed; refused once results are stored under the run's plain
    name, because they describe the other checkpoint."""
    if not re.fullmatch(r"checkpoint-\d+", name) or not (run_dir / "output" / name).is_dir():
        raise Refused(f"no checkpoint '{name}' under {run_dir / 'output'}")
    rec = last_record(run_dir / "output" / "logging.jsonl")
    current = None  # its folder is gone: another one can still be chosen
    with suppress(Refused):
        current = find_checkpoint(run_dir, rec).name
    if current == name and (state.get("finished") or state.get("adapter_ref")):
        return
    if current != name and (stored := _results_of_final(deps.settings.cxv_runs_dir, run_dir)):
        raise Refused(f"another checkpoint was already evaluated as the final one: {stored[0]}")
    state.update(checkpoint=name, adapter_ref=None, finished=False, result=None)
    _save_state(run_dir, state)


def _results_of_final(runs_dir: Path, run_dir: Path) -> list[Path]:
    """Stored results named after the run alone, so after its final checkpoint. Gate L2 results are
    not listed: they are named after the pushed revision, and the gate refuses an unpushed run."""
    run_id = run_dir.name
    own = [run_dir / "generate", run_dir / "safety", runs_dir / "eval-ifeval" / run_id]
    selected = [  # replies dirs and comparison files, on either side
        p
        for p in sorted(runs_dir.glob(f"eval-select/sel-*/*{run_id}*"))
        if run_id in p.name.replace(f"{run_id}@checkpoint-", "")
    ]
    return [p for p in own if p.exists()] + selected


def _finish(deps: RunDeps, run_id: str, log: Log, checkpoint: str | None = None) -> Result:
    state = _load_state(deps, run_id)
    run_dir = deps.settings.cxv_runs_dir / run_id
    if checkpoint is not None and deps.queue.status(state["job_id"]).status == DONE:
        _choose_checkpoint(deps, state, run_dir, checkpoint)
    if state.get("finished"):
        return EXIT_OK, {**state["result"], "already_finished": True}
    job = deps.queue.status(state["job_id"])
    ids = _ids(state)
    if job.status in (QUEUED, RUNNING):
        return EXIT_ERROR, {"status": "not_finished", "job_status": job.status, **ids}
    if job.status in (FAILED, CANCELLED):
        end = (
            deps.tracker.fail_run_if_running
            if job.status == FAILED
            else (deps.tracker.kill_run_if_running)
        )
        _log_partial(deps, state, run_dir, job)
        if job.timed_out:  # find FAILED runs by cause: the queue's time limit stopped them
            with suppress(Exception):
                deps.tracker.set_tags(state["parent_run_id"], {"cxv.stop_reason": "time_limit"})
        end(state["parent_run_id"])
        return EXIT_ERROR, {"status": job.status, "note": job.note, **ids}
    try:
        return _finish_done(deps, state, run_dir, job, log)
    except Refused:
        deps.tracker.fail_run_if_running(state["parent_run_id"])
        raise


def _log_partial(deps: RunDeps, state: dict[str, Any], run_dir: Path, job: Job) -> None:
    """Best effort, once: queue timing and host memory metrics plus the partial per-step log of a
    failed or cancelled job. Never raises."""
    if state.get("partial_logged"):
        return
    with suppress(Exception):
        parent = state["parent_run_id"]
        metrics = train_metrics({}, job)
        if metrics:
            deps.tracker.log_metrics(parent, metrics)
        path = run_dir / "output" / "logging.jsonl"
        if path.is_file():
            rows: list[Any] = []
            for line in path.read_text().splitlines():
                with suppress(ValueError):
                    rec = json.loads(line)
                    if isinstance(rec, dict):
                        rows.append(rec)
            if rows:
                deps.tracker.log_dict(parent, {"log_history": rows[-5000:]}, "log_history.json")
        state["partial_logged"] = True
        _save_state(run_dir, state)


def last_record(path: Path) -> dict[str, Any]:
    """The ms-swift final summary: the last record of ``logging.jsonl``, which must carry
    ``global_step`` and ``last_model_checkpoint`` (``swift/pipelines/train/sft.py:212-235``).
    Any other last record means the run did not end cleanly: refused, no fallback."""
    if not path.is_file():
        raise Refused(f"{path} not found: the job left no training result")
    for line in reversed(path.read_text().splitlines()):
        with suppress(ValueError):
            rec = json.loads(line)
            if isinstance(rec, dict):
                if "global_step" in rec and "last_model_checkpoint" in rec:
                    return rec
                break
    raise Refused(f"{path} has no final summary record (global_step, last_model_checkpoint)")


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return None


def _max_in_history(history: Any, key: str) -> float | None:
    vals = [
        v
        for e in (history if isinstance(history, list) else [])
        if isinstance(e, dict) and (v := _num(e.get(key))) is not None
    ]
    return max(vals) if vals else None


def _last_in_history(history: Any, key: str) -> float | None:
    found: float | None = None
    for entry in history if isinstance(history, list) else []:
        if isinstance(entry, dict) and (v := _num(entry.get(key))) is not None:
            found = v
    return found


def parse_gib(value: Any) -> float | None:
    """GiB from a number, a string such as ``12.3GiB`` or the max over a dict of those."""
    if isinstance(value, Mapping):
        vals = [g for v in value.values() if (g := parse_gib(v)) is not None]
        return max(vals) if vals else None
    if (n := _num(value)) is not None:
        return n
    if isinstance(value, str) and (m := _NUMBER.match(value)):
        n = float(m.group(1))
        unit = (m.group(2) or "GiB").lower()
        return n / 1024 if unit in ("mib", "mb") else n
    return None


def train_metrics(rec: Mapping[str, Any], job: Job) -> dict[str, float]:
    out: dict[str, float] = {}
    pairs = {
        "train.global_step": _num(rec.get("global_step")),
        "train.best_metric": _num(rec.get("best_metric")),
        "train.final_loss": _last_in_history(rec.get("log_history"), "loss"),
        "train.final_eval_loss": _last_in_history(rec.get("log_history"), "eval_loss"),
        "train.gpu_mem_peak_gib": parse_gib(rec.get("memory"))
        or _max_in_history(rec.get("log_history"), "memory(GiB)"),
        "host.mem_peak_used_gb": job.peak_used_gb,
        "host.mem_min_available_gb": job.min_available_gb,
    }
    if job.started_at is not None:
        pairs["train.queue_wait_s"] = round(job.started_at - job.submitted_at, 3)
        if job.finished_at is not None:
            pairs["train.wall_time_s"] = round(job.finished_at - job.started_at, 3)
    out.update({k: v for k, v in pairs.items() if v is not None})
    return out


def find_checkpoint(run_dir: Path, rec: Mapping[str, Any]) -> Path:
    """The run's final checkpoint, the one ``finish`` pushes and every evaluation uses:
    ``best_model_checkpoint`` of the final record (the lowest validation loss when ``eval_steps``
    equals ``save_steps``), else the last one. ``finish`` records its name as ``checkpoint`` in
    ``train_run.json``; a run pushed or finished before that keeps its last checkpoint.
    Same absolute path in the container and on the host, else looked up by name. No guessing."""
    output_dir, path = run_dir / "output", _state_path(run_dir)
    state = json.loads(path.read_text()) if path.is_file() else {}
    key = "best_model_checkpoint"
    if state.get("finished") or state.get("adapter_ref") or not rec.get(key):
        key = "last_model_checkpoint"
    named = rec.get(key)
    if state.get("checkpoint"):
        key, named = "checkpoint", state["checkpoint"]
    if isinstance(named, str):
        for cand in (Path(named), output_dir / Path(named).name):
            if cand.is_dir() and cand.is_relative_to(output_dir):
                return cand
    raise Refused(f"{key} {named!r} not found under {output_dir}")


def _skip_push(rel: Path) -> bool:
    name = rel.name
    return (
        name in _PUSH_DROP_FILES
        or re.fullmatch(r"rng_state.*\.pth", name) is not None
        or any(part.startswith("global_step") for part in rel.parts)
    )


def stage_push(checkpoint: Path, run_dir: Path) -> Path:
    """``run_dir/push``: hardlinks (copy as fallback) of the checkpoint minus optimizer,
    scheduler, RNG and DeepSpeed ``global_step*`` state, plus ``lineage.json`` and
    ``resolved.yaml``."""
    push = run_dir / "push"
    shutil.rmtree(push, ignore_errors=True)
    push.mkdir(parents=True)
    for src in sorted(checkpoint.rglob("*")):
        rel = src.relative_to(checkpoint)
        if not src.is_file() or _skip_push(rel):
            continue
        dst = push / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    shutil.copy2(run_dir / "lineage.json", push / "lineage.json")
    shutil.copy2(run_dir / "resolved.yaml", push / "resolved.yaml")
    _hub_metadata(push, run_dir)
    return push


def _replace(path: Path, text: str) -> None:
    """Write a new file: ``path`` may be a hardlink into the checkpoint, which must not change."""
    path.unlink(missing_ok=True)
    path.write_text(text, encoding="utf-8")


def _hub_metadata(push: Path, run_dir: Path) -> None:
    """Hub-safe metadata for the staged push.

    In the container PEFT records the base model as the local HF cache path
    (``/hf-cache/hub/models--.../snapshots/<sha>``), and the Hub rejects a README ``base_model``
    that is not a model id. The staged ``adapter_config.json`` gets the model id, and PEFT's
    README is replaced by a card that points at ``lineage.json``. The checkpoint keeps its files.
    """
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text(encoding="utf-8"))
    model = str(resolved["model"])
    revision = str(resolved.get("model_revision") or "")
    cfg_path = push / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = model
        if revision:  # AutoPeftModel loads the base at this revision
            cfg["revision"] = revision
        _replace(cfg_path, json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    lineage = json.loads((push / "lineage.json").read_text(encoding="utf-8"))
    experiment_only = bool(lineage.get("experiment_only"))
    tags = ["lora", "peft", "cx-voice"] + (["experiment-only"] if experiment_only else [])
    front = yaml.safe_dump(
        {"base_model": model, "library_name": "peft", "tags": tags}, sort_keys=False
    )
    note = (
        "**Experiment-only**: trained on an unapproved or partial dataset; never promotable "
        "(no candidate, uat or champion alias).\n\n"
        if experiment_only
        else ""
    )
    body = (
        f"# cx-voice adapter `{run_dir.name}`\n\n{note}"
        f"LoRA adapter for `{model}` (revision `{revision}`), trained by `cxv train run`. "
        "Dataset, config hash, ms-swift commit and image digest are in `lineage.json`; the "
        "resolved ms-swift config is `resolved.yaml`.\n"
    )
    _replace(push / "README.md", f"---\n{front}---\n\n{body}")


def _finish_done(deps: RunDeps, state: dict[str, Any], run_dir: Path, job: Job, log: Log) -> Result:
    parent = state["parent_run_id"]
    rec = last_record(run_dir / "output" / "logging.jsonl")
    if not state["metrics_logged"]:
        _log_results(deps, parent, rec, job)
        state["metrics_logged"] = True
        _save_state(run_dir, state)
    checkpoint = find_checkpoint(run_dir, rec)
    if state.get("checkpoint") != checkpoint.name:
        state["checkpoint"] = checkpoint.name
        _save_state(run_dir, state)
    if state["push"] and not state["adapter_ref"]:
        push_dir = stage_push(checkpoint, run_dir)
        log(f"pushing {checkpoint.name} to {state['model_repo']}/runs/{state['run_id']}")
        sha = deps.hub.upload_folder(
            state["model_repo"],
            "model",
            push_dir,
            f"{state['run_id']}: {state['kind']} adapter [cxv train run]",
            path_in_repo=f"runs/{state['run_id']}",
        )
        state["adapter_ref"] = f"runs/{state['run_id']}@{sha}"
        _save_state(run_dir, state)
    # together and on every retry, so the tags never name two different checkpoints
    tags = {"cxv.final_checkpoint": checkpoint.name}
    if state["adapter_ref"]:
        tags["cxv.adapter_ref"] = state["adapter_ref"]
    deps.tracker.set_tags(parent, tags)
    deps.tracker.finish_run_if_running(parent)
    result = {
        "status": "finished",
        **_ids(state),
        "checkpoint": state["checkpoint"],
        "adapter_ref": state["adapter_ref"],
        "pushed": state["adapter_ref"] is not None,
        "experiment_only": state["experiment_only"],
        "metrics": train_metrics(rec, job),
    }
    state["result"], state["finished"] = result, True
    _save_state(run_dir, state)
    return EXIT_OK, result


def _log_results(deps: RunDeps, parent: str, rec: dict[str, Any], job: Job) -> None:
    metrics = train_metrics(rec, job)
    if metrics:
        deps.tracker.log_metrics(parent, metrics)
    small = {k: v for k, v in rec.items() if k != "log_history"}
    deps.tracker.log_dict(parent, small, "train_result.json")
    history = rec.get("log_history")
    if isinstance(history, list):
        deps.tracker.log_dict(parent, {"log_history": history}, "log_history.json")

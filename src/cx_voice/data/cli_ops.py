"""Glue for ``cxv data build`` and ``cxv data approve`` (task 1.7): settings, clients, exit codes.

Kept out of ``cli.py`` so the heavy imports (anthropic, mlflow, datasets) load only for these
commands, and so tests can inject the Hub, MLflow, judge and PII analyzer.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from cx_voice.common.config import DataConfig, JudgeBackend, JudgeConfig, load_data_config
from cx_voice.common.env import Settings, default_redact_workers
from cx_voice.common.hub import HubClient
from cx_voice.common.judge import CLI_BACKEND, JudgeError, Scorer, make_client
from cx_voice.common.judge_cli import (
    ClaudeCliJudge,
    JudgeAuthError,
    JudgeLimitReached,
    signals_as_interrupt,
)
from cx_voice.common.prompt_registry import sync_prompts
from cx_voice.common.rag_prompt import template_token
from cx_voice.common.tracking import Tracker, TrackingError, TrackingServerError
from cx_voice.data import freeze_ops
from cx_voice.data.attempts import LEDGER_FILE, AttemptLedger, group_id
from cx_voice.data.build import BuildResult, build_dataset
from cx_voice.data.build_tracking import BuildRecorder
from cx_voice.data.eval_freeze import FreezeIndex, FreezeRefused
from cx_voice.data.format import FrozenEvalError, data_config_hash, legacy_dump, legacy_split
from cx_voice.data.label import (
    LABEL_SPLITS,
    label_run_name,
    make_cache_only_judge,
    make_label_judge,
)
from cx_voice.data.loaders import LoaderError
from cx_voice.data.publish import PublishRefused, approve, publish
from cx_voice.data.redact import Analyzer
from cx_voice.data.resplit import EVAL, TEST
from cx_voice.data.retrieve import RetrieverError
from cx_voice.data.score import (
    StoredOnlyJudge,
    build_spec,
    make_judge,
    make_stored_only_judge,
    rubric_sha,
)
from cx_voice.ops.launcher import git_state

EXIT_ERROR, EXIT_REFUSED = 1, 3
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data" / "phase-minus-1.yaml"
NO_SCORE_WARNING = (
    "WARNING: building WITHOUT quality scores (--no-score): scored=false is recorded in the "
    "manifest, the dataset card and the MLflow run; approval needs --allow-unscored."
)


@dataclass(frozen=True)
class BuildOptions:
    config: Path
    eval_version: int = 1
    version: str | None = None
    no_score: bool = False
    no_publish: bool = False
    limit: int | None = None
    out_dir: Path | None = None
    freeze_unscored_eval: bool = False
    judge_backend: JudgeBackend | None = None
    """Override ``score.judge.backend`` (``claude_cli`` or ``anthropic``)."""
    score_limit: int | None = None
    """Pilot: score only the first N eligible turns (needs ``--no-publish``)."""
    label_limit: int | None = None
    """Grounded pilot: label the first N turns of the stratified sample (needs ``--no-publish``)."""
    label_all: bool = False
    """Grounded: run the full label stage (an owner decision; refused without it)."""
    no_label: bool = False
    """Grounded: retrieve only, skip the label stage."""
    judge_concurrency: int | None = None
    redact_workers: int | None = None
    """Redaction processes (default ``CXV_REDACT_WORKERS`` or ``min(8, cpus - 2)``; 1 = serial)."""
    no_stage_cache: bool = False
    """Recompute every stage instead of reusing ``<build_dir>/.stages``."""
    label_splits: tuple[str, ...] = ("train",)
    """Grounded: splits the label stage labels (``--label-splits``; test / eval: owner decision)."""
    label_cache_only: bool = False
    """Grounded: read labels from the store and fail on the first miss; no judge is started."""
    stored_only: bool = False
    """Score from the verdicts already in the judge store only: no ``claude``, no API call. A turn
    without a stored verdict stays unscored and the build is partial (see ``publish``)."""
    replace_provisional_eval: bool = False
    """Grounded: a scored build replaces the provisional freeze of the same (template id, E)."""
    allow_provisional: bool = False
    """Grounded publish: accept a provisional grounded eval (creates no eval tag)."""
    card_notes: tuple[str, ...] = ()
    """``--card-note``: one line each under the dataset card's banner (no other effect)."""


Result = tuple[int, dict[str, Any]]


def _fail(code: int, error: str, exc: BaseException | None = None) -> Result:
    """``error_type`` (the class) goes to MLflow; ``error`` may hold row text and is stdout only."""
    payload = {"status": "refused" if code == EXIT_REFUSED else "error", "error": error}
    if exc is not None:
        payload["error_type"] = type(exc).__name__
    return code, payload


def config_env(settings: Settings, *, no_score: bool = False) -> dict[str, str]:
    """``${VAR}`` values for the config: the process env plus what the repo ``.env`` provided.

    An unscored build never calls the judge, so it does not need ``CXV_JUDGE_MODEL``.
    """
    env = dict(os.environ)
    env["HF_ORG"] = settings.hf_org
    if settings.cxv_judge_model:
        env["CXV_JUDGE_MODEL"] = settings.cxv_judge_model
    elif no_score:
        env.setdefault("CXV_JUDGE_MODEL", "none")
    return env


def with_backend(cfg: DataConfig, backend: JudgeBackend | None) -> DataConfig:
    """``cfg`` with ``score.judge.backend`` replaced (``--judge-backend``); no-op for ``None``."""
    if backend is None or backend == cfg.score.judge.backend:
        return cfg
    size = cfg.score.judge.batch_size if backend == "claude_cli" else 1
    judge = JudgeConfig(backend=backend, model=cfg.score.judge.model, batch_size=size)
    return cfg.model_copy(update={"score": cfg.score.model_copy(update={"judge": judge})})


STORE_PREFIX = "judge-"


def score_run_name(cfg: DataConfig) -> str:
    """Store name under ``$CXV_RUNS_DIR/score/``: ``judge-<JudgeSpec digest>``.

    Named only from what changes a verdict: the judge model, the rubric text, the output
    schema, effort and max tokens (:meth:`JudgeSpec.digest`, which the store also pins in its
    ``meta.json``). Verdicts are content-addressed per turn, so data-config changes (sources,
    weights, the budget, the seed, clean, redact or de-macro settings, ``min_score``) keep the
    store and reuse every verdict whose turn text is unchanged. The backend is not part of it:
    both backends share the schema and rubric, and a run can be finished on the other one
    (each verdict records its backend).
    """
    return STORE_PREFIX + build_spec(cfg.score).digest()


def legacy_score_run_name(cfg: DataConfig) -> str:
    """The pre-ADR-017 store name: the whole data-config hash with the backend neutralised.

    Kept only so :func:`migrate_score_store` can find the pilot store (``f21d819be0bf``). The
    renamed split keys are dumped under their legacy names (shim, task 1.6: the store name is a
    hash of the config dump as it was).
    """
    dump = legacy_dump(with_backend(cfg, "anthropic"))
    dump["score"].pop("max_turns", None)
    for src in dump["sources"].values():
        src.pop("sample", None)
    blob = json.dumps(dump, sort_keys=True, allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def migrate_score_store(
    score_root: Path, cfg: DataConfig, log: Callable[[str], None] | None = None
) -> bool:
    """One-time copy of the legacy store to the judge-identity name; ``True`` if copied.

    Copies ``<score_root>/<legacy name>`` to ``<score_root>/<judge name>`` only when the new
    store does not exist yet and the legacy one pins the same spec digest (same model, rubric,
    schema, effort, max tokens). The legacy directory is left in place. Idempotent and atomic:
    the copy goes to ``<new>.tmp-<pid>`` and is renamed into place; if ``<new>`` exists by then
    (another build won), the temp copy is deleted and the existing store is used.
    """
    new = score_root / score_run_name(cfg)
    old = score_root / legacy_score_run_name(cfg)
    if new.exists() or not (old / "meta.json").is_file():
        return False
    try:
        meta = json.loads((old / "meta.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    digest = build_spec(cfg.score).digest()
    if meta.get("spec_digest") != digest:
        if log is not None:
            log(f"judge store: legacy {old.name} has another judge spec; not reused")
        return False
    # Atomic: copy into a private temp dir, then rename. An interrupted copy leaves only the temp
    # dir (never read as a store), and of two builds migrating at once one rename wins.
    tmp = new.with_name(f"{new.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        shutil.copytree(old, tmp)
        try:
            os.rename(tmp, new)
        except OSError:
            if not new.is_dir():
                raise
            shutil.rmtree(tmp, ignore_errors=True)
            if log is not None:
                log(f"judge store: {new.name} appeared during the copy; using the existing store")
            return False
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if log is not None:
        log(f"judge store: copied legacy {old.name} to {new.name} (verdicts reused)")
    return True


def attempt_ledger(
    settings: Settings, cfg: DataConfig, cfg_hash: str, opts: BuildOptions
) -> AttemptLedger | None:
    """Ledger of the usage-limit resume group of this build (``None``: no judge call).

    Group = build config hash + judge-store name + the pilot flags (a pilot never joins the
    group of the full run); the file sits next to the verdict store. A scored build keys it on
    the score store (it covers the label stage too). An unscored grounded build that still calls
    the label judge (``--no-score --label-all`` / ``--label-limit N``) keys it on the label
    store, so a label run that spans usage-limit windows has its own group and cumulative
    ``judge.label.*`` counters.

    Deliberate shim (task 1.6): ``label_splits`` enter the group with their legacy names
    (``test`` -> ``dev``), so the group of a build started before the rename (the paused v1
    usage-limit attempts) is the same group.
    """
    if opts.stored_only:  # no judge call, so no usage-limit pause to resume
        return None
    if opts.no_score:
        if cfg.grounded is None or opts.no_label or opts.label_cache_only:
            return None
        kind, store = "label", label_run_name(cfg.score)
    else:
        kind, store = "score", score_run_name(cfg)
    flags = (
        opts.limit, opts.score_limit, opts.label_limit, opts.label_all, opts.no_label,
        tuple(legacy_split(s) for s in opts.label_splits), opts.eval_version,
    )  # fmt: skip
    return AttemptLedger(
        settings.cxv_runs_dir / kind / store / LEDGER_FILE, group_id(cfg_hash, store, flags)
    )


def make_scorer(
    cfg: DataConfig,
    settings: Settings,
    concurrency: int | None = None,
    log: Callable[[str], None] | None = None,
) -> Scorer:
    """Judge for ``cfg.score.judge.backend``; ``anthropic`` needs ``ANTHROPIC_API_KEY``.

    ``claude_cli`` needs no key: it is checked later by ``check_ready`` (claude on PATH, logged
    in). The store is ``$CXV_RUNS_DIR/score/<run name>``; a legacy store is migrated first.
    """
    score_root = settings.cxv_runs_dir / "score"
    migrate_score_store(score_root, cfg, log)
    run_dir = score_root / score_run_name(cfg)
    if cfg.score.judge.backend == CLI_BACKEND:
        return make_judge(
            cfg.score,
            run_dir,
            concurrency=concurrency or settings.cxv_judge_concurrency,
            timeout_s=settings.cxv_claude_timeout_s,
            claude=settings.cxv_claude_bin,
        )
    if settings.anthropic_api_key is None:
        raise PublishRefused(
            "ANTHROPIC_API_KEY is not set (process env or repo .env); set it, pass "
            "--judge-backend claude_cli (Claude subscription), or --no-score to build without "
            "quality scores"
        )
    client = make_client(settings.anthropic_api_key.get_secret_value())
    return make_judge(cfg.score, run_dir, client=client)


def make_stored_scorer(cfg: DataConfig, settings: Settings) -> StoredOnlyJudge:
    """Read-only store reader for ``--stored-only``: no ``claude``, no API client, no migration.

    The store must already exist under the current name (no legacy copy is made here).
    """
    return make_stored_only_judge(cfg.score, settings.cxv_runs_dir / "score" / score_run_name(cfg))


def label_guard(cfg: DataConfig, opts: BuildOptions) -> str | None:
    """Refusal text when a grounded build did not choose how to label (the full run is opt-in)."""
    wants = opts.label_limit is not None or opts.label_all or opts.no_label
    if cfg.grounded is None:
        return (
            "--label-limit, --label-all, --no-label, --label-cache-only and --label-splits need "
            "a config with a grounded block"
            if wants or opts.label_cache_only or opts.label_splits != ("train",)
            else None
        )
    if opts.stored_only and not (opts.no_label or opts.label_cache_only):
        return (
            "--stored-only starts no judge, but the label stage would (claude or the API): pass "
            "--no-label, or --label-cache-only with --label-limit N / --label-all to read the "
            "label store only"
        )
    if opts.no_label:
        return (
            "--label-splits needs labelling (drop --no-label)"
            if opts.label_splits != ("train",)
            else None
        )
    if cfg.score.judge.model == "none":
        return "labelling needs a real judge model: set CXV_JUDGE_MODEL"
    if opts.label_limit is None and not opts.label_all:
        return (
            "a grounded build labels every train turn with the judge: pass --label-limit N (pilot, "
            "needs --no-publish), --label-all (full run, owner approval) or --no-label"
        )
    if cfg.grounded.resplit is not None and not {TEST, EVAL} <= set(opts.label_splits):
        return (
            "data.grounded.resplit moves train conversations to test / eval: pass "
            "--label-splits train,test,eval (their labels are read from the label store); "
            f"got {','.join(opts.label_splits)}"
        )
    return None


# The ``data``-extra modules each stage imports lazily. They live here, not in the stage files:
# the stage cache keys hash the clean.py / redact.py sources, so editing those would invalidate
# every saved stage (and the sample key) of existing builds.
LANGUAGE_MODULES = ("lingua",)  # clean: voice-source language filter (clean._detector)
PRESIDIO_MODULES = ("presidio_analyzer", "en_core_web_lg")  # redact.presidio_analyzer + spaCy model
SURROGATE_MODULES = ("faker",)  # redact: surrogates (data.redact.surrogates)


def missing_modules(cfg: DataConfig, *, analyzer_injected: bool) -> list[str]:
    """Modules the configured stages import that this environment lacks (find_spec: no import)."""
    needed: list[str] = []
    if any(src.role == "voice" for src in cfg.sources.values()):
        needed += LANGUAGE_MODULES
    if not analyzer_injected:  # an injected analyzer replaces Presidio and its spaCy model
        needed += PRESIDIO_MODULES
    if cfg.redact.surrogates:
        needed += SURROGATE_MODULES
    return [m for m in dict.fromkeys(needed) if importlib.util.find_spec(m) is None]


def extra_guard(cfg: DataConfig, *, analyzer_injected: bool) -> str | None:
    """Refusal text when the ``data`` extra is not synced, before any stage or MLflow run."""
    missing = missing_modules(cfg, analyzer_injected=analyzer_injected)
    if not missing:
        return None
    return (
        f"the build needs modules that are not installed: {', '.join(missing)}. "
        "Run `uv sync --extra dev --extra data` (or `make setup-data`) and retry"
    )


def make_labeller(
    cfg: DataConfig,
    settings: Settings,
    concurrency: int | None,
    log: Callable[[str], None],
    judge: Scorer | None = None,
    *,
    cache_only: bool = False,
) -> Scorer | None:
    """Judge for the label stage (``None``: not labelling). Same backend and model as scoring.

    ``cache_only``: a store reader that raises on a miss (``label.CacheOnlyJudge``).
    """
    if cfg.grounded is None:
        return None
    run_dir = settings.cxv_runs_dir / "label" / label_run_name(cfg.score)
    if cache_only and judge is not None:
        raise ValueError("cache_only and an injected judge are exclusive")
    if cache_only:  # no claude, no API client: the store only
        return make_cache_only_judge(cfg.score, run_dir)
    if judge is None:
        if cfg.score.judge.backend == CLI_BACKEND:
            judge = make_label_judge(
                cfg.score,
                run_dir,
                concurrency=concurrency or settings.cxv_judge_concurrency,
                timeout_s=settings.cxv_claude_timeout_s,
                claude=settings.cxv_claude_bin,
            )
        elif settings.anthropic_api_key is None:
            raise PublishRefused("ANTHROPIC_API_KEY is not set; use --judge-backend claude_cli")
        else:
            client = make_client(settings.anthropic_api_key.get_secret_value())
            judge = make_label_judge(cfg.score, run_dir, client=client)
    if isinstance(judge, ClaudeCliJudge):
        log(f"label judge: claude_cli {judge.check_ready().version}, store {run_dir.name}")
    return judge


GB_PER_REDACT_WORKER = 2.0
"""Resident memory budget per redaction worker (spaCy en_core_web_lg plus Presidio)."""


def redact_workers(settings: Settings, opts: BuildOptions, log: Callable[[str], None]) -> int:
    """Worker count: option, then ``CXV_REDACT_WORKERS``, then the default; capped by free memory.

    Memory is unified on the GB10 and the watchdog floor is ``CXV_MEM_FLOOR_GB``: never plan
    workers that would take the box below it.
    """
    want = opts.redact_workers or settings.cxv_redact_workers or default_redact_workers()
    avail_gb = psutil.virtual_memory().available / 1024**3
    fits = max(1, int((avail_gb - settings.cxv_mem_floor_gb) // GB_PER_REDACT_WORKER))
    log(f"redact: {avail_gb:.1f} GB available, floor {settings.cxv_mem_floor_gb:g} GB")
    if want > fits:
        log(f"redact: {want} workers requested, {fits} fit above the memory floor")
    return min(want, fits)


def local_dir(settings: Settings, opts: BuildOptions, cfg_hash: str, cfg: DataConfig) -> Path:
    """Default build directory; a grounded ``cfg`` adds ``-t<template sha8>`` (task G.5).

    ``--out-dir`` is returned as given, without the token.

    The prompt template is not in ``data_config_hash`` (that would move every hash), so two
    grounded builds of one config with different templates would share a directory.
    """
    if opts.out_dir is not None:
        return opts.out_dir
    kind = "unscored" if opts.no_score else "stored" if opts.stored_only else "scored"
    sample = f"-limit{opts.limit}" if opts.limit is not None else ""
    sample += f"-score{opts.score_limit}" if opts.score_limit is not None else ""
    sample += f"-label{opts.label_limit}" if opts.label_limit is not None else ""
    # legacy names (test -> dev) keep the directory of builds made before the rename (task 1.6)
    legacy = "+".join(legacy_split(s) for s in opts.label_splits)
    sample += f"-ls{legacy}" if opts.label_splits != ("train",) else ""
    sample += f"-t{template_token()}" if cfg.grounded is not None else ""
    return settings.cxv_cache_dir / "data" / f"{cfg_hash}-e{opts.eval_version}-{kind}{sample}"


def _check_options(opts: BuildOptions) -> str | None:
    if opts.limit is not None and not opts.no_publish:
        return "--limit builds a sample: use it with --no-publish"
    if opts.score_limit is not None and not opts.no_publish:
        return "--score-limit builds a pilot sample: use it with --no-publish"
    if opts.score_limit is not None and opts.no_score:
        return "--score-limit needs scoring (drop --no-score)"
    if opts.stored_only and opts.no_score:
        return "--stored-only needs scoring (drop --no-score)"
    if opts.stored_only and opts.score_limit is not None:
        return "--stored-only and --score-limit are exclusive (stored-only has no pilot sample)"
    if opts.score_limit is not None and opts.score_limit < 1:
        return "--score-limit must be >= 1"
    if opts.label_limit is not None and not opts.no_publish:
        return "--label-limit builds a pilot sample: use it with --no-publish"
    if opts.label_limit is not None and opts.label_limit < 1:
        return "--label-limit must be >= 1"
    if opts.label_cache_only and not (opts.no_score or opts.stored_only):
        return (
            "--label-cache-only needs --no-score or --stored-only: without one the score stage "
            "starts claude (auth check and scoring calls); cached scores cannot cover the sample"
        )
    if opts.label_cache_only and opts.label_limit is None and not opts.label_all:
        return "--label-cache-only needs --label-limit N or --label-all (it reads, never sends)"
    if sum([opts.label_limit is not None, opts.label_all, opts.no_label]) > 1:
        return "use only one of --label-limit, --label-all, --no-label"
    if "dev" in opts.label_splits:
        return (
            "--label-splits: the split `dev` was renamed to `test` (dev -> test; eval is "
            f"unchanged): use {','.join(LABEL_SPLITS)}"
        )
    bad = [s for s in opts.label_splits if s not in LABEL_SPLITS]
    if not opts.label_splits or bad or len(set(opts.label_splits)) != len(opts.label_splits):
        return f"--label-splits takes distinct values of {','.join(LABEL_SPLITS)}"
    if opts.judge_concurrency is not None and opts.judge_concurrency < 1:
        return "--judge-concurrency must be >= 1"
    if opts.redact_workers is not None and opts.redact_workers < 1:
        return "--redact-workers must be >= 1"
    if opts.no_publish and opts.version:
        return "--version has no effect with --no-publish"
    return None


def _summary(result: BuildResult) -> dict[str, Any]:
    return {
        "scored": result.scored,
        "score_backend": result.score_backend,
        "score_limit": result.score_limit,
        "stored_only": result.stored_only,
        "partial": result.partial,
        "out_dir": str(result.out_dir),
        "stages": [s.as_dict() for s in result.stages],
        "drops": result.drops,
        "student_system_sha256": result.manifest["student_system_sha256"],
        "eval_sha256": result.eval_sha256,
    }


def _effective_batch_size(cfg: DataConfig) -> int:
    """Items per judge call: ``score.judge.batch_size`` for ``claude_cli``, else 1."""
    return cfg.score.judge.batch_size if cfg.score.judge.backend == CLI_BACKEND else 1


def run_params(cfg: DataConfig, opts: BuildOptions, workers: int | None) -> dict[str, object]:
    """Flags and judge identity of the build, logged as MLflow params (``build.*``, ``judge.*``)."""
    return {
        "build.eval_version": opts.eval_version,
        "build.limit": opts.limit,
        "build.score_limit": opts.score_limit,
        "build.label_limit": opts.label_limit,
        "build.label_all": opts.label_all,
        "build.no_label": opts.no_label,
        "build.label_splits": ",".join(opts.label_splits),
        "build.label_cache_only": opts.label_cache_only,
        "build.no_score": opts.no_score,
        "build.stored_only": opts.stored_only,
        "build.no_publish": opts.no_publish,
        "build.judge_backend": (
            None if opts.no_score else "stored" if opts.stored_only else cfg.score.judge.backend
        ),
        "build.judge_concurrency": opts.judge_concurrency,
        "build.redact_workers": workers if workers is not None else opts.redact_workers,
        "build.stage_cache": not opts.no_stage_cache,
        "judge.model": None if opts.no_score else cfg.score.judge.model,
        "judge.batch_size": None if opts.no_score else _effective_batch_size(cfg),
        "judge.rubric_sha": None if opts.no_score else rubric_sha(),
    }


def run_build(
    settings: Settings,
    opts: BuildOptions,
    log: Callable[[str], None],
    *,
    hub: HubClient | None = None,
    tracker: Tracker | None = None,
    scorer: Scorer | None = None,
    analyzer: Analyzer | None = None,
    label_judge: Scorer | None = None,
) -> Result:
    """Build (and publish unless ``--no-publish``). Returns ``(exit code, JSON payload)``.

    Every build that gets past option and judge checks has an MLflow run (``BuildRecorder``),
    published or not; it ends FINISHED, FAILED, or KILLED (Ctrl-C, usage-limit pause).
    """
    bad = _check_options(opts)
    if bad:
        return _fail(EXIT_REFUSED, bad)
    rec = BuildRecorder(log)
    try:
        with signals_as_interrupt():  # SIGTERM/SIGHUP stop the run like Ctrl-C, at any stage
            code, payload = _execute(
                settings, opts, log, rec, hub, tracker, scorer, analyzer, label_judge
            )
            rec.finish(code, payload)
    except (KeyboardInterrupt, SystemExit):  # SystemExit: redaction turns SIGTERM into it
        rec.interrupted()
        raise
    except BaseException as exc:
        rec.crashed(exc)
        raise
    finally:
        rec.close()
    return code, payload


def _execute(
    settings: Settings,
    opts: BuildOptions,
    log: Callable[[str], None],
    rec: BuildRecorder,
    hub: HubClient | None,
    tracker: Tracker | None,
    scorer: Scorer | None,
    analyzer: Analyzer | None,
    label_judge: Scorer | None,
) -> Result:
    try:
        cfg = with_backend(
            load_data_config(opts.config, env=config_env(settings, no_score=opts.no_score)),
            opts.judge_backend,
        )
        refusal = label_guard(cfg, opts) or freeze_ops.freeze_guard(cfg, opts)
        if refusal:
            return _fail(EXIT_REFUSED, refusal)
        if freeze_ops.would_freeze(cfg, opts):
            freeze_ops.check_index(settings, opts)  # an unreadable index refuses before the build
        cfg_hash = data_config_hash(cfg)
        # The loaders (`datasets`, gated xLAM) read HF_TOKEN from the process env; a token that
        # only lives in the repo .env would otherwise reach the Hub as an anonymous request.
        os.environ.setdefault("HF_TOKEN", settings.hf_token.get_secret_value())
        hub = hub or HubClient(settings.hf_token.get_secret_value())
        tracker = tracker or Tracker(settings)
        if not opts.no_publish:
            _preflight(hub, tracker, cfg, opts)
        if opts.no_score:
            log(NO_SCORE_WARNING)
        elif opts.stored_only:  # never make_scorer / check_ready: nothing here can call a judge
            if scorer is not None and not isinstance(scorer, StoredOnlyJudge):
                raise ValueError("--stored-only: only a StoredOnlyJudge may be injected")
            scorer = scorer or make_stored_scorer(cfg, settings)
            log("judge: --stored-only, reading the judge store (no claude, no API call)")
        else:
            scorer = scorer or make_scorer(cfg, settings, opts.judge_concurrency, log)
            if isinstance(scorer, ClaudeCliJudge):  # fail before the long pipeline
                info = scorer.check_ready()
                log(f"judge: claude_cli {info.version}, subscription login (no API key used)")
        git = git_state(REPO_ROOT)
        refusal = extra_guard(cfg, analyzer_injected=analyzer is not None)
        if refusal:  # after the other preflight refusals, before the MLflow run and any stage
            return _fail(EXIT_REFUSED, refusal)
        rec.begin(
            settings, tracker, cfg, cfg_hash, run_params(cfg, opts, None), git,
            publish=not opts.no_publish, ledger=attempt_ledger(settings, cfg, cfg_hash, opts),
        )  # fmt: skip
        freeze = None
        if cfg.grounded is not None:
            if freeze_ops.would_freeze(cfg, opts) and rec.run_id is None:
                return _fail(
                    EXIT_REFUSED,
                    "a build that would freeze the grounded eval needs an MLflow run (the freeze "
                    "index records it), even with --no-publish: MLflow is not reachable",
                )
            freeze = freeze_ops.make_context(settings, opts, rec, cfg_hash, git)
        rec.sync_prompts(git)
        rec.start_system_metrics(settings)
        rec.attach_judge(
            settings, cfg, None if opts.no_score else scorer, score_limit=opts.score_limit
        )
        labeller = (
            None
            if opts.no_label
            else make_labeller(
                cfg,
                settings,
                opts.judge_concurrency,
                log,
                label_judge,
                cache_only=opts.label_cache_only,
            )
        )
        rec.attach_label_judge(settings, cfg, labeller, label_limit=opts.label_limit)
        result = build_dataset(
            cfg,
            local_dir(settings, opts, cfg_hash, cfg),
            eval_version=opts.eval_version,
            limit=opts.limit,
            scorer=None if opts.no_score else scorer,
            score_limit=opts.score_limit,
            stored_only=opts.stored_only,
            label_judge=labeller,
            label_limit=opts.label_limit,
            label_all=opts.label_all,
            label_splits=opts.label_splits,
            analyzer=analyzer,
            on_stage=lambda s: log(f"stage: {s}"),
            on_note=log,
            redact_workers=lambda: redact_workers(settings, opts, log),
            stage_cache=not opts.no_stage_cache,
            on_metrics=rec.stage_metrics,
            on_progress=rec.progress,
            on_items=rec.items,
            freeze=freeze,
        )
        rec.after_build(result)
        payload = {"status": "built_local", **_summary(result)}
        if result.freeze_warnings:
            payload["warnings"] = list(result.freeze_warnings)
        if opts.no_publish:
            return 0, payload
        pub = publish(
            hub,
            tracker,
            cfg,
            result,
            git=git,
            version=opts.version,
            freeze_unscored_eval=opts.freeze_unscored_eval,
            run_id=rec.run_id,
            attempt_group=rec.scoring_group,
            allow_provisional=opts.allow_provisional,
            freeze_index=FreezeIndex(settings.cxv_runs_dir),
            card_notes=opts.card_notes,
        )
    except JudgeLimitReached as exc:
        return EXIT_ERROR, {"status": "paused_usage_limit", "reset": exc.reset, "error": str(exc)}
    except JudgeAuthError as exc:
        return _fail(EXIT_REFUSED, str(exc), exc)
    except (PublishRefused, FrozenEvalError, FreezeRefused, TrackingServerError) as exc:
        return _fail(EXIT_REFUSED, str(exc), exc)
    except (JudgeError, LoaderError, RetrieverError, TrackingError, ValueError, OSError) as exc:
        return _fail(EXIT_ERROR, f"{type(exc).__name__}: {exc}", exc)
    payload.update(
        status="published",
        version=pub.version,
        repo=pub.repo,
        revision=pub.revision,
        run_id=pub.run_id,
        eval_state=pub.eval_state,
        partial=pub.partial,
    )
    if pub.plain_eval_state is not None and pub.eval_state == "untagged_provisional":
        payload["plain_eval_state"] = pub.plain_eval_state
    if pub.grounded_eval_state is not None:
        payload["grounded_eval_state"] = pub.grounded_eval_state
    payload["deleted"] = list(pub.deleted)
    if pub.warnings:
        payload["warnings"] = [*payload.get("warnings", []), *pub.warnings]
    return 0, payload


def run_prompts_sync(
    settings: Settings, *, tracker: Tracker | None = None, git: tuple[str, bool] | None = None
) -> Result:
    """``cxv prompts sync``: register changed prompts, print ``name -> version``.

    A dirty tree registers nothing (versions name commits); the alias ``in-use`` is moved only by
    a published build from a clean tree, never here.
    """
    try:
        tracker = tracker or Tracker(settings)
        tracker.check_server()
        git = git or git_state(REPO_ROOT)
        synced = sync_prompts(tracker, git, create=not git[1], move_alias=False)
    except TrackingServerError as exc:
        return _fail(EXIT_REFUSED, str(exc), exc)
    except (TrackingError, ValueError, OSError) as exc:
        return _fail(EXIT_ERROR, f"{type(exc).__name__}: {exc}", exc)
    return 0, {
        "status": "synced",
        "git_dirty": git[1],
        "prompts": {n: {"version": s.version, "created": s.created} for n, s in synced.items()},
    }


def _preflight(hub: HubClient, tracker: Tracker, cfg: DataConfig, opts: BuildOptions) -> None:
    """Fail before the long pipeline: MLflow reachable and the (existing) repo present."""
    tracker.check_server()
    if not hub.repo_exists(cfg.output_repo, "dataset"):
        raise PublishRefused(f"dataset repo {cfg.output_repo} does not exist (it is not created)")
    tag = f"eval-v{opts.eval_version}"
    if (
        opts.no_score
        and not opts.freeze_unscored_eval
        and tag not in hub.list_tags(cfg.output_repo, "dataset")
    ):
        raise PublishRefused(
            f"an unscored build would freeze {tag}; pass --freeze-unscored-eval to accept that, "
            "or build with scores"
        )


def run_approve(
    settings: Settings,
    version: str,
    allow_unscored: bool,
    *,
    hub: HubClient | None = None,
    tracker: Tracker | None = None,
    config: Path = DEFAULT_CONFIG,
) -> Result:
    try:
        cfg = load_data_config(config, env=config_env(settings))
        hub = hub or HubClient(settings.hf_token.get_secret_value())
        tracker = tracker or Tracker(settings)
        tracker.check_server()
        done = approve(hub, tracker, cfg.output_repo, version, allow_unscored=allow_unscored)
    except (PublishRefused, TrackingServerError) as exc:
        return _fail(EXIT_REFUSED, str(exc))
    except (TrackingError, ValueError, OSError) as exc:
        return _fail(EXIT_ERROR, f"{type(exc).__name__}: {exc}")
    return 0, {
        "status": "approved",
        "version": done.version,
        "hub_tag": f"{done.version}-approved",
        "run_id": done.run_id,
        "scored": done.scored,
        "already_approved": done.already,
    }

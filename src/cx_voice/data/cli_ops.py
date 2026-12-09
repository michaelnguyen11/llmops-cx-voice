"""Glue for ``cxv data build`` and ``cxv data approve`` (task 1.7): settings, clients, exit codes.

Kept out of ``cli.py`` so the heavy imports (anthropic, mlflow, datasets) load only for these
commands, and so tests can inject the Hub, MLflow, judge and PII analyzer.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cx_voice.common.config import DataConfig, load_data_config
from cx_voice.common.env import Settings
from cx_voice.common.hub import HubClient
from cx_voice.common.judge import Judge, JudgeError, make_client
from cx_voice.common.tracking import Tracker, TrackingError, TrackingServerError
from cx_voice.data.build import BuildResult, build_dataset
from cx_voice.data.format import FrozenEvalError, data_config_hash
from cx_voice.data.loaders import LoaderError
from cx_voice.data.publish import PublishRefused, approve, publish
from cx_voice.data.redact import Analyzer
from cx_voice.data.score import make_judge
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


Result = tuple[int, dict[str, Any]]


def _fail(code: int, error: str) -> Result:
    return code, {"status": "refused" if code == EXIT_REFUSED else "error", "error": error}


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


def make_scorer(cfg: DataConfig, settings: Settings, cfg_hash: str) -> Judge:
    """Anthropic judge with a resumable store under ``$CXV_RUNS_DIR/score/<config hash>``."""
    if settings.anthropic_api_key is None:
        raise PublishRefused(
            "ANTHROPIC_API_KEY is not set (process env or repo .env); set it, or pass "
            "--no-score to build without quality scores"
        )
    client = make_client(settings.anthropic_api_key.get_secret_value())
    return make_judge(cfg.score, settings.cxv_runs_dir / "score" / cfg_hash, client=client)


def local_dir(settings: Settings, opts: BuildOptions, cfg_hash: str) -> Path:
    if opts.out_dir is not None:
        return opts.out_dir
    kind = "unscored" if opts.no_score else "scored"
    sample = f"-limit{opts.limit}" if opts.limit is not None else ""
    return settings.cxv_cache_dir / "data" / f"{cfg_hash}-e{opts.eval_version}-{kind}{sample}"


def _check_options(opts: BuildOptions) -> str | None:
    if opts.limit is not None and not opts.no_publish:
        return "--limit builds a sample: use it with --no-publish"
    if opts.no_publish and opts.version:
        return "--version has no effect with --no-publish"
    return None


def _summary(result: BuildResult) -> dict[str, Any]:
    return {
        "scored": result.scored,
        "out_dir": str(result.out_dir),
        "stages": [s.as_dict() for s in result.stages],
        "drops": result.drops,
        "student_system_sha256": result.manifest["student_system_sha256"],
        "eval_sha256": result.eval_sha256,
    }


def run_build(
    settings: Settings,
    opts: BuildOptions,
    log: Callable[[str], None],
    *,
    hub: HubClient | None = None,
    tracker: Tracker | None = None,
    scorer: Judge | None = None,
    analyzer: Analyzer | None = None,
) -> Result:
    """Build (and publish unless ``--no-publish``). Returns ``(exit code, JSON payload)``."""
    bad = _check_options(opts)
    if bad:
        return _fail(EXIT_REFUSED, bad)
    try:
        cfg = load_data_config(opts.config, env=config_env(settings, no_score=opts.no_score))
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
        elif scorer is None:
            scorer = make_scorer(cfg, settings, cfg_hash)
        result = build_dataset(
            cfg,
            local_dir(settings, opts, cfg_hash),
            eval_version=opts.eval_version,
            limit=opts.limit,
            scorer=None if opts.no_score else scorer,
            analyzer=analyzer,
            on_stage=lambda s: log(f"stage: {s}"),
        )
        payload = {"status": "built_local", **_summary(result)}
        if opts.no_publish:
            return 0, payload
        pub = publish(
            hub,
            tracker,
            cfg,
            result,
            git=git_state(REPO_ROOT),
            version=opts.version,
            freeze_unscored_eval=opts.freeze_unscored_eval,
        )
    except (PublishRefused, FrozenEvalError, TrackingServerError) as exc:
        return _fail(EXIT_REFUSED, str(exc))
    except (JudgeError, LoaderError, TrackingError, ValueError, OSError) as exc:
        return _fail(EXIT_ERROR, f"{type(exc).__name__}: {exc}")
    payload.update(
        status="published",
        version=pub.version,
        repo=pub.repo,
        revision=pub.revision,
        run_id=pub.run_id,
        eval_state=pub.eval_state,
    )
    return 0, payload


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

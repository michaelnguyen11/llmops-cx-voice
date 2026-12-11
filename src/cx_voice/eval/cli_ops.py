"""``cxv eval grounded`` (task G.7): options, judge set-up and exit codes for the comparison report.

Exit codes (spec 1): ``0`` ok, ``2`` a model fails a grounded hard limit, ``3`` refused
(preconditions: inputs, ``--judge-limit`` without ``--judge``, no judge model, judge not logged
in / no API key), ``1`` other errors (a usage-limit pause is ``1`` with ``status:
paused_usage_limit``; finished verdicts are kept in the store and a re-run resumes).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from cx_voice.common.config import JudgeBackend, JudgeConfig
from cx_voice.common.env import Settings, SettingsError, load_settings, resolve_runs_dir
from cx_voice.common.judge import CLI_BACKEND, JudgeError, Scorer, make_client
from cx_voice.common.judge_cli import ClaudeCliJudge, JudgeAuthError, JudgeLimitReached
from cx_voice.common.schemas import EvalItem
from cx_voice.eval import grounded_l2 as l2
from cx_voice.eval.grounded_compare import (
    EXIT_ERROR,
    EXIT_REFUSED,
    CompareOptions,
    JudgeFn,
    PreconditionError,
    run,
    sampled_scores,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "eval"


@dataclass
class GroundedOptions:
    eval_path: Path
    replies: Sequence[str]
    judge: bool = False
    judge_limit: int | None = None
    judge_backend: str | None = None
    judge_concurrency: int | None = None
    name: str = "latest"
    out_dir: Path = DEFAULT_OUT_DIR
    seed: int = 0
    judge_models: Sequence[str] = field(default_factory=tuple)
    """Judge only these replies (default: all)."""
    notes: Sequence[str] = field(default_factory=tuple)
    allow_provisional: bool = False
    """Accept a provisional, superseded or unregistered eval file (G.11)."""
    runs_dir: Path | None = None
    """Freeze index root (default: ``CXV_RUNS_DIR`` of the env / repo ``.env``)."""


def judge_config(opts: GroundedOptions, settings: Settings) -> JudgeConfig:
    backend = cast(JudgeBackend, opts.judge_backend or CLI_BACKEND)
    return JudgeConfig(backend=backend, model=settings.cxv_judge_model or "none")


def make_judge(opts: GroundedOptions, settings: Settings, log: Callable[[str], None]) -> Scorer:
    """The L2 judge (default ``claude_cli``); refuses without a model, key or login."""
    cfg = judge_config(opts, settings)
    backend = cfg.backend
    if backend == CLI_BACKEND:
        judge = l2.make_grounded_judge(
            cfg,
            settings.cxv_runs_dir,
            concurrency=opts.judge_concurrency or settings.cxv_judge_concurrency,
            timeout_s=settings.cxv_claude_timeout_s,
            claude=settings.cxv_claude_bin,
        )
        assert isinstance(judge, ClaudeCliJudge)
        log(f"grounded judge: claude_cli {judge.check_ready().version}, {l2.run_name(cfg)}")
        return judge
    if settings.anthropic_api_key is None:
        raise JudgeAuthError("ANTHROPIC_API_KEY is not set; use --judge-backend claude_cli")
    client = make_client(settings.anthropic_api_key.get_secret_value())
    return l2.make_grounded_judge(cfg, settings.cxv_runs_dir, client=client)


def judge_fn(
    scorer: Scorer, opts: GroundedOptions, cfg: JudgeConfig, log: Callable[[str], None]
) -> JudgeFn:
    def go(
        items: Sequence[EvalItem], replies: Mapping[str, Mapping[str, str]]
    ) -> tuple[dict[str, list[l2.L2Score]], str]:
        unknown = set(opts.judge_models) - set(replies)
        if unknown:
            raise PreconditionError(f"--judge-model names no --replies: {sorted(unknown)}")
        chosen = {
            m: r for m, r in replies.items() if not opts.judge_models or m in opts.judge_models
        }
        sample = l2.judge_sample(items, opts.judge_limit, opts.seed)
        log(f"grounded judge: {len(sample)} items x {len(chosen)} models")
        stats: dict[str, int] = {}
        scores = l2.judge_replies(sample, chosen, scorer, stats)
        text = (
            f"{cfg.backend} `{cfg.model}`, rubric sha256 `{l2.rubric_sha256()[:16]}`, spec digest "
            f"`{l2.build_spec(cfg).digest()}`, "
            f"{len(sample)} of {len(items)} items (seed {opts.seed}); {stats.get('verdicts', 0)} "
            f"verdicts, thinking tokens reported {stats.get('thinking_tokens', 0)}"
        )
        return sampled_scores(items, scores), text

    return go


def run_grounded(
    opts: GroundedOptions,
    log: Callable[[str], None],
    *,
    settings: Settings | None = None,
    scorer: Scorer | None = None,
) -> tuple[int, dict[str, Any]]:
    """``(exit code, JSON payload)`` of ``cxv eval grounded``."""
    try:
        if (opts.judge_limit is not None or opts.judge_models) and not opts.judge:
            raise PreconditionError("--judge-limit and --judge-model need --judge")
        if opts.judge_limit is not None and opts.judge_limit < 1:
            raise PreconditionError("--judge-limit must be >= 1")
        fn: JudgeFn | None = None
        if opts.judge:
            settings = settings or load_settings()
            cfg = judge_config(opts, settings)
            l2.build_spec(cfg)  # refuses a missing model before any call
            scorer = scorer or make_judge(opts, settings, log)
            fn = judge_fn(scorer, opts, cfg, log)
        runs_dir = opts.runs_dir or (settings.cxv_runs_dir if settings else resolve_runs_dir())
        compare_opts = CompareOptions(
            opts.eval_path,
            opts.replies,
            opts.out_dir,
            opts.name,
            opts.seed,
            opts.notes,
            runs_dir,
            opts.allow_provisional,
        )
        return run(compare_opts, fn)
    except (PreconditionError, JudgeAuthError, l2.JudgeModelMissing) as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except JudgeLimitReached as exc:
        return EXIT_ERROR, {"status": "paused_usage_limit", "reset": exc.reset, "error": str(exc)}
    except JudgeError as exc:
        return EXIT_ERROR, {"status": "error", "error": str(exc)}
    except SettingsError as exc:
        return EXIT_REFUSED, {"status": "refused", "error": str(exc)}
    except (ValueError, OSError) as exc:
        return EXIT_ERROR, {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

"""``cxv data build`` pipeline (task 1.7, FR-D1-D9): load, clean, redact, de-macro, score, format.

:func:`build_dataset` runs the stages in that order and writes the dataset directory (files from
``format.write_dataset`` plus the ``build`` section of ``manifest.json``: per-stage counts, drop
reasons, whether the data was scored). Publishing is :mod:`cx_voice.data.publish`.

With ``score.max_turns`` set, a ``sample`` stage runs between de-macro and score
(:mod:`cx_voice.data.sample`, ADR-017): it keeps a budget-sized set of whole voice conversations,
and everything after it (score, SFT, OPSD, eval) sees only that set.

Scoring needs a judge backend (Claude CLI on the subscription, or the Anthropic API).
``scorer=None`` builds *without scores* (``--no-score``): every
target is kept, the manifest says ``scored: false`` and ``approve`` refuses it by default.
Host code only: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

from cx_voice.common import schemas as schemas_mod
from cx_voice.common.config import DataConfig, SourceRole
from cx_voice.common.judge import JudgeItem, Scorer
from cx_voice.common.prompts import (
    PERSONA_PATH,
    SOURCE_CONTEXT_PATH,
    persona_record,
    source_context,
)
from cx_voice.common.schemas import Conversation
from cx_voice.data import clean as clean_mod
from cx_voice.data import demacro as demacro_mod
from cx_voice.data import redact as redact_mod
from cx_voice.data import sample as sample_mod
from cx_voice.data import score as score_mod
from cx_voice.data import splits as splits_mod
from cx_voice.data import stage_cache as sc
from cx_voice.data import variants as variants_mod
from cx_voice.data.clean import CleanReport, clean_all, roles_by_source
from cx_voice.data.demacro import DemacroReport, demacro_all
from cx_voice.data.eval_freeze import FreezeContext
from cx_voice.data.format import (
    MANIFEST,
    FormatReport,
    FormattedDataset,
    MixError,
    format_dataset,
    load_persona,
    mix_error_message,
    sft_mix_error_message,
    write_dataset,
)
from cx_voice.data.grounded import GroundedResult, run_retrieve, run_variants
from cx_voice.data.label import label_conversations
from cx_voice.data.loaders import load_source
from cx_voice.data.loaders.base import drop_counts, reset_drops
from cx_voice.data.progress import Progress
from cx_voice.data.redact import Analyzer, AnalyzerFactory, RedactReport, redact_all
from cx_voice.data.review import UNREVIEWED, Reviewer, review_rubrics
from cx_voice.data.sample import PassReport, SampleReport, sample_for_scoring, score_pass_rates
from cx_voice.data.score import (
    ScoreReport,
    StoredOnlyJudge,
    review_sample,
    score_conversations,
)
from cx_voice.data.stage_cache import StageCache
from cx_voice.data.target_rules import strip_signatures

log = logging.getLogger(__name__)

STAGES = ("load", "clean", "redact", "demacro", "score", "format")
"""Stages of every build. ``sample`` (between demacro and score) runs only with a budget."""
STEP_ORDER = ("load", "clean", "redact", "demacro", "sample", "score", "format")
"""MLflow step of each stage's metrics; ``sample`` (budget builds only) sits before ``score``."""
LANG_ROOTS = ("lingua-language-detector",)
REDACT_ROOTS = ("presidio-analyzer", "spacy")
REDACT_EXTRA_LIBRARIES = (
    "en-core-web-lg",
    "faker",
    "phonenumbers",
    "regex",
    "tldextract",
    "thinc",
    "blis",
    "numpy",
)
WorkerCount = int | Callable[[], int]
StageMetrics = Callable[[Mapping[str, float], int], None]
"""``(metrics, step)``: logged live as each stage ends (step = stage number)."""
ProgressMetric = Callable[[str, int, int], None]
StageItems = Callable[[str, Sequence[JudgeItem]], None]
"""``(stage, items)``: the judge items of the ``score`` or ``label`` stage, before they run."""
"""``(stage, done, total)`` conversations."""


@dataclass
class StageCount:
    """One stage: conversations in and out, and by source."""

    stage: str
    n_in: int | None
    n_out: int
    by_source: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "in": self.n_in,
            "out": self.n_out,
            "by_source": self.by_source,
        }


@dataclass
class BuildResult:
    out_dir: Path
    manifest: dict[str, Any]
    dataset: FormattedDataset
    stages: list[StageCount]
    metrics: dict[str, float]
    drops: dict[str, int]
    scored: bool
    score_model: str | None
    score_backend: str | None
    score_cli_version: str | None
    score_limit: int | None
    min_score: float | None
    source_revisions: dict[str, list[str]]
    reports: dict[str, Any] = field(default_factory=dict)
    stage_info: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Per cacheable stage: ``key`` (hash) and whether it was ``cached``."""
    redact_workers: int | None = None
    """Worker count used by redaction (``None``: redaction came from the stage cache)."""
    grounded: GroundedResult | None = None
    """Retrieve stage output (``data.grounded`` set), ADR-018."""
    unknown_context_sources: list[str] = field(default_factory=list)
    """``source_context.yaml`` sources the data config does not list (warned, not an error)."""
    review_sample: dict[str, list[Any]] = field(default_factory=dict)
    """Up to 50 redacted, scored turns as table columns (empty for an unscored build)."""
    stored_only: bool = False
    """``--stored-only``: scores came from the judge store only (no judge call)."""
    partial: bool = False
    """Stored-only build with eligible turns left unscored: publishable only as a PARTIAL version
    (no eval file, no ``eval-vE`` tag) and never approvable."""
    turns_scored: int = 0
    freeze_warnings: list[str] = field(default_factory=list)
    """Warnings of the grounded eval freeze (adopted but provisional, artifact not logged)."""
    turns_total: int = 0
    """Valid verdicts / eligible agent turns of the score stage."""

    @property
    def eval_sha256(self) -> str:
        return str(
            self.manifest["files"][f"eval/eval-v{self.dataset.eval_version}.jsonl"]["sha256"]
        )


def _by_source(convs: Sequence[Conversation]) -> dict[str, int]:
    return dict(sorted(Counter(c.source for c in convs).items()))


def _count(stage: str, n_in: int | None, convs: Sequence[Conversation]) -> StageCount:
    return StageCount(stage, n_in, len(convs), _by_source(convs))


def _format_by_source(ds: FormattedDataset) -> dict[str, int]:
    out: Counter[str] = Counter()
    for per_source in ds.split_counts.values():
        out.update(per_source)
    return dict(sorted(out.items()))


def _check_base_sources(
    cfg: DataConfig,
    roles: Mapping[str, SourceRole],
    convs: Sequence[Conversation],
    *,
    pilot: bool,
    note: Callable[[str], None],
) -> None:
    """Fail early (before any judge call) when a base source has no rows after demacro.

    Only when the OPD mix gives base a weight > 0. Pilot builds warn instead of failing.
    """
    if float(cfg.mix.opd_prompts.get("base", 0)) <= 0:
        return
    have = {c.source for c in convs}
    empty = sorted(
        n for n, r in roles.items() if r == "base" and cfg.sources[n].weight > 0 and n not in have
    )
    if not empty:
        return
    msg = (
        f"base source(s) {empty} have no rows after clean/redact/demacro but the opsd mix gives "
        "base weight > 0; check the source (load or clean drops) or raise --limit / --score-limit "
        "if this is a pilot build"
    )
    if not pilot:
        raise MixError(msg)
    note(f"WARNING: {msg}")


def load_all(cfg: DataConfig, limit: int | None) -> list[Conversation]:
    """Stage 1: every configured source, in config order (``limit`` per source).

    ``grounded``-role sources are skipped: only the grounded build reads them (ADR-018).
    """
    out: list[Conversation] = []
    for name, src in cfg.sources.items():
        if src.role == "grounded":
            continue
        out.extend(load_source(name, src, limit=limit))
    return out


def source_revisions(convs: Sequence[Conversation]) -> dict[str, list[str]]:
    """Dataset revisions (``meta.hf_revision`` / ``meta.git_commit``) seen per source."""
    seen: dict[str, set[str]] = {}
    for c in convs:
        meta = c.meta or {}
        for key in ("hf_revision", "git_commit"):
            if meta.get(key):
                seen.setdefault(c.source, set()).add(str(meta[key]))
    return {k: sorted(v) for k, v in sorted(seen.items())}


def _drop_reasons(
    loader: dict[str, int],
    clean: CleanReport,
    demacro: DemacroReport,
    fmt: FormatReport,
) -> dict[str, int]:
    out: dict[str, int] = {f"load.{k}": v for k, v in loader.items()}
    out.update({f"clean.{k}": v for k, v in clean.dropped.items()})
    out.update({f"demacro.{k}": v for k, v in demacro.dropped.items()})
    out.update({f"format.skipped.{k}": v for k, v in fmt.skipped.items()})
    out.update({f"format.excluded.{k}": v for k, v in fmt.excluded.items()})
    return dict(sorted(out.items()))


@dataclass
class _Stage:
    """Result of one cacheable stage: output, its report and the sha256 of the saved output."""

    convs: list[Conversation]
    report: Any
    sha: str
    key: str
    cached: bool


def unknown_context_sources(cfg: DataConfig, context_path: Path = SOURCE_CONTEXT_PATH) -> list[str]:
    """Sources of ``source_context.yaml`` that the data config does not list, warned once each.

    The yaml is global, so a source can be absent from one config legitimately (a warning, not an
    error); a typo such as ``twiter`` shows up the same way. Touches no row, and lives here, not
    in ``format.py``, whose source is part of the retrieve stage-cache key.
    """
    names = sorted(source_context(context_path)["sources"])
    unknown = [n for n in names if n not in cfg.sources]
    for name in unknown:
        log.warning("source_context.yaml source %r is not a source of the data config", name)
    return unknown


def _code(
    module: Any, libraries: Sequence[str] = (), *, also: Sequence[Any] = ()
) -> dict[str, Any]:
    """Code version of a stage: its module (and ``also`` modules it depends on), the contracts and
    the cache format itself."""
    return sc.code_version([module, *also, schemas_mod, sc], libraries)


def _run_stage[R](
    cache: StageCache,
    name: str,
    *,
    input_sha: str,
    config: Any,
    code: dict[str, Any],
    report_cls: type[R],
    compute: Callable[[R], list[Conversation]],
    note: Callable[[str], None],
) -> _Stage:
    """Run ``compute`` or reuse the saved output of an identical earlier run (same key)."""
    key = sc.stage_key(input_sha, config, code)
    hit = cache.load(name, key)
    if hit is not None:
        note(f"{name} (cached)")
        return _Stage(hit.convs, sc.report_from_json(report_cls, hit.report), hit.sha256, key, True)
    note(name)
    report = report_cls()
    out = compute(report)
    blob = sc.jsonl_bytes(out)
    cache.save(name, key, blob, len(out), sc.report_to_json(report))
    return _Stage(out, report, sc.sha256_hex(blob), key, False)


def _redact_identity(
    analyzer: Analyzer | None,
    analyzer_id: str | None,
    factory: AnalyzerFactory | None,
) -> str | None:
    """Cache identity of the analyzer: the default Presidio setup, a named one, or ``None``.

    Anything injected (an instance or a factory) is cached only when ``analyzer_id`` names it, so
    a fake analyzer's output is never served to a real build.
    """
    if analyzer is None and factory is None:
        return "presidio"
    return analyzer_id


def _sample_key(input_sha: str, cfg: DataConfig) -> str:
    """Stage key of the sample: its input, the budget, seed and per-source sample settings."""
    config = {
        "max_turns": cfg.score.max_turns,
        "seed": cfg.split.seed,
        "sources": {
            name: {"role": s.role, "sample": s.sample, "weight": s.weight}
            for name, s in sorted(cfg.sources.items())
        },
    }
    return sc.stage_key(
        input_sha, config, _code(sample_mod, also=(clean_mod, score_mod, splits_mod))
    )


def _resolve_workers(workers: WorkerCount) -> int:
    return workers() if callable(workers) else workers


@dataclass
class _Clean:
    """Clean stage outcome. ``convs`` is ``None`` when redact came from the cache."""

    convs: list[Conversation] | None
    report: CleanReport
    n_out: int
    by_source: dict[str, int]
    sha: str
    key: str
    cached: bool


def _clean_stage(
    cache: StageCache,
    cfg: DataConfig,
    roles: dict[str, Any],
    loaded: list[Conversation],
    *,
    redact_hit: Callable[[str], Any],
    emit: Callable[[str], None],
    note: Callable[[str], None],
) -> _Clean:
    """Clean, or skip it when its key and the redact key (``redact_hit(sha)``) both match.

    Only the meta is saved (never the unredacted text). On a redact miss clean is recomputed.
    """
    config = {"clean": cfg.clean.model_dump(mode="json"), "roles": roles}
    key = sc.stage_key(
        sc.sha256_hex(sc.jsonl_bytes(loaded)),
        config,
        _code(clean_mod, sc.runtime_libraries(LANG_ROOTS, ())),
    )
    meta = cache.load_meta("clean", key)
    if meta is not None and redact_hit(str(meta["sha256"])) is not None:
        note("clean (cached)")
        rep = sc.report_from_json(CleanReport, meta["report"])
        return _Clean(None, rep, int(meta["n"]), meta["by_source"], meta["sha256"], key, True)
    note("clean" if meta is None else "clean (recompute: its output is never stored)")
    rep = CleanReport()
    prog = Progress("clean", len(loaded), emit=emit)
    cleaned = clean_all(prog.wrap(loaded), cfg.clean, roles=roles, report=rep)
    sha = sc.sha256_hex(sc.jsonl_bytes(cleaned))
    by_source = _by_source(cleaned)
    cache.save_meta(
        "clean",
        key,
        {
            "n": len(cleaned),
            "by_source": by_source,
            "sha256": sha,
            "report": sc.report_to_json(rep),
        },
    )
    return _Clean(cleaned, rep, len(cleaned), by_source, sha, key, False)


def stage_step(name: str) -> int:
    """MLflow step of a stage: its place in ``STEP_ORDER``; a stage not listed there gets the step
    after the last one, never an error."""
    return STEP_ORDER.index(name) + 1 if name in STEP_ORDER else len(STEP_ORDER) + 1


class _Lap:
    """Seconds since the previous call (stages run one after the other)."""

    def __init__(self) -> None:
        self._last = time.monotonic()

    def __call__(self) -> float:
        now = time.monotonic()
        seconds, self._last = now - self._last, now
        return seconds


def _stage_metrics(
    name: str, n_in: int | None, n_out: int, seconds: float, extra: Mapping[str, float]
) -> dict[str, float]:
    out = {f"stage.{name}.out": float(n_out), f"stage.{name}.seconds": round(seconds, 3)}
    if n_in is not None:
        out[f"stage.{name}.in"] = float(n_in)
    out.update(extra)
    return out


def _fraction(cb: ProgressMetric | None, stage: str, total: int) -> Callable[[int], None] | None:
    """``on_progress`` callback (increments) that reports ``(stage, done, total)``."""
    if cb is None:
        return None
    done = 0

    def advance(n: int = 1) -> None:
        nonlocal done
        done += n
        cb(stage, done, total)

    return advance


def _both(a: Callable[[int], None], b: Callable[[int], None] | None) -> Callable[[int], None]:
    if b is None:
        return a

    def call(n: int = 1) -> None:
        a(n)
        b(n)

    return call


def _last_build_state(out_dir: Path) -> Literal["partial", "complete"] | None:
    """How the build last written to ``out_dir`` ended: ``partial`` (its eval file froze nothing),
    ``complete``, or ``None`` (no finished manifest)."""
    try:
        build = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")).get("build")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(build, dict):
        return None
    return "partial" if build.get("partial") else "complete"


def build_dataset(
    cfg: DataConfig,
    out_dir: Path,
    *,
    eval_version: int,
    limit: int | None = None,
    scorer: Scorer | None = None,
    score_limit: int | None = None,
    stored_only: bool = False,
    reviewer: Reviewer | None = None,
    label_judge: Scorer | None = None,
    label_limit: int | None = None,
    label_all: bool = False,
    label_splits: Sequence[str] = ("train",),
    analyzer: Analyzer | None = None,
    persona_path: Path = PERSONA_PATH,
    on_stage: Callable[[str], None] | None = None,
    on_note: Callable[[str], None] | None = None,
    redact_workers: WorkerCount = 1,
    analyzer_factory: AnalyzerFactory | None = None,
    stage_cache: bool = True,
    analyzer_id: str | None = None,
    on_metrics: StageMetrics | None = None,
    on_progress: ProgressMetric | None = None,
    on_items: StageItems | None = None,
    freeze: FreezeContext | None = None,
) -> BuildResult:
    """Run the stages in order and write ``out_dir``. ``scorer=None`` means no scores.
    ``reviewer`` is the strict review of the final replies (:mod:`cx_voice.data.review`).

    ``stored_only`` (``--stored-only``) needs a :class:`~cx_voice.data.score.StoredOnlyJudge`: only
    verdicts already in the store are used and the rest stay unscored (``unscored.stored_only``).
    It is not a pilot, but the result is ``partial`` while any eligible turn is unscored.

    ``redact_workers > 1`` redacts in that many processes (identical output; the default Presidio
    analyzer only); a callable is evaluated just before redaction runs (not on a cache hit).
    ``redact`` and ``demacro`` save their output under ``out_dir/.stages`` and reuse it when the
    input, config and code are unchanged, unless ``stage_cache`` is False; ``clean`` saves only a
    meta file (its output is unredacted text). An injected ``analyzer`` or ``analyzer_factory`` is
    cached only when ``analyzer_id`` names it.

    ``on_metrics`` gets rows in/out and seconds of each stage (plus the stage report's counters)
    as the stage ends; ``on_progress`` gets redaction progress. Both are for MLflow (task 1.7).
    """
    if stored_only and not isinstance(scorer, StoredOnlyJudge):
        raise ValueError("stored_only needs a StoredOnlyJudge scorer (it can never call a judge)")
    if stored_only and score_limit is not None:
        raise ValueError("stored_only and score_limit are exclusive")
    persona_rec = persona_record(persona_path)  # task 3.6: fail before any stage runs
    note = on_stage or (lambda _s: None)
    lap = _Lap()

    def stage_done(
        name: str, n_in: int | None, n_out: int, extra: Mapping[str, float] | None = None
    ) -> None:
        if on_metrics is not None:
            on_metrics(_stage_metrics(name, n_in, n_out, lap(), extra or {}), stage_step(name))

    emit = on_note or (lambda m: log.info("%s", m))
    cache = StageCache(out_dir, reuse=stage_cache)
    reset_drops()  # the loaders count into a process-wide counter: start every build at zero
    roles = roles_by_source(cfg.sources)
    stages: list[StageCount] = []

    note("load")
    # a pilot build (--limit, --score-limit, --label-limit) is never published. Grounded targets
    # are the real replies, unchanged (ADR-018 amendment 3), so a --label-all build is a full one
    pilot = limit is not None or score_limit is not None or label_limit is not None
    loaded = load_all(cfg, limit)
    stages.append(_count("load", None, loaded))
    stage_done("load", None, len(loaded))
    loader_drops = drop_counts()

    ident = _redact_identity(analyzer, analyzer_id, analyzer_factory)
    redact_cache = StageCache(out_dir, enabled=ident is not None, reuse=stage_cache)
    redact_config = {
        "redact": cfg.redact.model_dump(mode="json"),
        "seed": cfg.split.seed,
        "id": ident,
    }
    libs = sc.runtime_libraries(REDACT_ROOTS, REDACT_EXTRA_LIBRARIES)
    redact_code = _code(redact_mod, libs)

    looked_up: dict[str, Any] = {}

    def redact_hit(clean_sha: str) -> Any:
        """The saved redact stage for this clean output; each checkpoint is read at most once."""
        if clean_sha not in looked_up:
            key = sc.stage_key(clean_sha, redact_config, redact_code)
            looked_up[clean_sha] = redact_cache.load("redact", key)
        return looked_up[clean_sha]

    clean = _clean_stage(cache, cfg, roles, loaded, redact_hit=redact_hit, emit=emit, note=note)
    cleaned, clean_rep = clean.convs, clean.report
    stages.append(StageCount("clean", len(loaded), clean.n_out, clean.by_source))
    stage_done("clean", len(loaded), clean.n_out, clean.report.as_metrics())

    used_workers: int | None = None
    rkey = sc.stage_key(clean.sha, redact_config, redact_code)
    hit = redact_hit(clean.sha)
    if hit is not None:
        note("redact (cached)")
        redacted, redact_rep = hit.convs, sc.report_from_json(RedactReport, hit.report)
        red_sha, red_cached = hit.sha256, True
    else:
        if cleaned is None:  # clean only skips itself on a redact hit: never reached
            raise RuntimeError("redact stage cache entry vanished after clean was skipped")
        note("redact")
        used_workers = _resolve_workers(redact_workers)
        emit(f"redact: {used_workers} worker(s)" if used_workers > 1 else "redact: serial")
        redact_rep = RedactReport()
        prog = Progress("redact", len(cleaned), emit=emit)
        redacted = redact_all(
            cleaned,
            cfg.redact,
            report=redact_rep,
            seed=cfg.split.seed,
            analyzer=analyzer,
            workers=used_workers,
            analyzer_factory=analyzer_factory,
            on_progress=_both(prog.advance, _fraction(on_progress, "redact", len(cleaned))),
        )
        blob = sc.jsonl_bytes(redacted)
        redact_cache.save("redact", rkey, blob, len(redacted), sc.report_to_json(redact_rep))
        red_sha, red_cached = sc.sha256_hex(blob), False
    stages.append(_count("redact", clean.n_out, redacted))
    stage_done("redact", clean.n_out, len(redacted), redact_rep.as_metrics())

    dem = _run_stage(
        cache,
        "demacro",
        input_sha=red_sha,
        config={"demacro": cfg.demacro.model_dump(mode="json"), "roles": roles},
        code=_code(demacro_mod),
        report_cls=DemacroReport,
        compute=lambda rep: demacro_all(redacted, cfg.demacro, roles=roles, report=rep),
        note=note,
    )
    demacroed, demacro_rep = dem.convs, dem.report
    stages.append(_count("demacro", len(redacted), demacroed))
    stage_done("demacro", len(redacted), len(demacroed), demacro_rep.as_metrics())
    stage_info: dict[str, dict[str, Any]] = {
        "clean": {"key": clean.key, "cached": clean.cached},
        "redact": {"key": rkey, "cached": red_cached, "enabled": ident is not None},
        "demacro": {"key": dem.key, "cached": dem.cached},
    }

    _check_base_sources(cfg, roles, demacroed, pilot=pilot, note=emit)

    sample_rep: SampleReport | None = None
    to_score = demacroed
    if cfg.score.max_turns is not None:
        note("sample")
        sample_rep = SampleReport()
        to_score = sample_for_scoring(demacroed, cfg, sample_rep)
        stages.append(_count("sample", len(demacroed), to_score))
        # Not cached (it is cheap), but keyed like a stage so that lineage, and any later cached
        # stage built on it, changes with the budget, the sources sampled or their weights.
        stage_info["sample"] = {"key": _sample_key(dem.sha, cfg), "cached": False}
        stage_done("sample", len(demacroed), len(to_score), sample_rep.as_metrics())
        emit(
            f"sample: {sample_rep.turns_to_score}/{cfg.score.max_turns} turns to score, "
            f"{len(to_score)}/{len(demacroed)} conversations kept"
        )
        for name in sample_rep.empty_sampled:
            emit(
                f"WARNING: sample: sampled source {name!r} ends with 0 conversations "
                "(no room left in score.max_turns, or no conversation fits its share)"
            )

    note("score" if scorer is not None else "score (skipped: no scores)")
    score_rep = ScoreReport()
    scored_convs = (
        to_score
        if scorer is None
        else score_conversations(
            to_score,
            cfg.score,
            scorer,
            roles=roles,
            report=score_rep,
            score_limit=score_limit,
            on_plan=emit,
            on_items=None if on_items is None else partial(on_items, "score"),
        )
    )
    stages.append(
        _count("score" if scorer is not None else "score_skipped", len(to_score), scored_convs)
    )
    pass_rep: PassReport | None = score_pass_rates(scored_convs, cfg) if scorer else None
    score_metrics = {**score_rep.as_metrics(), **(pass_rep.as_metrics() if pass_rep else {})}
    stage_done("score", len(to_score), len(scored_convs), score_metrics if scorer else None)

    note("format")
    # after scoring: the judge store is keyed by the text the judge saw
    scored_convs, n_signatures = strip_signatures(scored_convs, roles)
    fmt_rep = FormatReport(signatures_stripped=n_signatures)
    ds = format_dataset(
        scored_convs,
        cfg,
        eval_version=eval_version,
        persona=load_persona(persona_path),
        report=fmt_rep,
        strict_mix=not pilot,
        reviewer=reviewer,
    )
    unreviewed = sum(n for k, n in fmt_rep.review.items() if k.endswith(UNREVIEWED))
    is_partial = stored_only and (score_rep.eligible_turns > score_rep.scored or unreviewed > 0)
    # a partial build freezes no eval set, so a dir whose last build was partial (or that has no
    # finished build, when this one is partial) holds a leftover eval file that is overwritten; a
    # dir whose last build was complete keeps its check, also against a partial build
    last = _last_build_state(out_dir)
    check_frozen = last == "complete" or (last is None and not is_partial)
    ds.persona = persona_rec  # task 3.6: the persona in the teacher_prompt rows
    if ds.mix.get("empty_sources"):
        emit("WARNING: " + mix_error_message(ds.mix["empty_sources"], ds.mix["available"]))
    sft_mix = ds.mix.get("sft")
    if sft_mix and sft_mix["actual"] == 0 and sft_mix["base_share"] > 0:  # pilot builds only
        emit(
            "WARNING: "
            + sft_mix_error_message(
                sft_mix["base_share"],
                sft_mix["requested"],
                sft_mix["available"],
                sft_mix["excluded_near_dup_eval"],
            )
        )
    by_source = _format_by_source(ds)
    stages.append(StageCount("format", len(scored_convs), sum(by_source.values()), by_source))
    unknown_ctx = unknown_context_sources(cfg)
    fmt_metrics = fmt_rep.as_metrics()
    if unknown_ctx:
        fmt_metrics["format.unknown_context_sources"] = len(unknown_ctx)
    stage_done("format", len(scored_convs), sum(by_source.values()), fmt_metrics)

    grounded: GroundedResult | None = None
    grounded_manifest: dict[str, Any] | None = None
    if cfg.grounded is not None:  # after the split: eval rows get their own retrieval (ADR-018)
        grounded = run_retrieve(cfg, out_dir, limit=limit, stage_cache=stage_cache, note=note)
        stages.append(_count("retrieve", None, grounded.convs))
        stage_info["retrieve"] = {"key": grounded.key, "cached": grounded.cached}
        if label_judge is not None:  # G.3: verdicts are cached by the judge store, not the stage
            note("label")
            labelled, lrep = label_conversations(
                grounded.convs,
                grounded.chunks,
                cfg.score,
                label_judge,
                seed=cfg.split.seed,
                limit=label_limit,
                label_all=label_all,
                splits=label_splits,
                on_plan=emit,
                on_items=None if on_items is None else partial(on_items, "label"),
            )
            grounded = replace(grounded, convs=labelled, label=lrep)
            grounded_manifest = run_variants(
                cfg,
                out_dir,
                grounded,
                persona=load_persona(persona_path),
                persona_meta=ds.persona,
                eval_version=eval_version,
                pilot=pilot,
                note=note,
                scored=scorer is not None and not is_partial,
                check_frozen=check_frozen,
                freeze=freeze,
                partial=is_partial,
            )

    note("write")
    manifest = write_dataset(ds, out_dir, check_frozen=check_frozen)
    scored = scorer is not None
    revisions = source_revisions(loaded)
    drops = _drop_reasons(loader_drops, clean_rep, demacro_rep, fmt_rep)
    metrics: dict[str, float] = {}
    for rep in (clean_rep, redact_rep, demacro_rep, fmt_rep):
        metrics.update(rep.as_metrics())
    if scored:
        metrics.update(score_rep.as_metrics())
    if sample_rep is not None:
        metrics.update(sample_rep.as_metrics())
    if pass_rep is not None:
        metrics.update(pass_rep.as_metrics())
    metrics.update({f"load.drop.{k}": float(v) for k, v in loader_drops.items()})
    if grounded is not None:
        metrics.update(grounded.report.as_metrics())
        if grounded.label is not None:
            metrics.update(grounded.label.as_metrics())
        if grounded_manifest is not None:
            metrics.update(variants_mod.manifest_metrics(grounded_manifest))
    if stored_only:
        metrics["score.partial"] = float(is_partial)
    for st in stages:
        metrics[f"stage.{st.stage}.out"] = float(st.n_out)
    manifest["build"] = {
        "scored": scored,
        "review": dict(sorted(fmt_rep.review.items())) if reviewer is not None else None,
        "review_rubrics": review_rubrics() if reviewer is not None else None,
        "score_model": cfg.score.judge.model if scored else None,
        "score_backend": score_rep.backend if scored else None,
        "score_cli_version": (score_rep.cli_version or None) if scored else None,
        "score_limit": score_limit,
        "stored_only": stored_only,
        "partial": is_partial,
        "turns_scored": score_rep.scored if stored_only else None,
        "turns_total": score_rep.eligible_turns if stored_only else None,
        "min_score": cfg.score.min_score if scored else None,
        "limit": limit,
        "stages": [s.as_dict() for s in stages],
        "drops": drops,
        "source_revisions": revisions,
        "stage_cache": stage_info,
        "redact_workers": used_workers,
    }
    if sample_rep is not None:
        manifest["build"]["sample"] = sample_rep.as_dict()
    if pass_rep is not None:
        manifest["build"]["score_pass"] = pass_rep.as_dict()
    if grounded is not None:
        manifest["build"]["grounded"] = grounded.report.as_dict()
        if grounded.label is not None:
            manifest["build"]["grounded"]["label"] = grounded.label.as_dict()
        if grounded_manifest is not None:  # full detail in grounded/manifest.json
            manifest["build"]["grounded"]["variants"] = {
                k: grounded_manifest[k]
                for k in (
                    "template",
                    "top_k",
                    "rows",
                    "mix",
                    "drops",
                    "grounded_share",
                    "files",
                    "skipped_files",
                    "urls",
                    "provisional",
                    "eval_freeze",
                )
            }
        if freeze is not None:  # G.11: the flags that decided the grounded eval (spec 2.4)
            manifest["build"].update(
                freeze_unscored_eval=freeze.freeze_unscored_eval,
                replace_provisional_eval=freeze.replace_provisional_eval,
                allow_provisional=freeze.allow_provisional,
            )
    (out_dir / MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return BuildResult(
        out_dir=out_dir,
        manifest=manifest,
        dataset=ds,
        stages=stages,
        metrics=metrics,
        drops=drops,
        scored=scored,
        score_model=cfg.score.judge.model if scored else None,
        score_backend=score_rep.backend if scored else None,
        score_cli_version=(score_rep.cli_version or None) if scored else None,
        score_limit=score_limit,
        min_score=cfg.score.min_score if scored else None,
        source_revisions=revisions,
        reports={"redact": redact_rep, "score": score_rep if scored else None, "pass": pass_rep},
        stage_info=stage_info,
        redact_workers=used_workers,
        grounded=grounded,
        unknown_context_sources=unknown_ctx,
        review_sample=review_sample(scored_convs, roles, seed=cfg.split.seed) if scored else {},
        stored_only=stored_only,
        partial=is_partial,
        turns_scored=score_rep.scored,
        turns_total=score_rep.eligible_turns,
        freeze_warnings=list(freeze.warnings) if freeze is not None else [],
    )

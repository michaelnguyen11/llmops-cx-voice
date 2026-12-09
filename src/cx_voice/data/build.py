"""``cxv data build`` pipeline (task 1.7, FR-D1-D9): load, clean, redact, de-macro, score, format.

:func:`build_dataset` runs the stages in that order and writes the dataset directory (files from
``format.write_dataset`` plus the ``build`` section of ``manifest.json``: per-stage counts, drop
reasons, whether the data was scored). Publishing is :mod:`cx_voice.data.publish`.

Scoring needs a judge backend (Claude CLI on the subscription, or the Anthropic API).
``scorer=None`` builds *without scores* (``--no-score``): every
target is kept, the manifest says ``scored: false`` and ``approve`` refuses it by default.
Host code only: no swift, vllm, trl or unsloth imports.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cx_voice.common.config import DataConfig
from cx_voice.common.judge import Scorer
from cx_voice.common.schemas import Conversation
from cx_voice.data import clean as clean_mod
from cx_voice.data import demacro as demacro_mod
from cx_voice.data import redact as redact_mod
from cx_voice.data import stage_cache as sc
from cx_voice.data.clean import CleanReport, clean_all, roles_by_source
from cx_voice.data.demacro import DemacroReport, demacro_all
from cx_voice.data.format import (
    MANIFEST,
    FormatReport,
    FormattedDataset,
    format_dataset,
    load_persona,
    write_dataset,
)
from cx_voice.data.loaders import load_source
from cx_voice.data.loaders.base import drop_counts, reset_drops
from cx_voice.data.progress import Progress
from cx_voice.data.redact import Analyzer, AnalyzerFactory, RedactReport, redact_all
from cx_voice.data.score import ScoreReport, score_conversations
from cx_voice.data.stage_cache import StageCache

log = logging.getLogger(__name__)

PERSONA_PATH = Path(__file__).resolve().parents[3] / "resources" / "persona.md"
STAGES = ("load", "clean", "redact", "demacro", "score", "format")
REDACT_LIBRARIES = ("presidio-analyzer", "spacy", "en-core-web-lg", "faker")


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


def load_all(cfg: DataConfig, limit: int | None) -> list[Conversation]:
    """Stage 1: every configured source, in config order (``limit`` per source)."""
    out: list[Conversation] = []
    for name, src in cfg.sources.items():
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
    cached: bool


def _run_stage[R](
    cache: StageCache,
    name: str,
    *,
    input_sha: str,
    config: Any,
    modules: Sequence[Any],
    libraries: Sequence[str] = (),
    report_cls: type[R],
    compute: Callable[[R], list[Conversation]],
    note: Callable[[str], None],
) -> _Stage:
    """Run ``compute`` or reuse the saved output of an identical earlier run (same key)."""
    key = sc.stage_key(input_sha, config, sc.code_version(modules, libraries))
    hit = cache.load(name, key)
    if hit is not None:
        note(f"{name} (cached)")
        return _Stage(hit.convs, sc.report_from_json(report_cls, hit.report), hit.sha256, True)
    note(name)
    report = report_cls()
    out = compute(report)
    blob = sc.jsonl_bytes(out)
    cache.save(name, key, blob, len(out), sc.report_to_json(report))
    return _Stage(out, report, sc.sha256_hex(blob), False)


def _redact_identity(
    analyzer: Analyzer | None, analyzer_id: str | None
) -> tuple[str | None, Sequence[str]]:
    """Cache identity of the analyzer: the default Presidio setup, a named one, or none."""
    if analyzer is None:
        return "presidio", REDACT_LIBRARIES
    return analyzer_id, ()


def build_dataset(
    cfg: DataConfig,
    out_dir: Path,
    *,
    eval_version: int,
    limit: int | None = None,
    scorer: Scorer | None = None,
    score_limit: int | None = None,
    analyzer: Analyzer | None = None,
    persona_path: Path = PERSONA_PATH,
    on_stage: Callable[[str], None] | None = None,
    on_note: Callable[[str], None] | None = None,
    redact_workers: int = 1,
    analyzer_factory: AnalyzerFactory | None = None,
    stage_cache: bool = True,
    analyzer_id: str | None = None,
) -> BuildResult:
    """Run the stages in order and write ``out_dir``. ``scorer=None`` means no scores.

    ``redact_workers > 1`` redacts in that many processes (identical output; the default Presidio
    analyzer only). ``clean``, ``redact`` and ``demacro`` save their output under
    ``out_dir/.stages`` and reuse it when the input, config and code are unchanged, unless
    ``stage_cache`` is False. An injected ``analyzer`` is cached only when ``analyzer_id`` names it.
    """
    note = on_stage or (lambda _s: None)
    emit = on_note or (lambda m: log.info("%s", m))
    cache = StageCache(out_dir, reuse=stage_cache)
    reset_drops()  # the loaders count into a process-wide counter: start every build at zero
    roles = roles_by_source(cfg.sources)
    stages: list[StageCount] = []

    note("load")
    loaded = load_all(cfg, limit)
    stages.append(_count("load", None, loaded))
    loader_drops = drop_counts()

    loaded_sha = sc.sha256_hex(sc.jsonl_bytes(loaded))
    clean = _run_stage(
        cache,
        "clean",
        input_sha=loaded_sha,
        config={"clean": cfg.clean.model_dump(mode="json"), "roles": roles},
        modules=[clean_mod],
        report_cls=CleanReport,
        compute=lambda rep: clean_all(
            Progress("clean", len(loaded), emit=emit).wrap(loaded),
            cfg.clean,
            roles=roles,
            report=rep,
        ),
        note=note,
    )
    cleaned, clean_rep = clean.convs, clean.report
    stages.append(_count("clean", len(loaded), cleaned))

    ident, libs = _redact_identity(analyzer, analyzer_id)
    redact_cache = StageCache(out_dir, enabled=ident is not None, reuse=stage_cache)

    def do_redact(rep: RedactReport) -> list[Conversation]:
        prog = Progress("redact", len(cleaned), emit=emit)
        emit(f"redact: {redact_workers} worker(s)" if redact_workers > 1 else "redact: serial")
        return redact_all(
            cleaned,
            cfg.redact,
            report=rep,
            seed=cfg.split.seed,
            analyzer=analyzer,
            workers=redact_workers,
            analyzer_factory=analyzer_factory,
            on_progress=prog.advance,
        )

    red = _run_stage(
        redact_cache,
        "redact",
        input_sha=clean.sha,
        config={"redact": cfg.redact.model_dump(mode="json"), "seed": cfg.split.seed, "id": ident},
        modules=[redact_mod],
        libraries=libs,
        report_cls=RedactReport,
        compute=do_redact,
        note=note,
    )
    redacted, redact_rep = red.convs, red.report
    stages.append(_count("redact", len(cleaned), redacted))

    dem = _run_stage(
        cache,
        "demacro",
        input_sha=red.sha,
        config={"demacro": cfg.demacro.model_dump(mode="json"), "roles": roles},
        modules=[demacro_mod],
        report_cls=DemacroReport,
        compute=lambda rep: demacro_all(redacted, cfg.demacro, roles=roles, report=rep),
        note=note,
    )
    demacroed, demacro_rep = dem.convs, dem.report
    stages.append(_count("demacro", len(redacted), demacroed))

    note("score" if scorer is not None else "score (skipped: no scores)")
    score_rep = ScoreReport()
    scored_convs = (
        demacroed
        if scorer is None
        else score_conversations(
            demacroed,
            cfg.score,
            scorer,
            roles=roles,
            report=score_rep,
            score_limit=score_limit,
            on_plan=emit,
        )
    )
    stages.append(
        _count("score" if scorer is not None else "score_skipped", len(demacroed), scored_convs)
    )

    note("format")
    fmt_rep = FormatReport()
    ds = format_dataset(
        scored_convs,
        cfg,
        eval_version=eval_version,
        persona=load_persona(persona_path),
        report=fmt_rep,
    )
    by_source = _format_by_source(ds)
    stages.append(StageCount("format", len(scored_convs), sum(by_source.values()), by_source))

    note("write")
    manifest = write_dataset(ds, out_dir)
    scored = scorer is not None
    revisions = source_revisions(loaded)
    drops = _drop_reasons(loader_drops, clean_rep, demacro_rep, fmt_rep)
    metrics: dict[str, float] = {}
    for rep in (clean_rep, redact_rep, demacro_rep, fmt_rep):
        metrics.update(rep.as_metrics())
    if scored:
        metrics.update(score_rep.as_metrics())
    metrics.update({f"load.drop.{k}": float(v) for k, v in loader_drops.items()})
    for st in stages:
        metrics[f"stage.{st.stage}.out"] = float(st.n_out)
    manifest["build"] = {
        "scored": scored,
        "score_model": cfg.score.judge.model if scored else None,
        "score_backend": score_rep.backend if scored else None,
        "score_cli_version": (score_rep.cli_version or None) if scored else None,
        "score_limit": score_limit,
        "min_score": cfg.score.min_score if scored else None,
        "limit": limit,
        "stages": [s.as_dict() for s in stages],
        "drops": drops,
        "source_revisions": revisions,
    }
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
        reports={"redact": redact_rep, "score": score_rep if scored else None},
    )

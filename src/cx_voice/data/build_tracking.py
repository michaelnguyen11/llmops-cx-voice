"""MLflow tracking of one ``cxv data build`` (task 1.7, FR-D9): a run from the first second.

:class:`BuildRecorder` opens the run (``data-build-<utc>``, ``cxv.kind=data_build``) before the
pipeline starts, whether the build publishes or not, logs params, live stage metrics, judge
metrics and traces, artifacts and the review table, and ends it FINISHED, FAILED or KILLED.
``publish()`` then reuses the same run (renames it ``data-build-<version>``).

Usage-limit resumes (``data/attempts.py``): every attempt is its own run, tied to the others by
the tag ``cxv.attempt_group`` and numbered by ``cxv.attempt``; ``cxv.stop_reason`` says how it
ended (``completed``, ``usage_limit``, ``error``, ``interrupted``). A run that stops on the limit
logs the partial ``score.*`` / ``label.*`` metrics and the store progress before it ends. The
real-call counters are summed over the attempts of the group (``judge.*``, ``score.*``,
``label.*``) and also logged per attempt as ``attempt.<n>.<stage>.*``.

Failure policy:

* publishing: MLflow must work. ``begin`` raises, as the preflight does (exit 3 / 1).
* ``--no-publish``: if MLflow is unreachable at start, warn once and build without tracking;
  if it fails later, warn once and stop logging. A build is never lost to tracking. The attempt
  ledger does not need MLflow: an attempt without a run is opened and ended like any other, so
  its calls count in the next attempt's totals.

Credentials live in ``os.environ`` for the whole build (``Tracker.credentials_in_env``) because
MLflow's system-metrics thread and async trace export read them at request time; the ``claude``
child process never gets them (``judge_cli.child_env``).
Only redacted text goes into artifacts and traces. Host code only.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from typing import Any

from cx_voice.common.config import DataConfig
from cx_voice.common.env import Settings, trace_sample
from cx_voice.common.judge import JudgeItem, Scorer
from cx_voice.common.judge_cli import CallStats
from cx_voice.common.judge_stats import call_stats_of
from cx_voice.common.judge_trace import JudgeObserver, MlflowTraceSink
from cx_voice.common.prompt_registry import (
    PromptDef,
    alias_allowed,
    prompt_tags,
    sync_prompts,
)
from cx_voice.common.tracking import Tracker, TrackingError
from cx_voice.data import attempts as att
from cx_voice.data.attempts import AttemptEnd, AttemptLedger
from cx_voice.data.build import BuildResult, stage_step
from cx_voice.data.format import MANIFEST
from cx_voice.data.label import load_rubric as load_label_rubric
from cx_voice.data.score import rubric_sha

log = logging.getLogger(__name__)

RUN_PREFIX = "data-build"
KIND_TAG = "cxv.kind"
KIND = "data_build"
STATUS_TAG = "cxv.status"
EXPERIMENT_DESCRIPTION = (
    "CX Voice: fine-tuning an open-weight model so Ozzy replies like a skilled human CX agent "
    "(repo llmops-cx-voice). Runs are tagged cxv.kind: data_build, train, eval, gate, serve. "
    "Judge calls of data builds are in the Traces tab."
)
EXPERIMENT_TAGS = {"cxv.phase": "-1 (public-data dry run)", "cxv.owner_repo": "llmops-cx-voice"}
PROGRESS_STEP = 0.02
PROGRESS_SECONDS = 10.0
FLUSH_SECONDS = 15.0
SYSTEM_METRICS = True
"""Default for ``BuildRecorder(system_metrics=...)``; tests switch it off (sqlite locking)."""
LABEL_REPORT = "label_report.json"
"""Artifact: the label stage report (``manifest.build.grounded.label``), counts only."""
Warn = Callable[[str], None]


def run_name(now: datetime | None = None, attempt: int = 1) -> str:
    name = f"{RUN_PREFIX}-{(now or datetime.now(UTC)).strftime('%Y%m%dT%H%M%SZ')}"
    return name if attempt <= 1 else f"{name}-a{attempt}"


def stop_reason(status: str) -> str:
    """``cxv.stop_reason`` of a final status (the payload ``status`` or ``interrupted``)."""
    return {
        "published": att.STOP_COMPLETED,
        "built_local": att.STOP_COMPLETED,
        "paused_usage_limit": att.STOP_LIMIT,
        "interrupted": att.STOP_INTERRUPTED,
    }.get(status, att.STOP_ERROR)


def label_report_of(manifest: Mapping[str, Any]) -> dict[str, Any] | None:
    """The label report of a grounded build's manifest (counts and judge settings, no row
    content), ``{"skipped": True}`` when the grounded build ran no label stage, ``None`` for a
    plain build."""
    grounded = (manifest.get("build") or {}).get("grounded")
    if grounded is None:
        return None
    label = grounded.get("label")
    return dict(label) if label is not None else {"skipped": True}


def skipped_label_metrics(manifest: Mapping[str, Any]) -> dict[str, float]:
    """``label.skipped=1`` with zero calls for a grounded build that ran no label stage."""
    if label_report_of(manifest) != {"skipped": True}:
        return {}
    return {"label.skipped": 1.0, "label.calls": 0.0, "label.cache_only": 0.0}


def _text(value: object) -> str:
    if value is None:
        return "none"
    return str(value).lower() if isinstance(value, bool) else str(value)


class BuildRecorder:
    """Run lifecycle and soft logging for one build. ``run_id`` is ``None`` when not tracking."""

    def __init__(self, warn: Warn, *, system_metrics: bool | None = None) -> None:
        self._warn = warn
        self._system_metrics = SYSTEM_METRICS if system_metrics is None else system_metrics
        self.tracker: Tracker | None = None
        self.run_id: str | None = None
        self.observer: JudgeObserver | None = None
        self.label_observer: JudgeObserver | None = None
        self.ledger: AttemptLedger | None = None
        self.attempt: int = 1
        self.group: str | None = None
        self._attempt_open = False
        self._lost_run: str | None = None
        self._scored_in: str | None = None
        self._judges: dict[str, Any] = {}
        self._items: dict[str, Sequence[JudgeItem]] = {}
        self._stage: str | None = None
        self._reset: str | None = None
        self._stack = ExitStack()
        self._monitor: Any = None
        self._degraded = False
        self._ended = False
        self._publish = False
        self._last_progress = (0.0, 0.0)  # (fraction, time)
        self._prev_uri: str | None = None

    # -- start -------------------------------------------------------------------------------

    def begin(
        self,
        settings: Settings,
        tracker: Tracker,
        cfg: DataConfig,
        cfg_hash: str,
        params: Mapping[str, object],
        git: tuple[str, bool],
        *,
        publish: bool,
        ledger: AttemptLedger | None = None,
    ) -> None:
        """Open the run. Raises ``TrackingError`` when publishing; otherwise warns and returns.

        ``ledger``: the attempt ledger of a scored build (``data/attempts.py``); without it the
        run is a single attempt of no group.
        """
        self._publish = publish
        self.ledger = ledger
        try:
            if not publish:  # a publishing build already ran the preflight
                tracker.check_server()
            self._open(settings, tracker, cfg, cfg_hash, params, git, publish)
        except TrackingError as exc:
            if publish:
                self._end_attempt(att.STOP_ERROR)  # a tracking failure, not an interruption
                self._attempt_open = False
                self._teardown()
                raise
            self._teardown()
            self.tracker = self.run_id = None
            self._warn(
                f"WARNING: MLflow tracking unavailable ({type(exc).__name__}); building without "
                "a tracking run"
            )
            self._start_attempt()  # the ledger keeps counting without MLflow

    def _open(
        self,
        settings: Settings,
        tracker: Tracker,
        cfg: DataConfig,
        cfg_hash: str,
        params: Mapping[str, object],
        git: tuple[str, bool],
        publish: bool,
    ) -> None:
        import mlflow

        self.tracker = tracker
        self._stack.enter_context(tracker.credentials_in_env())
        self._prev_uri = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        tracker.experiment_id()  # the run needs it; created only if missing, as publish does
        tracker.ensure_experiment_metadata(EXPERIMENT_DESCRIPTION, EXPERIMENT_TAGS)
        tags = {
            KIND_TAG: KIND,
            "cxv.config_hash": cfg_hash,
            "cxv.git_sha": git[0],
            "cxv.git_dirty": _text(git[1]),
            "cxv.publish": _text(publish),
            STATUS_TAG: "running",
        }
        tags.update(self._start_attempt())
        self.run_id = tracker.create_child_run(run_name(attempt=self.attempt), tags=tags)
        self._bind_attempt()
        self._close_lost_run(tracker)
        tracker.log_config(self.run_id, cfg.model_dump(mode="json"), cfg_hash)
        tracker.log_params(self.run_id, {k: _text(v) for k, v in params.items()})

    def _start_attempt(self) -> dict[str, str]:
        """Open the next attempt in the ledger (once); its tags (group, number, previous run)."""
        if self.ledger is None or self._attempt_open:
            return {}
        try:
            start = self.ledger.start()
        except (OSError, ValueError) as exc:
            self._warn(f"WARNING: attempt ledger unusable ({type(exc).__name__}); no attempt group")
            self.ledger = None
            return {}
        self._attempt_open = True
        self.group, self.attempt = start.group, start.n
        self._lost_run, self._scored_in = start.lost_run_id, start.scored_in
        tags = {att.GROUP_TAG: start.group, att.ATTEMPT_TAG: str(start.n)}
        if start.prev_run_id:
            tags[att.PREV_RUN_TAG] = start.prev_run_id
        return tags

    def _close_lost_run(self, tracker: Tracker) -> None:
        """End the run of an attempt that never ended (SIGKILL): KILLED, ``cxv.stop_reason=lost``.

        Only a run still RUNNING is touched; soft (a failure warns once and is ignored).
        """
        lost, self._lost_run = self._lost_run, None
        if lost is None:
            return
        try:
            if tracker.kill_run_if_running(lost):
                tracker.set_tags(lost, {att.STOP_REASON_TAG: att.STOP_LOST})
        except TrackingError as exc:
            self._warn(f"WARNING: could not end the lost attempt run ({type(exc).__name__})")

    @property
    def scoring_group(self) -> str | None:
        """The attempt group that did the judge work this build's verdicts came from.

        A build right after a completed cycle opens a new cycle (``<group>-c2``). While nothing
        in the current cycle has called the judge (every verdict came from the store: a
        publishing run after a ``--no-publish`` full run, its retries, a second rebuild), the
        scoring happened in the latest earlier cycle that made calls, which the ledger keeps
        (``AttemptStart.scored_in``); that is the group the dataset card names. A cycle that only
        labels (score all stored, label calls) counts as making calls: it names itself.
        """
        if self.ledger is None or self._scored_in is None:
            return self.group
        own = sum((self._own_stats(stage) or CallStats()).calls for stage in att.STAGES)
        try:
            earlier = self.ledger.cycle_made_calls(self.attempt)
        except (OSError, ValueError):
            return self.group
        return self.group if own or earlier else self._scored_in

    def _bind_attempt(self) -> None:
        if self.ledger is not None and self.run_id is not None:
            try:
                self.ledger.bind(self.attempt, self.run_id)
            except (OSError, ValueError) as exc:
                self._warn(f"WARNING: attempt ledger not updated ({type(exc).__name__})")
                self.ledger = None

    def start_system_metrics(self, settings: Settings) -> None:
        """CPU, memory, disk and network (``system/*``): needs ``psutil``, already a dependency.

        Called after the prompt sync: the monitor thread writes to the server all the time.
        """
        if (
            not self._system_metrics
            or self.run_id is None
            or importlib.util.find_spec("psutil") is None
        ):
            return
        try:
            from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor

            monitor = SystemMetricsMonitor(  # type: ignore[no-untyped-call]
                self.run_id, tracking_uri=settings.mlflow_tracking_uri
            )
            monitor.start()  # type: ignore[no-untyped-call]
            self._monitor = monitor
        except Exception as exc:  # optional extra: never block the build
            log.warning("system metrics not started (%s)", type(exc).__name__)

    def sync_prompts(self, git: tuple[str, bool], defs: Sequence[PromptDef] | None = None) -> None:
        """Register changed prompts, tag the run ``cxv.prompt.<name>=<version>`` and link them.

        A dirty ``--no-publish`` build creates no versions (a version should name a commit that
        exists); the alias ``in-use`` moves only for a published build from a clean tree.
        Publishing: a registry failure raises ``TrackingError``. Otherwise it warns once.
        """
        if self.tracker is None or self.run_id is None:
            return
        try:
            synced = sync_prompts(
                self.tracker,
                git,
                defs,
                create=self._publish or not git[1],
                move_alias=alias_allowed(git, publish=self._publish),
            )
            self.tracker.set_tags(self.run_id, prompt_tags(synced))
            for p in synced.values():
                if p.version is not None:
                    self.tracker.link_prompt_to_run(self.run_id, p.name, p.version)
        except TrackingError as exc:
            if self._publish:
                raise
            self._warn(f"WARNING: prompt registry sync failed ({type(exc).__name__}); continuing")

    def attach_judge(
        self, settings: Settings, cfg: DataConfig, scorer: Scorer | None, *, score_limit: int | None
    ) -> None:
        """Count every judge call and trace a sample (``CXV_TRACE_SAMPLE``) into this run.

        Without a run the judge is still registered: its real calls go to the attempt ledger.
        """
        if scorer is None:
            return
        self._judges["score"] = scorer
        if self.tracker is None or self.run_id is None:
            return
        sample = trace_sample(settings, score_limit)
        sink = None
        try:
            exp_id = self.tracker.experiment_id()
            sink = MlflowTraceSink(exp_id, self.run_id) if sample > 0 else None
        except Exception as exc:  # tracing is optional
            log.warning("judge tracing not started (%s)", type(exc).__name__)
        obs = JudgeObserver(
            model=cfg.score.judge.model,
            backend=cfg.score.judge.backend,
            rubric_sha=rubric_sha(),
            sample=sample,
            sink=sink,
            stats=self._stats_source("score", scorer),
        )
        if hasattr(scorer, "observer"):
            setattr(scorer, "observer", obs)  # noqa: B010  (Scorer protocol has no observer)
            self.observer = obs
            self._soft(
                "tracing params",
                lambda t, r: t.log_params(r, {"trace.sample": f"{sample:g}"}),
            )

    def attach_label_judge(
        self, settings: Settings, cfg: DataConfig, judge: Scorer | None, *, label_limit: int | None
    ) -> None:
        """Like :meth:`attach_judge` for the label stage (``judge.label.*`` metrics and traces)."""
        if judge is None:
            return
        self._judges["label"] = judge
        if self.tracker is None or self.run_id is None:
            return
        sample = trace_sample(settings, label_limit)
        sink = None
        try:
            exp_id = self.tracker.experiment_id()
            sink = MlflowTraceSink(exp_id, self.run_id) if sample > 0 else None
        except Exception as exc:  # tracing is optional
            log.warning("label tracing not started (%s)", type(exc).__name__)
        obs = JudgeObserver(
            model=cfg.score.judge.model,
            backend=cfg.score.judge.backend,
            rubric_sha=rubric_sha(load_label_rubric()),
            sample=sample,
            sink=sink,
            prefix="judge.label",
            trace_name="judge.label_turn",
            stats=self._stats_source("label", judge),
        )
        if hasattr(judge, "observer"):
            setattr(judge, "observer", obs)  # noqa: B010
            self.label_observer = obs
            self._soft(
                "tracing params",
                lambda t, r: t.log_params(r, {"trace.label_sample": f"{sample:g}"}),
            )

    def items(self, stage: str, items: Sequence[JudgeItem]) -> None:
        """The items a judge stage is about to run (progress is counted from them at a stop)."""
        self._items[stage] = list(items)
        self._stage = stage

    # -- cumulative counters -----------------------------------------------------------------

    def _stats_source(self, stage: str, judge: Any) -> Callable[[], CallStats] | None:
        if call_stats_of(judge) is None:
            return None
        return lambda: self._cumulative(stage, judge)

    def _own_stats(self, stage: str) -> CallStats | None:
        judge = self._judges.get(stage)
        return None if judge is None else call_stats_of(judge)

    def _prior(self, stage: str) -> CallStats:
        if self.ledger is None:
            return CallStats()
        try:
            return self.ledger.prior_stats(stage, self.attempt)
        except (OSError, ValueError):
            return CallStats()

    def _cumulative(self, stage: str, judge: Any) -> CallStats:
        """Real calls of ``stage`` over every attempt of the group, this one included."""
        return self._prior(stage) + (call_stats_of(judge) or CallStats())

    def _progress_of(self, stage: str) -> tuple[int, int] | None:
        """``(items with a stored verdict, items)`` of a stage that started, else ``None``."""
        items = self._items.get(stage)
        store = getattr(self._judges.get(stage), "store", None)
        if items is None or store is None:
            return None
        return sum(store.get(i) is not None for i in items), len(items)

    # -- live logging ------------------------------------------------------------------------

    def _soft(self, what: str, fn: Callable[[Tracker, str], None]) -> None:
        if self.tracker is None or self.run_id is None or self._degraded:
            return
        try:
            fn(self.tracker, self.run_id)
        except Exception as exc:
            self._degraded = True
            for obs in (self.observer, self.label_observer):
                if obs is not None:
                    obs.disable(type(exc).__name__)  # no more traces for a dead server
            self._warn(
                f"WARNING: MLflow {what} failed ({type(exc).__name__}); further tracking of "
                "this build is skipped"
            )

    def stage_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        self._soft("stage metrics", lambda t, r: t.log_metrics(r, metrics, step=step))

    def progress(self, stage: str, done: int, total: int) -> None:
        """``<stage>.progress`` (fraction) with step = conversations done; throttled."""
        frac = done / total if total else 1.0
        last_frac, last_t = self._last_progress
        now = time.monotonic()
        if done < total and frac - last_frac < PROGRESS_STEP and now - last_t < PROGRESS_SECONDS:
            return
        self._last_progress = (frac, now)
        self._soft(
            "progress", lambda t, r: t.log_metrics(r, {f"{stage}.progress": frac}, step=done)
        )

    def after_build(self, result: BuildResult) -> None:
        """Final metrics (cumulative over attempts), then the artifacts: manifest, stage summary,
        score distribution and the review sample.

        ``result.metrics`` is logged here (not only at publish), so a ``--no-publish`` run has
        them too. The real-call counters of the stages are replaced by the sum over attempts
        (``result`` holds only the last attempt's calls), in the result too, so publish logs the
        same values.
        """
        result.metrics.update(skipped_label_metrics(result.manifest))
        result.metrics.update(self._cumulative_overrides(result.metrics))
        scoring = self.scoring_group
        if scoring is not None and scoring != self.group:
            self._soft("tags", lambda t, r: t.set_tags(r, {att.SCORED_IN_TAG: scoring}))
        step = stage_step("final")  # after every stage step: the latest value wins in the UI
        self._soft("final metrics", lambda t, r: t.log_metrics(r, result.metrics, step=step))
        self._soft("artifacts", lambda t, r: self._log_artifacts(t, r, result))

    def _cumulative_overrides(self, metrics: Mapping[str, float]) -> dict[str, float]:
        """Real-call metrics summed over the attempts of the group.

        When the group made no real call at all (a rebuild in a new cycle, every verdict from
        the store), the stage report's estimate from the stored verdicts moves to
        ``<stage>.calls_from_store`` and ``<stage>.calls`` / ``<stage>.cli.calls`` are 0, like
        ``judge.calls``: one run never reports two different call counts.
        """
        if self.ledger is None:
            return {}
        sent = {
            "score": int(metrics.get("score.scored", 0) + metrics.get("score.failed_items", 0)),
            "label": int(metrics.get("label.sent", 0)),
        }
        out: dict[str, float] = {}
        for stage in att.STAGES:
            own = self._own_stats(stage)
            if own is None:
                continue
            total = self._prior(stage) + own
            if not total.calls:
                out[f"{stage}.calls_from_store"] = float(metrics.get(f"{stage}.cli.calls", 0.0))
            out.update(att.stage_total_metrics(stage, total, sent[stage]))
        return out

    def _log_artifacts(self, t: Tracker, run_id: str, result: BuildResult) -> None:
        t.log_dict(run_id, result.manifest, MANIFEST)
        t.log_dict(
            run_id,
            {
                "stages": [s.as_dict() for s in result.stages],
                "drops": result.drops,
                "stage_cache": result.stage_info,
                "redact_workers": result.redact_workers,
                "scored": result.scored,
                "score_limit": result.score_limit,
            },
            "stage_summary.json",
        )
        label = label_report_of(result.manifest)
        if label is not None:
            t.log_dict(run_id, label, LABEL_REPORT)
        score = result.reports.get("score")
        if score is not None:
            t.log_dict(run_id, _distribution(score), "score_distribution.json")
        if result.review_sample.get("turn"):
            t.log_table(run_id, result.review_sample, "review_sample.json")
        t.set_tags(run_id, {"cxv.scored": _text(result.scored)})
        self._log_freeze(t, run_id, result)
        if result.stored_only:
            t.set_tags(run_id, {"cxv.stored_only": "true", "cxv.partial": _text(result.partial)})

    @staticmethod
    def _log_freeze(t: Tracker, run_id: str, result: BuildResult) -> None:
        """G.11: the grounded eval freeze state of the build (spec 2.4 Manifest fields)."""
        grounded = result.manifest["build"].get("grounded") or {}
        freeze = (grounded.get("variants") or {}).get("eval_freeze")
        if not isinstance(freeze, dict):
            return
        tags = {"cxv.eval_grounded_state": str(freeze.get("state"))}
        if isinstance(freeze.get("provisional"), bool):
            tags["cxv.eval_provisional"] = _text(freeze["provisional"])
        t.set_tags(run_id, tags)
        if freeze.get("sha256"):
            t.log_params(run_id, {"eval_grounded_sha256": str(freeze["sha256"])})

    # -- publish -----------------------------------------------------------------------------

    def rename(self, name: str) -> None:
        self._soft("rename", lambda t, r: t.rename_run(r, name))

    # -- end ---------------------------------------------------------------------------------

    def finish(self, code: int, payload: Mapping[str, Any]) -> None:
        """End the run from the result payload. Only the status and the exception class are
        tagged: the payload's ``error`` text can hold row content and stays on stdout."""
        status = str(payload.get("status", "error"))
        self._reset = str(payload["reset"]) if payload.get("reset") else None
        if status in ("published", "built_local"):
            self._end("FINISHED", status, None)
        elif status == "paused_usage_limit":
            self._end("KILLED", "paused_usage_limit", None)
        else:
            self._end("FAILED", status, payload.get("error_type"))

    def interrupted(self) -> None:
        self._end("KILLED", "interrupted", None)

    def crashed(self, exc: BaseException) -> None:
        self._end("FAILED", "error", type(exc).__name__)

    def close(self) -> None:
        """Always called last (``finally``): end a still-RUNNING run and restore env and URI."""
        if not self._ended:
            self._end("KILLED", "interrupted", None)

    def _end(self, run_status: str, status: str, error_type: object) -> None:
        if self._ended:
            return
        self._ended = True
        try:
            self._log_final(status, error_type)
        finally:  # a second Ctrl-C above must not leave the run RUNNING or the login in the env
            self._terminate(run_status)
            self._teardown()

    def _log_final(self, status: str, error_type: object) -> None:
        reason = stop_reason(status)
        pauses = 1.0 if reason == att.STOP_LIMIT else 0.0
        ledger = self.ledger
        if ledger is not None:
            pauses += self._soft_int(lambda: ledger.prior_pauses(self.attempt))
        obs = self.observer.metrics() if self.observer else {}
        label_obs = self.label_observer.metrics() if self.label_observer else {}
        metrics = {**obs, **label_obs, "judge.usage_pauses": pauses, **self._attempt_metrics()}
        if reason == att.STOP_LIMIT:
            metrics.update(self._partial_metrics())
        self._soft("judge metrics", lambda t, r: t.log_metrics(r, metrics))
        tags = {STATUS_TAG: status, att.STOP_REASON_TAG: reason}
        if reason == att.STOP_LIMIT:
            tags[att.STOP_STAGE_TAG] = self._stage or "unknown"
        if self._reset:
            tags[att.RESET_TAG] = self._reset[:100]
        if error_type:
            tags["cxv.error_type"] = str(error_type)[:100]
        self._soft("status tags", lambda t, r: t.set_tags(r, tags))
        self._end_attempt(reason)
        self._stop_monitor()
        self._flush_traces()

    @staticmethod
    def _soft_int(fn: Callable[[], int]) -> float:
        try:
            return float(fn())
        except (OSError, ValueError):
            return 0.0

    def _attempt_metrics(self) -> dict[str, float]:
        """``attempt.<n>.<stage>.*`` of every attempt so far, and the store progress."""
        out: dict[str, float] = {}
        for stage in att.STAGES:
            own = self._own_stats(stage)
            if own is not None:
                out.update(att.attempt_metrics(self.attempt, stage, own))
            progress = self._progress_of(stage)
            if progress is not None:
                done, total = progress
                out[f"{stage}.items_done"] = float(done)
                out[f"{stage}.items_total"] = float(total)
                out[f"{stage}.progress"] = done / total if total else 1.0
        if self.ledger is not None:
            try:
                for row in self.ledger.previous(self.attempt):
                    for stage, raw in (row.get("stats") or {}).items():
                        out.update(att.attempt_metrics(row["n"], stage, CallStats.from_json(raw)))
            except (OSError, ValueError):
                pass
        return out

    def _partial_metrics(self) -> dict[str, float]:
        """Cumulative ``score.*`` / ``label.*`` call metrics of the stage the limit stopped."""
        stage = self._stage
        if stage is None or self._own_stats(stage) is None:  # no real-call counter (stub, API)
            return {}
        items = len(self._items.get(stage, ()))
        total = self._prior(stage) + (self._own_stats(stage) or CallStats())
        return att.stage_total_metrics(stage, total, items)

    def _end_attempt(self, reason: str) -> None:
        """Close this attempt in the ledger, with or without an MLflow run."""
        if self.ledger is None or not self._attempt_open:
            return
        stats = {stage: own for stage in att.STAGES if (own := self._own_stats(stage)) is not None}
        items = {
            stage: progress
            for stage in att.STAGES
            if (progress := self._progress_of(stage)) is not None
        }
        end = AttemptEnd(reason, self._reset, self._stage, stats, items)
        try:
            self.ledger.end(self.attempt, end)
        except (OSError, ValueError) as exc:
            self._warn(f"WARNING: attempt ledger not updated ({type(exc).__name__})")

    def _terminate(self, run_status: str) -> None:
        if self.tracker is None or self.run_id is None:
            return
        try:
            self.tracker.end_run(self.run_id, run_status)
        except Exception as exc:
            self._warn(f"WARNING: could not end MLflow run ({type(exc).__name__})")

    def _stop_monitor(self) -> None:
        if self._monitor is not None:
            monitor, self._monitor = self._monitor, None
            self._bounded("system metrics stop", monitor.finish)

    def _flush_traces(self) -> None:
        """Flush queued traces in a daemon thread, waiting at most ``FLUSH_SECONDS``.

        When tracking is degraded (the server is gone) nothing is flushed; tracing is already
        off, so only a small backlog remains. MLflow drains it in its exit hook, each request
        ending by the fast-fail timeout (``FAST_FAIL_ENV`` stays set for the process).
        """
        traced = sum(o.traces for o in (self.observer, self.label_observer) if o is not None)
        if self._degraded or traced == 0:
            return
        import mlflow

        self._bounded("trace flush", mlflow.flush_trace_async_logging)

    def _bounded(self, what: str, fn: Callable[[], object]) -> bool:
        """Run ``fn`` in a daemon thread; False if it was still running after the timeout."""

        def run() -> None:
            try:
                fn()
            except Exception as exc:
                log.warning("%s failed (%s)", what, type(exc).__name__)

        t = threading.Thread(target=run, name=f"cxv-{what}", daemon=True)
        t.start()
        t.join(FLUSH_SECONDS)
        if t.is_alive():
            log.warning("%s did not finish in %.0f s; continuing", what, FLUSH_SECONDS)
            return False
        return True

    def _teardown(self) -> None:
        if self._prev_uri is not None:
            import mlflow

            mlflow.set_tracking_uri(self._prev_uri)
            self._prev_uri = None
        self._stack.close()


def _distribution(score: Any) -> dict[str, Any]:
    return {
        "histogram_bins": list(score.histogram),
        "scored": score.scored,
        "kept": score.kept,
        "below_min": score.below_min,
        "hard_rejected": score.hard_rejected,
        "min_score": score.min_score,
        "flags": dict(score.flags),
        "unscored": dict(score.unscored),
        "backend": score.backend,
        "model": score.model,
    }

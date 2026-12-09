"""MLflow tracking of one ``cxv data build`` (task 1.7, FR-D9): a run from the first second.

:class:`BuildRecorder` opens the run (``data-build-<utc>``, ``cxv.kind=data_build``) before the
pipeline starts, whether the build publishes or not, logs params, live stage metrics, judge
metrics and traces, artifacts and the review table, and ends it FINISHED, FAILED or KILLED.
``publish()`` then reuses the same run (renames it ``data-build-<version>``).

Failure policy:

* publishing: MLflow must work. ``begin`` raises, as the preflight does (exit 3 / 1).
* ``--no-publish``: if MLflow is unreachable at start, warn once and build without tracking;
  if it fails later, warn once and stop logging. A build is never lost to tracking.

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
from cx_voice.common.judge import Scorer
from cx_voice.common.judge_trace import JudgeObserver, MlflowTraceSink
from cx_voice.common.prompt_registry import (
    PromptDef,
    alias_allowed,
    prompt_tags,
    sync_prompts,
)
from cx_voice.common.tracking import Tracker, TrackingError
from cx_voice.data.build import BuildResult
from cx_voice.data.format import MANIFEST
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
Warn = Callable[[str], None]


def run_name(now: datetime | None = None) -> str:
    return f"{RUN_PREFIX}-{(now or datetime.now(UTC)).strftime('%Y%m%dT%H%M%SZ')}"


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
    ) -> None:
        """Open the run. Raises ``TrackingError`` when publishing; otherwise warns and returns."""
        self._publish = publish
        try:
            if not publish:  # a publishing build already ran the preflight
                tracker.check_server()
            self._open(settings, tracker, cfg, cfg_hash, params, git, publish)
        except TrackingError as exc:
            if publish:
                self._teardown()
                raise
            self._teardown()
            self.tracker = self.run_id = None
            self._warn(
                f"WARNING: MLflow tracking unavailable ({type(exc).__name__}); building without "
                "a tracking run"
            )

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
        self.run_id = tracker.create_child_run(run_name(), tags=tags)
        tracker.log_config(self.run_id, cfg.model_dump(mode="json"), cfg_hash)
        tracker.log_params(self.run_id, {k: _text(v) for k, v in params.items()})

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
        """Count every judge call and trace a sample (``CXV_TRACE_SAMPLE``) into this run."""
        if scorer is None or self.tracker is None or self.run_id is None:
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
        )
        if hasattr(scorer, "observer"):
            setattr(scorer, "observer", obs)  # noqa: B010  (Scorer protocol has no observer)
            self.observer = obs
            self._soft(
                "tracing params",
                lambda t, r: t.log_params(r, {"trace.sample": f"{sample:g}"}),
            )

    # -- live logging ------------------------------------------------------------------------

    def _soft(self, what: str, fn: Callable[[Tracker, str], None]) -> None:
        if self.tracker is None or self.run_id is None or self._degraded:
            return
        try:
            fn(self.tracker, self.run_id)
        except Exception as exc:
            self._degraded = True
            if self.observer is not None:
                self.observer.disable(type(exc).__name__)  # no more traces for a dead server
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
        """Artifacts: manifest, stage summary, score distribution and the review sample."""
        self._soft("artifacts", lambda t, r: self._log_artifacts(t, r, result))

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
        score = result.reports.get("score")
        if score is not None:
            t.log_dict(run_id, _distribution(score), "score_distribution.json")
        if result.review_sample.get("turn"):
            t.log_table(run_id, result.review_sample, "review_sample.json")
        t.set_tags(run_id, {"cxv.scored": _text(result.scored)})

    # -- publish -----------------------------------------------------------------------------

    def rename(self, name: str) -> None:
        self._soft("rename", lambda t, r: t.rename_run(r, name))

    # -- end ---------------------------------------------------------------------------------

    def finish(self, code: int, payload: Mapping[str, Any]) -> None:
        """End the run from the result payload. Only the status and the exception class are
        tagged: the payload's ``error`` text can hold row content and stays on stdout."""
        status = str(payload.get("status", "error"))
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
        pauses = 1.0 if status == "paused_usage_limit" else 0.0
        obs = self.observer.metrics() if self.observer else {}
        self._soft(
            "judge metrics", lambda t, r: t.log_metrics(r, {**obs, "judge.usage_pauses": pauses})
        )
        tags = {STATUS_TAG: status}
        if error_type:
            tags["cxv.error_type"] = str(error_type)[:100]
        self._soft("status tags", lambda t, r: t.set_tags(r, tags))
        self._stop_monitor()
        self._flush_traces()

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
        if self._degraded or self.observer is None or self.observer.traces == 0:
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

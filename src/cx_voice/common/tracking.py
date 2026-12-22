"""Thin MLflow 3 client (ADR-009): runs, config/lineage logging, registry, aliases.

Weights never go to MLflow. A registered version is a lineage index: its source is a run
artifact folder (``manifest/lineage.json`` + ``MODEL_CARD.md``) and the Hub coordinates are
version tags (``hub_repo``, ``hub_revision``, ``hub_tag``).

Parent/child runs across containers: the host creates the parent (``start_cycle``) and, for a
containerised ``swift`` run with ``report_to mlflow``, pre-creates a child run
(``create_child_run``) and passes ``MLFLOW_RUN_ID=<child>`` (see ``container_env``); the HF
MLflow callback then logs into that run. Our own jobs read ``CXV_PARENT_RUN_ID`` instead.

Run context: every run this client creates carries ``cxv.session`` / ``cxv.task`` / ``cxv.pr``
from the optional env vars ``CXV_SESSION`` / ``CXV_TASK`` / ``CXV_PR`` (``context_tags``), so
runs of parallel work streams can be told apart. Runs go to ``MLFLOW_EXPERIMENT_NAME`` (default
``cx-voice``); the ``Default`` experiment is refused, any other name is warned about once.

Failure policy: ``check_server`` runs first (callers map ``TrackingServerError`` to exit 3);
later failures raise ``TrackingError``. Lineage is never skipped silently.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from mlflow import MlflowClient
from mlflow.entities import Dataset, DatasetInput, InputTag, RunStatus, RunTag
from mlflow.entities.metric import Metric
from mlflow.entities.param import Param
from mlflow.exceptions import MlflowException
from mlflow.prompt.constants import PROMPT_EXPERIMENT_IDS_TAG_KEY

from cx_voice.common.env import Settings, context_tags
from cx_voice.common.lineage import LineageRecord

log = logging.getLogger(__name__)

PARENT_RUN_ENV = "CXV_PARENT_RUN_ID"
EXPECTED_EXPERIMENT = "cx-voice"
DEFAULT_EXPERIMENT = ("Default", "0")
"""MLflow's catch-all experiment (name, id): never a CX Voice run's home."""

PARENT_TAG = "mlflow.parentRunId"
RUN_NAME_TAG = "mlflow.runName"
NOTE_TAG = "mlflow.note.content"
PROMPT_ALIAS = "in-use"
"""Prompt alias: the version a published, clean-tree build used (not a model lifecycle stage)."""
FAST_FAIL_ENV = {
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
    "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR": "1",
    "MLFLOW_HTTP_REQUEST_TIMEOUT": "5",
}
RUN_END_STATUSES = frozenset({"FINISHED", "FAILED", "KILLED"})
MANIFEST_DIR = "manifest"
FORWARD_ENV = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
# Which aliases each caller may set (ADR-009): gate only `candidate`, serve `uat`/`champion`.
CALLER_ALIASES: Mapping[str, frozenset[str]] = {
    "gate": frozenset({"candidate"}),
    "serve": frozenset({"uat", "champion"}),
}
ALIASES = frozenset().union(*CALLER_ALIASES.values())
APPROVED_TAG = "cxv.dataset_approved"
TRAIN_TAG_KEYS = frozenset(
    {APPROVED_TAG, "cxv.experiment_only", "cxv.dataset_partial", "cxv.train.run_id"}
)
EXPERIMENT_BLOCKERS: Mapping[str, str] = {
    "cxv.experiment_only": "true",
    "cxv.dataset_approved": "false",
    "cxv.dataset_partial": "true",
}
"""Run tags that block promotion: an alias is never set on a version whose source run (or its
parent) carries one of them, and needs ``cxv.dataset_approved=true`` on the register run."""
_HUB_TAG = re.compile(r"^v\d+$")
VERSION_TAG_KEYS = frozenset(
    {
        "cxv.train.run_id",
        "cxv.adapter_path",
        "cxv.filter_version",
        "cxv.gate.run_id",
        "hub_tag",
        "hub_model_revision",
    }
)
"""Version tags set after registration: by the gate (task 4.4: ``cxv.train.run_id``,
``cxv.adapter_path``, ``cxv.filter_version``, ``cxv.gate.run_id``) and by ``cxv publish``
(task 5.1: ``hub_tag`` = model-repo tag ``vK`` and ``hub_model_revision`` = the commit it names;
``hub_revision`` stays the adapter commit)."""
_MAX_PARAM = 5000
_BATCH = 100
_METRIC_BATCH = 1000  # MLflow log_batch limit per request


class TrackingError(RuntimeError):
    """Any tracking failure. Never contains credentials."""


class PromotionRefused(TrackingError):
    """An alias would point at a model trained as an experiment-only, unapproved or partial run."""


def _not_default(exp_id: str) -> str:
    """``exp_id`` unless it is MLflow's Default experiment (id ``0``), which raises."""
    if str(exp_id) == DEFAULT_EXPERIMENT[1]:
        raise TrackingError("refusing to use MLflow's Default experiment (id 0)")
    return exp_id


class TrackingServerError(TrackingError):
    """Server unreachable or login rejected. CLI callers exit with code 3."""


@dataclass(frozen=True)
class PromptSync:
    """Registry version holding a prompt's text.

    ``created`` is False when the latest version already had this text. ``version`` is ``None``
    when nothing was registered for it (a dirty-tree build that skips creation); ``alias_moved``
    says whether the alias now points at it.
    """

    name: str
    version: int | None
    created: bool
    alias_moved: bool = False


@dataclass(frozen=True)
class VersionInfo:
    """A registry version: its tags and the run that registered it."""

    model_name: str
    version: str
    tags: dict[str, str]
    run_id: str | None


@dataclass(frozen=True)
class ResolvedVersion:
    """Hub coordinates of a registry version."""

    model_name: str
    version: str
    hub_repo: str
    hub_revision: str
    hub_tag: str | None


def model_name(base: str) -> str:
    return f"cx-voice-{base}"


def check_alias_caller(alias: str, caller: str) -> None:
    allowed = CALLER_ALIASES.get(caller)
    if allowed is None:
        raise PermissionError(f"aliases are set only by gate or serve, not '{caller}'")
    if alias not in ALIASES:
        raise ValueError(f"unknown alias '{alias}': expected one of {sorted(ALIASES)}")
    if alias not in allowed:
        raise PermissionError(f"'{caller}' may set only {sorted(allowed)}, not '{alias}'")


def flatten_params(config: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            out.update(flatten_params(value, name))
        else:
            text = value if isinstance(value, str) else json.dumps(value, default=str)
            out[name] = text[:_MAX_PARAM]
    return out


def _join_link_threads(timeout_s: float = 10.0) -> None:
    """Wait for MLflow's own prompt-to-experiment link threads (they log a 401 if the login has
    left the env by the time they run). Our explicit link makes their result redundant."""
    for t in threading.enumerate():
        if t.name.startswith("link_prompt_to_experiment_thread"):
            t.join(timeout_s)


def _is_absent(exc: MlflowException) -> bool:
    """Model or alias not found (MLflow reports a missing alias as INVALID_PARAMETER_VALUE)."""
    if "RESOURCE_DOES_NOT_EXIST" in str(exc.error_code):
        return True
    return "alias" in str(exc).lower() and "not found" in str(exc).lower()


@contextmanager
def _guard_errors(what: str) -> Iterator[None]:
    try:
        yield
    except TrackingError:
        raise
    except Exception as exc:
        raise TrackingError(f"MLflow {what} failed: {type(exc).__name__}") from None


@contextmanager
def default_http_retries() -> Iterator[None]:
    """Run MLflow calls with MLflow's default HTTP retries and timeout (``FAST_FAIL_ENV`` unset).

    For writes that must survive a network blip, such as the lineage after a Hub push.
    """
    saved = {k: os.environ.pop(k, None) for k in FAST_FAIL_ENV}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


@contextmanager
def _temp_env(values: Mapping[str, str]) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


class Tracker:
    def __init__(self, settings: Settings, artifact_location: str | None = None) -> None:
        """``artifact_location`` only applies when creating the experiment on a local store."""
        self.settings = settings
        self._artifact_location = artifact_location
        self.client = MlflowClient(
            tracking_uri=settings.mlflow_tracking_uri, registry_uri=settings.mlflow_tracking_uri
        )
        self._experiment_id: str | None = None

    def credential_env(self) -> dict[str, str]:
        """Tracking URI and login as env values. For the container launcher only; never log."""
        s = self.settings
        out = {"MLFLOW_TRACKING_URI": s.mlflow_tracking_uri}
        if s.mlflow_tracking_username and s.mlflow_tracking_password:
            out["MLFLOW_TRACKING_USERNAME"] = s.mlflow_tracking_username.get_secret_value()
            out["MLFLOW_TRACKING_PASSWORD"] = s.mlflow_tracking_password.get_secret_value()
        return out

    @contextmanager
    def _auth(self) -> Iterator[None]:
        """Credentials live in os.environ only while an MLflow call runs."""
        creds = {k: v for k, v in self.credential_env().items() if k != "MLFLOW_TRACKING_URI"}
        with _temp_env(creds):
            yield

    @contextmanager
    def credentials_in_env(self) -> Iterator[None]:
        """Credentials in ``os.environ`` for a whole scope (a data build), with fast-fail HTTP.

        Needed only by MLflow's background threads (system metrics, async trace export), which
        read them at request time. ``claude`` gets an allowlisted
        env and redaction workers drop them. The login is restored on exit, but ``FAST_FAIL_ENV``
        (no secrets) is **left set** for the rest of the process: MLflow drains its trace queue in
        an ``atexit`` hook, and with default retries a dead server would hold the exit for minutes.
        Names the caller already set are kept. Other callers use the per-call ``_auth``.
        """
        for key, value in FAST_FAIL_ENV.items():
            os.environ.setdefault(key, value)
        with _temp_env(self.credential_env()):
            yield

    @contextmanager
    def _guard(self, what: str) -> Iterator[None]:
        with self._auth(), _guard_errors(what):
            yield

    def check_server(self, timeout_s: int = 10) -> None:
        """Preflight: raise ``TrackingServerError`` if unreachable or the login is rejected."""
        fast = {
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
            "MLFLOW_HTTP_REQUEST_TIMEOUT": str(timeout_s),
        }
        try:
            with self._auth(), _temp_env(fast):
                self.client.search_experiments(max_results=1)
        except Exception as exc:
            raise TrackingServerError(
                f"tracking server not usable ({type(exc).__name__}); "
                "check MLFLOW_TRACKING_URI and credentials"
            ) from None

    # -- experiment and runs -------------------------------------------------------------

    def experiment_id(self) -> str:
        if self._experiment_id is None:
            name = self._checked_experiment_name()
            with self._guard("experiment lookup"):
                exp = self.client.get_experiment_by_name(name)
                exp_id = (
                    exp.experiment_id
                    if exp
                    else self.client.create_experiment(name, self._artifact_location)
                )
            self._experiment_id = _not_default(exp_id)
        return _not_default(self._experiment_id)

    def _checked_experiment_name(self) -> str:
        """``MLFLOW_EXPERIMENT_NAME``: ``Default`` raises, a name other than ``cx-voice`` warns."""
        name = self.settings.mlflow_experiment_name
        if name.strip() == DEFAULT_EXPERIMENT[0]:
            raise TrackingError(
                "refusing to log into MLflow's Default experiment; set MLFLOW_EXPERIMENT_NAME "
                f"to {EXPECTED_EXPERIMENT}"
            )
        if name != EXPECTED_EXPERIMENT:
            log.warning(
                "MLflow experiment is %r, not %r: runs will not show where the team looks",
                name,
                EXPECTED_EXPERIMENT,
            )
        return name

    def _create_run(self, tags: Mapping[str, str], context: Mapping[str, str] | None = None) -> Any:
        """Every run starts here: the run context tags under ``tags``. ``context``: the tags to
        use instead of this process's ``context_tags()`` (a queue job's own context)."""
        ctx = context_tags() if context is None else context
        return self.client.create_run(self.experiment_id(), tags={**ctx, **tags})

    def lookup_experiment_id(self) -> str | None:
        """The experiment's id, or ``None`` if it does not exist. Never creates it.

        Guarded like :meth:`experiment_id` (``Default`` raises), so no read, metadata write or
        prompt link reaches the Default experiment either.
        """
        if self._experiment_id is None:
            name = self._checked_experiment_name()
            with self._guard("experiment lookup"):
                exp = self.client.get_experiment_by_name(name)
            self._experiment_id = _not_default(exp.experiment_id) if exp else None
        return None if self._experiment_id is None else _not_default(self._experiment_id)

    def create_child_run(
        self,
        name: str,
        parent_run_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        *,
        inherit_env: bool = True,
    ) -> str:
        """Create a run, child of ``parent_run_id`` or ``$CXV_PARENT_RUN_ID`` if set.

        ``inherit_env=False`` ignores ``$CXV_PARENT_RUN_ID``: with no ``parent_run_id`` the run is
        top level whatever the environment holds (the stock baseline report, task 4.2)."""
        env_parent = os.environ.get(PARENT_RUN_ENV) if inherit_env else None
        parent = parent_run_id or env_parent or None
        tags = {**(tags or {}), RUN_NAME_TAG: name}
        with self._guard("create_run"):
            if parent:
                self.client.get_run(parent)  # unknown parent raises
                tags[PARENT_TAG] = parent
            run = self._create_run(tags)
        return str(run.info.run_id)

    def start_cycle(self, name: str) -> str:
        """Parent run of a training cycle; pass its id to children."""
        with self._guard("create_run"):
            run = self._create_run({RUN_NAME_TAG: name, "job_type": "cycle"})
        return str(run.info.run_id)

    def log_config(self, run_id: str, config: Mapping[str, Any], config_hash: str) -> None:
        """Log ``config`` (the resolved swift YAML, secrets-free) as params and as the artifact
        ``resolved.yaml``, and tag the run with the precomputed ``config_hash``.

        The hash comes from ``common.config.run_config_hash`` (spec 3.3); it is not recomputed.
        """
        items = list(flatten_params(config).items())
        with self._guard("config logging"):
            self.client.set_tag(run_id, "config_hash", config_hash)
            for i in range(0, len(items), _BATCH):
                self.client.log_batch(
                    run_id, params=[Param(k, v) for k, v in items[i : i + _BATCH]]
                )
            self.client.log_text(
                run_id, yaml.safe_dump(dict(config), sort_keys=True), "resolved.yaml"
            )

    def log_lineage(self, run_id: str, lineage: LineageRecord) -> None:
        with self._guard("lineage logging"):
            self.client.log_batch(
                run_id, params=[Param(k, v) for k, v in lineage.to_params().items()]
            )
            self.client.log_dict(run_id, lineage.model_dump(mode="json"), "lineage.json")
            self.client.log_text(run_id, lineage.to_markdown(), "lineage.md")

    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None:
        with self._guard("set_tags"):
            for key, value in tags.items():
                self.client.set_tag(run_id, key, value)

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        items = [Param(k, v[:_MAX_PARAM]) for k, v in params.items()]
        with self._guard("log_params"):
            for i in range(0, len(items), _BATCH):
                self.client.log_batch(run_id, params=items[i : i + _BATCH])

    def log_metrics(self, run_id: str, metrics: Mapping[str, float], step: int = 0) -> None:
        now = int(time.time() * 1000)
        items = [Metric(k, float(v), now, step) for k, v in metrics.items()]
        with self._guard("log_metrics"):
            for i in range(0, len(items), _BATCH):
                self.client.log_batch(run_id, metrics=items[i : i + _BATCH])

    def create_gpu_job_run(
        self,
        job_id: str,
        parent_run_id: str | None = None,
        context: Mapping[str, str] | None = None,
    ) -> str:
        """Lightweight run ``queue-<job_id>`` for a queue job that has no MLflow run of its own.

        ``context``: the job's run context tags (``context_tags(job.env)``), so the long-lived
        worker's own ``CXV_*`` variables never label another session's job.
        """
        tags = {RUN_NAME_TAG: f"queue-{job_id}", "cxv.kind": "gpu_job", "cxv.queue.job_id": job_id}
        if parent_run_id:
            tags[PARENT_TAG] = parent_run_id
        with self._guard("create_run"):
            run = self._create_run(tags, context)
        return str(run.info.run_id)

    def log_job_record(
        self,
        run_id: str,
        params: Mapping[str, str],
        tags: Mapping[str, str],
        metrics: Mapping[str, float],
        series: list[tuple[str, int, float, int]],
    ) -> None:
        """Queue record of a GPU job: final metrics, a stepped time series, tags, then params.

        Params go last because MLflow rejects a changed value of an existing param: on a reused
        run that must not cost the metrics. Series points are ``(key, step, value, wall time in
        ms)``. The caller bounds the calls in time (``ops.jobtrack.run_bounded``).
        """
        now = int(time.time() * 1000)
        points = [Metric(k, float(v), now, 0) for k, v in metrics.items()]
        points += [Metric(k, float(v), ts, step) for k, step, v, ts in series]
        with self._guard("log_job_record"):
            for i in range(0, len(points), _METRIC_BATCH):
                self.client.log_batch(run_id, metrics=points[i : i + _METRIC_BATCH])
            self.client.log_batch(run_id, tags=[RunTag(k, v) for k, v in tags.items()])
            self.client.log_batch(
                run_id, params=[Param(k, v[:_MAX_PARAM]) for k, v in params.items()]
            )

    def log_text(self, run_id: str, text: str, artifact_file: str) -> None:
        with self._guard("log_text"):
            self.client.log_text(run_id, text, artifact_file)

    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None:
        with self._guard("log_dict"):
            self.client.log_dict(run_id, dict(data), artifact_file)

    def log_table(self, run_id: str, rows: Mapping[str, list[Any]], artifact_file: str) -> None:
        """A table artifact (columns to lists); shown in the run's Artifacts tab."""
        with self._guard("log_table"):
            self.client.log_table(run_id, dict(rows), artifact_file)

    def rename_run(self, run_id: str, name: str) -> None:
        self.set_tags(run_id, {RUN_NAME_TAG: name})

    def ensure_experiment_metadata(self, description: str, tags: Mapping[str, str]) -> None:
        """Set the experiment description and ``tags`` that are missing. Never creates it.

        The description is the ``mlflow.note.content`` tag (the UI's experiment description).
        """
        exp_id = self.lookup_experiment_id()
        if exp_id is None:
            return
        wanted = {NOTE_TAG: description, **tags}
        with self._guard("experiment metadata"):
            have = self.client.get_experiment(exp_id).tags
            for key, value in wanted.items():
                if key not in have:
                    self.client.set_experiment_tag(exp_id, key, value)

    # -- prompt registry (visibility and lineage only; code is the source of truth) -----------

    def sync_prompt(
        self,
        name: str,
        text: str,
        sha256: str,
        git_sha: str,
        git_dirty: bool,
        *,
        create: bool = True,
        move_alias: bool = True,
        alias: str = PROMPT_ALIAS,
    ) -> PromptSync:
        """Register ``text`` as a new version of prompt ``name`` unless the latest has this sha.

        Version tags: ``sha256``, ``git_sha``, ``git_dirty``; commit message ``sha256 <12 hex>``.
        ``create=False`` never registers (a dirty ``--no-publish`` build): it reuses the latest
        version if that has this text, else returns ``version=None``. ``move_alias`` points
        ``alias`` (``in-use``) at the version. Never creates an experiment; the prompt is linked
        to the ``cx-voice`` experiment's Prompts tab when it exists.
        """
        exp_id = self.lookup_experiment_id()
        with self._guard(f"prompt sync ({name})"), self._experiment_scope(exp_id):
            latest = self._latest_prompt_version(name)
            same = latest is not None and latest.tags.get("sha256") == sha256
            if not same:
                if not create:
                    return PromptSync(name, None, False)
                latest = self.client.register_prompt(
                    name,
                    text,
                    commit_message=f"sha256 {sha256[:12]}",
                    tags={
                        "sha256": sha256,
                        "git_sha": git_sha,
                        "git_dirty": str(git_dirty).lower(),
                    },
                )
            assert latest is not None
            _join_link_threads()  # MLflow's own link must finish before ours (same tag)
            moved = False
            if move_alias and self._alias_version(name, alias) != latest.version:
                self.client.set_prompt_alias(name, alias, latest.version)
                moved = True
            if exp_id:
                self._link_prompt_experiment(name, exp_id)
        return PromptSync(name, int(latest.version), not same, moved)

    @contextmanager
    def _experiment_scope(self, exp_id: str | None) -> Iterator[None]:
        """Make ``register_prompt`` see ``cx-voice`` as the active experiment.

        Without it MLflow's own (asynchronous) experiment link would tag the prompt with the
        ``Default`` experiment. Sets the global tracking URI and ``MLFLOW_EXPERIMENT_ID`` for the
        duration of the call only.
        """
        if exp_id is None:
            yield
            return
        import mlflow

        previous = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
        try:
            with _temp_env({"MLFLOW_EXPERIMENT_ID": exp_id}):
                yield
                _join_link_threads()  # MLflow's async link needs the creds still in the env
        finally:
            mlflow.set_tracking_uri(previous)

    def _link_prompt_experiment(self, name: str, exp_id: str) -> None:
        """Show the prompt in the experiment's Prompts tab (what MLflow does asynchronously
        when an experiment is active; done here so it needs no global state or later thread)."""
        if exp_id in self._prompt_experiments(name):
            return
        have = self._prompt_experiments(name)
        value = "," + ",".join([*have, exp_id]) + ","
        try:
            self.client.set_prompt_tag(name, PROMPT_EXPERIMENT_IDS_TAG_KEY, value)
        except MlflowException:
            if exp_id not in self._prompt_experiments(name):  # lost a race with MLflow's own link
                raise

    def _prompt_experiments(self, name: str) -> list[str]:
        info = self.client.get_prompt(name)
        raw = info.tags.get(PROMPT_EXPERIMENT_IDS_TAG_KEY, "") if info else ""
        return [e for e in raw.split(",") if e]

    def _latest_prompt_version(self, name: str) -> Any:
        if self.client.get_prompt(name) is None:
            return None
        versions = self.client.search_prompt_versions(name, max_results=1000)
        return max(versions, key=lambda v: int(v.version), default=None)

    def _alias_version(self, name: str, alias: str) -> int | None:
        try:
            return int(self.client.get_prompt_version_by_alias(name, alias).version)
        except MlflowException:
            return None

    def link_prompt_to_run(self, run_id: str, name: str, version: int) -> None:
        """Show the prompt version on the run page (call from one thread)."""
        with self._guard("link prompt to run"):
            # a PromptVersion object: a URI makes MLflow call load_prompt, which links the
            # prompt to the Default experiment
            pv = self.client.get_prompt_version(name, version)
            self.client.link_prompt_version_to_run(run_id, pv)

    def log_dataset_input(
        self, run_id: str, name: str, digest: str, source_uri: str, *, context: str = "training"
    ) -> None:
        """Record a dataset (a Hub repo at a revision) as an input of the run."""
        source = json.dumps({"uri": source_uri})
        ds = Dataset(name=name, digest=digest, source_type="http", source=source)
        tags = [InputTag(key="mlflow.data.context", value=context)]
        with self._guard("log_dataset_input"):
            self.client.log_inputs(run_id, datasets=[DatasetInput(ds, tags)])

    def find_run_by_tag(self, key: str, value: str) -> str | None:
        """Newest run of the experiment with tag ``key=value`` (``None`` if there is none)."""
        safe = value.replace("'", "''")
        exp_id = self.lookup_experiment_id()  # lookup only: approve must not create anything
        if exp_id is None:
            return None
        with self._guard("find_run_by_tag"):
            runs = self.client.search_runs(
                [exp_id],
                filter_string=f"tags.`{key}` = '{safe}'",
                order_by=["attributes.start_time DESC"],
                max_results=1,
            )
        return str(runs[0].info.run_id) if runs else None

    def find_run_by_param(self, key: str, value: str) -> str | None:
        """Newest run of the experiment with param ``key=value`` (``None`` if there is none)."""
        safe = value.replace("'", "''")
        exp_id = self.lookup_experiment_id()
        if exp_id is None:
            return None
        with self._guard("find_run_by_param"):
            runs = self.client.search_runs(
                [exp_id],
                filter_string=f"params.`{key}` = '{safe}'",
                order_by=["attributes.start_time DESC"],
                max_results=1,
            )
        return str(runs[0].info.run_id) if runs else None

    def get_run_tags(self, run_id: str) -> dict[str, str]:
        with self._guard("get_run"):
            return dict(self.client.get_run(run_id).data.tags)

    def get_run_end_time(self, run_id: str) -> int | None:
        """End time of a run in epoch milliseconds (``None`` while it is running)."""
        with self._guard("get_run"):
            end = self.client.get_run(run_id).info.end_time
        return int(end) if end is not None else None

    def load_json_artifact(self, run_id: str, artifact_file: str) -> Any:
        """The parsed JSON of a run artifact (``TrackingError`` when it is missing)."""
        with tempfile.TemporaryDirectory() as tmp, self._guard("download_artifacts"):
            local = self.client.download_artifacts(run_id, artifact_file, tmp)
            return json.loads(Path(local).read_text(encoding="utf-8"))

    def finish_run(self, run_id: str, ok: bool = True) -> None:
        self.end_run(run_id, "FINISHED" if ok else "FAILED")

    def end_run(self, run_id: str, status: str) -> None:
        """Terminate with ``FINISHED``, ``FAILED`` or ``KILLED``."""
        if status not in RUN_END_STATUSES:
            raise ValueError(f"run status must be one of {sorted(RUN_END_STATUSES)}")
        with self._guard("finish_run"):
            self.client.set_terminated(run_id, status)

    def container_env(self, run_id: str) -> dict[str, str]:
        """Env for a containerised ``swift`` run (``report_to mlflow``) to log into ``run_id``.

        Returns ``MLFLOW_RUN_ID`` and ``MLFLOW_EXPERIMENT_NAME``. Forward the names in
        ``FORWARD_ENV`` too, with values from ``credential_env()``, straight into the container
        env (never log them). If the container dies, the host must call ``fail_run_if_running``:
        the HF MLflow callback ends the run FINISHED only on success.
        """
        return {
            "MLFLOW_RUN_ID": run_id,
            "MLFLOW_EXPERIMENT_NAME": self.settings.mlflow_experiment_name,
        }

    def fail_run_if_running(self, run_id: str) -> bool:
        """Mark the run FAILED if it is still RUNNING; True if it was changed."""
        return self._end_if_running(run_id, RunStatus.FAILED)

    def finish_run_if_running(self, run_id: str) -> bool:
        """Mark the run FINISHED if it is still RUNNING (a done job); True if changed."""
        return self._end_if_running(run_id, RunStatus.FINISHED)

    def kill_run_if_running(self, run_id: str) -> bool:
        """Mark the run KILLED if it is still RUNNING (a cancelled job); True if changed."""
        return self._end_if_running(run_id, RunStatus.KILLED)

    def _end_if_running(self, run_id: str, status: int) -> bool:
        with self._guard("end_run_if_running"):
            try:
                current = self.client.get_run(run_id).info.status
                if current != RunStatus.to_string(RunStatus.RUNNING):
                    return False
                self.client.set_terminated(run_id, RunStatus.to_string(status))
            except MlflowException as exc:
                gone = "RESOURCE_DOES_NOT_EXIST" in str(exc.error_code)
                if gone or "lifecycle_stage" in str(exc) or "deleted" in str(exc).lower():
                    return False  # missing or deleted run: nothing left to close
                raise
        return True

    @contextmanager
    def run(
        self,
        name: str,
        config: Mapping[str, Any],
        config_hash: str,
        lineage: LineageRecord | None = None,
        *,
        parent_run_id: str | None = None,
    ) -> Iterator[str]:
        """Run context: logs config + lineage, marks FAILED if the body raises.

        ``config_hash`` must equal ``lineage.config_hash`` when a lineage is given.
        """
        if lineage is not None and lineage.config_hash != config_hash:
            raise ValueError("config_hash does not match lineage.config_hash")
        run_id = self.create_child_run(name, parent_run_id)
        try:
            self.log_config(run_id, config, config_hash)
            if lineage is not None:
                self.log_lineage(run_id, lineage)
            yield run_id
        except BaseException:
            self.finish_run(run_id, ok=False)
            raise
        self.finish_run(run_id)

    # -- registry ------------------------------------------------------------------------

    def register_version(
        self,
        base: str,
        hub_repo: str,
        revision: str,
        lineage: LineageRecord,
        model_card_md: str,
        *,
        hub_tag: str | None = None,
        train_tags: Mapping[str, str] | None = None,
    ) -> str:
        """Register ``hub_repo@revision`` as a version of ``cx-voice-<base>``.

        Idempotent per Hub commit SHA: an existing version with that ``hub_revision`` is
        returned and nothing is created. Returns the version number as a string.

        ``train_tags`` (the ``cxv.dataset_approved`` / ``cxv.experiment_only`` /
        ``cxv.dataset_partial`` tags and ``cxv.train.run_id`` of the training run) are set on the
        register run; any other key raises ``ValueError``. Without ``cxv.dataset_approved=true``
        on the register run itself, ``set_alias`` refuses the version. If anything after the run
        is created fails, the run is ended FAILED and the error re-raised.
        """
        bad_keys = sorted(set(train_tags or {}) - TRAIN_TAG_KEYS)
        if bad_keys:
            raise ValueError(f"train_tags may only set {sorted(TRAIN_TAG_KEYS)}, got {bad_keys}")
        if not revision:
            raise ValueError("revision (the checkpoint commit sha) is required")
        if hub_tag is not None and not _HUB_TAG.fullmatch(hub_tag):
            raise ValueError(f"hub tag must look like 'v3', got '{hub_tag}'")
        name = model_name(base)
        existing = self._versions_with_tag(name, "hub_revision", revision)
        if existing:
            return str(min(existing))
        run_id = self.create_child_run(f"register-{revision[:8]}")
        try:
            manifest = {
                "hub_repo": hub_repo,
                "hub_revision": revision,
                "hub_tag": hub_tag,
                "lineage": lineage.model_dump(mode="json"),
            }
            tags = {
                "hub_repo": hub_repo,
                "hub_revision": revision,
                "config_hash": lineage.config_hash,
            }
            if hub_tag:
                tags["hub_tag"] = hub_tag
            if train_tags:
                self.set_tags(run_id, train_tags)
            with self._guard("register_version"):
                self.client.log_dict(run_id, manifest, f"{MANIFEST_DIR}/lineage.json")
                self.client.log_text(run_id, model_card_md, f"{MANIFEST_DIR}/MODEL_CARD.md")
                try:
                    self.client.create_registered_model(name)
                except MlflowException as exc:
                    if "RESOURCE_ALREADY_EXISTS" not in str(exc.error_code):
                        raise
                mv = self.client.create_model_version(
                    name, source=f"runs:/{run_id}/{MANIFEST_DIR}", run_id=run_id, tags=tags
                )
        except BaseException:
            with suppress(Exception):
                self.fail_run_if_running(run_id)
            raise
        self.finish_run(run_id)
        return str(mv.version)

    def find_versions_by_tag(self, base: str, key: str, value: str) -> list[int]:
        """Version numbers of ``cx-voice-<base>`` whose tag ``key`` equals ``value``."""
        return self._versions_with_tag(model_name(base), key, value)

    def get_version(self, base: str, version: str) -> VersionInfo:
        """Tags and source run of one version (``TrackingError`` when it does not exist)."""
        name = model_name(base)
        with self._guard("get_model_version"):
            mv = self.client.get_model_version(name, str(version))
        return VersionInfo(name, str(mv.version), dict(mv.tags or {}), mv.run_id or None)

    def set_version_tags(self, base: str, version: str, tags: Mapping[str, str]) -> None:
        """Set allowlisted tags on a version (``VERSION_TAG_KEYS`` only; any
        other key raises ``ValueError``). ``hub_tag`` must look like ``v3``."""
        bad = sorted(set(tags) - VERSION_TAG_KEYS)
        if bad:
            raise ValueError(f"version tags may only set {sorted(VERSION_TAG_KEYS)}, got {bad}")
        hub_tag = tags.get("hub_tag")
        if hub_tag is not None and not _HUB_TAG.fullmatch(hub_tag):
            raise ValueError(f"hub tag must look like 'v3', got '{hub_tag}'")
        name = model_name(base)
        with self._guard("set_version_tags"):
            for key, value in tags.items():
                self.client.set_model_version_tag(name, str(version), key, value)

    def _versions_with_tag(self, name: str, key: str, value: str) -> list[int]:
        safe = value.replace("'", "''")
        with self._guard(f"model version search ({key})"):
            found = self.client.search_model_versions(f"name='{name}' and tag.{key}='{safe}'")
        return [int(mv.version) for mv in found]

    def set_alias(self, base: str, alias: str, version: str, *, caller: str) -> None:
        """Only ``gate`` (``candidate``) and ``serve`` (``uat``, ``champion``) may call this."""
        check_alias_caller(alias, caller)
        # A plain client call turns a connection error into TrackingError (``_guard_errors``),
        # which the promotion check reads as a refusal; probe first so an outage is reported
        # as ``TrackingServerError`` (exit 3), not as a refused promotion.
        self.check_server()
        self._check_promotable(base, version, alias)
        with self._guard("set_alias"):
            self.client.set_registered_model_alias(model_name(base), alias, str(version))

    def check_promotable(self, base: str, version: str, alias: str) -> None:
        """Public form of the promotion check ``set_alias`` runs (``PromotionRefused`` when the
        version must not get ``alias``; ``TrackingServerError`` when the server is unreachable)."""
        self._check_promotable(base, version, alias)

    def _check_promotable(self, base: str, version: str, alias: str) -> None:
        """Fail closed. Approval (``cxv.dataset_approved=true``) must be on the version's own
        register run (only ``register_version(train_tags=...)`` sets it); the parent run can add
        blockers but never approval. ``EXPERIMENT_BLOCKERS`` on either run refuse. A version
        without a run, or with unreadable run tags, is refused; an unreachable server raises
        ``TrackingServerError`` unchanged."""
        name = model_name(base)
        what = f"alias '{alias}' refused for {name} version {version}"
        try:
            with self._guard("promotion check"):
                run_id = self.client.get_model_version(name, str(version)).run_id
                if not run_id:
                    raise PromotionRefused(f"{what}: the version has no source run")
                tags = dict(self.client.get_run(run_id).data.tags)
                parent = tags.get(PARENT_TAG)
                parent_tags = dict(self.client.get_run(parent).data.tags) if parent else {}
        except (PromotionRefused, TrackingServerError):
            raise
        except TrackingError as exc:
            raise PromotionRefused(f"{what}: cannot read its run tags ({exc})") from None
        for where, found in (("run", tags), ("parent run", parent_tags)):
            bad = [f"{k}={v}" for k, v in EXPERIMENT_BLOCKERS.items() if found.get(k) == v]
            if bad:
                raise PromotionRefused(
                    f"{what}: its {where} is {', '.join(bad)} (experiment-only data must not be "
                    "promoted)"
                )
        if tags.get(APPROVED_TAG) != "true":
            raise PromotionRefused(
                f"{what}: its register run does not carry {APPROVED_TAG}=true "
                "(register the version with train_tags from the training run)"
            )

    def alias_exists(self, base: str, alias: str) -> bool:
        """False if the alias (or the model) is absent; ``TrackingServerError`` if unreachable."""
        try:
            with self._auth():
                self.client.get_model_version_by_alias(model_name(base), alias)
        except MlflowException as exc:
            if _is_absent(exc):
                return False
            raise TrackingServerError(
                f"cannot read alias '{alias}' ({type(exc).__name__}); is MLflow reachable?"
            ) from None
        except Exception as exc:
            raise TrackingServerError(
                f"cannot read alias '{alias}' ({type(exc).__name__}); is MLflow reachable?"
            ) from None
        return True

    def get_alias(self, base: str, alias: str) -> str | None:
        """Version number the alias points to, or None."""
        if not self.alias_exists(base, alias):
            return None
        with self._guard("get_alias"):
            return str(self.client.get_model_version_by_alias(model_name(base), alias).version)

    def resolve_alias(self, base: str, alias: str) -> ResolvedVersion:
        """Alias to Hub coordinates (repo, revision, tag) from the version's tags."""
        name = model_name(base)
        with self._guard(f"resolve_alias ({alias})"):
            mv = self.client.get_model_version_by_alias(name, alias)
        tags = mv.tags or {}
        if "hub_repo" not in tags or "hub_revision" not in tags:
            raise TrackingError(f"{name} version {mv.version} has no Hub coordinates")
        return ResolvedVersion(
            name, str(mv.version), tags["hub_repo"], tags["hub_revision"], tags.get("hub_tag")
        )

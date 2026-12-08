"""MLflow 3 client: cycle/child runs, dataset inputs, registry lineage, aliases, traces.

Nothing heavy goes to MLflow. Datasets are logged as inputs whose source points at the Hub repo
at a tag; model versions hold only a small lineage manifest (JSON) and a model card that point
at the Hub repo at ``vK``. Weights stay on the Hub.

Why plain artifacts and not pyfunc: a pyfunc model needs a loadable python model and would pull
in or imply weights. The registry here is a lineage index, so a version's source is a run
artifact folder (``lineage.json`` + ``MODEL_CARD.md``) and the Hub coordinates are version tags.

Failure policy: the server is checked up front (``check_server``, callers map the error to exit
code 3). Any later MLflow error is wrapped in ``TrackingError`` and raised; lineage is never
skipped silently.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.data.huggingface_dataset_source import HuggingFaceDatasetSource
from mlflow.entities import AssessmentSource, AssessmentSourceType, Dataset, RunStatus
from mlflow.entities.dataset_input import DatasetInput
from mlflow.entities.input_tag import InputTag
from mlflow.entities.param import Param
from mlflow.exceptions import MlflowException
from pydantic import BaseModel

from cx_voice.common.config import config_hash
from cx_voice.common.env import Settings
from cx_voice.common.hub import hf_reference
from cx_voice.common.lineage import LineageRecord

PARENT_RUN_ENV = "CXV_PARENT_RUN_ID"
PARENT_TAG = "mlflow.parentRunId"
RUN_NAME_TAG = "mlflow.runName"
ALIASES = ("candidate", "uat", "champion")
ALIAS_CALLERS = ("gate", "serve")
# Which aliases each caller may set (ADR-009): gate only `candidate`; serve `uat` and `champion`.
CALLER_ALIASES: Mapping[str, frozenset[str]] = {
    "gate": frozenset({"candidate"}),
    "serve": frozenset({"uat", "champion"}),
}
Caller = Literal["gate", "serve"]
_TAG_RE = re.compile(r"^v\d+$")
MANIFEST_DIR = "manifest"
_BATCH = 100
_MAX_PARAM = 5000


class TrackingError(RuntimeError):
    """Any tracking failure. Never contains credentials."""


class TrackingServerError(TrackingError):
    """Server unreachable or auth failed. CLI callers exit with code 3."""


def check_alias(alias: str) -> str:
    if alias not in ALIASES:
        raise ValueError(f"unknown alias '{alias}': expected one of {', '.join(ALIASES)}")
    return alias


def check_caller(caller: str) -> str:
    if caller not in ALIAS_CALLERS:
        raise PermissionError(f"aliases are set only by 'cxv gate' or 'cxv serve', not '{caller}'")
    return caller


def check_caller_alias(caller: str, alias: str) -> None:
    check_caller(caller)
    check_alias(alias)
    if alias not in CALLER_ALIASES[caller]:
        allowed = ", ".join(sorted(CALLER_ALIASES[caller]))
        raise PermissionError(f"'cxv {caller}' may set only: {allowed}; not '{alias}'")


def check_hub_tag(hub_tag: str) -> str:
    if not _TAG_RE.fullmatch(hub_tag):
        raise ValueError(f"hub tag must look like 'v3', got '{hub_tag}'")
    return hub_tag


def model_name(track_base: str) -> str:
    return f"cx-voice-{track_base}"


def _flatten(prefix: str, value: Any, out: dict[str, str]) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    else:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        out[prefix] = text[:_MAX_PARAM]


def flatten_params(config: Mapping[str, BaseModel]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, model in config.items():
        _flatten(name, model.model_dump(mode="json"), out)
    return out


def pseudonymize(identifier: str, salt: str) -> str:
    """Stable pseudonymous reviewer id for ``trace_uat_decision``."""
    digest = hashlib.sha256(f"{salt}:{identifier}".encode()).hexdigest()
    return f"rev-{digest[:12]}"


def _wrap(what: str, exc: Exception) -> TrackingError:
    return TrackingError(f"MLflow {what} failed: {type(exc).__name__}: {exc}")


@contextmanager
def _guard(what: str) -> Iterator[None]:
    """Turn any failure of the wrapped MLflow calls into ``TrackingError`` (chained)."""
    try:
        yield
    except TrackingError:
        raise
    except Exception as exc:
        raise _wrap(what, exc) from exc


@contextmanager
def _temp_env(values: Mapping[str, str]) -> Iterator[None]:
    """Set env vars for the duration of the block, then restore the previous state."""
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


@dataclass(frozen=True)
class ResolvedVersion:
    """A registry version with the Hub coordinates recorded in its manifest."""

    track_base: str
    version: str
    hub_repo: str
    hub_revision: str
    hub_tag: str | None


class Tracker:
    def __init__(self, settings: Settings, artifact_location: str | None = None) -> None:
        """``artifact_location`` only applies when creating the experiment on a local store.

        Against a server the server's artifact root is used; leave it unset.
        """
        self.settings = settings
        self._artifact_location = artifact_location
        self._apply_env()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        self.client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        self._experiment_id: str | None = None

    def _apply_env(self) -> None:
        s = self.settings
        if s.mlflow_tracking_username and s.mlflow_tracking_password:
            os.environ["MLFLOW_TRACKING_USERNAME"] = s.mlflow_tracking_username.get_secret_value()
            os.environ["MLFLOW_TRACKING_PASSWORD"] = s.mlflow_tracking_password.get_secret_value()

    def check_server(self, timeout_s: int = 10) -> None:
        """Preflight: raise ``TrackingServerError`` if the server is unreachable or auth fails.

        Fail-fast HTTP settings (no retries, short timeout) apply only during this check and
        the previous values are restored, so later calls in a long run keep MLflow's retries.
        """
        fast = {
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
            "MLFLOW_HTTP_REQUEST_TIMEOUT": str(timeout_s),
        }
        try:
            with _temp_env(fast):
                self.client.search_experiments(max_results=1)
        except Exception as exc:  # connection, auth, DNS: all mean "not usable"
            raise TrackingServerError(
                f"tracking server not usable at {self.settings.mlflow_tracking_uri} "
                f"({type(exc).__name__}); check MLFLOW_TRACKING_URI and credentials"
            ) from None

    # -- experiment and runs -------------------------------------------------------------

    def experiment_id(self) -> str:
        if self._experiment_id is None:
            name = self.settings.mlflow_experiment_name
            with _guard("experiment lookup"):
                exp = self.client.get_experiment_by_name(name)
                self._experiment_id = (
                    exp.experiment_id
                    if exp
                    else self.client.create_experiment(name, self._artifact_location)
                )
        return self._experiment_id

    def _create_run(self, name: str, tags: dict[str, str]) -> str:
        with _guard("create_run"):
            run = self.client.create_run(self.experiment_id(), tags={RUN_NAME_TAG: name, **tags})
        return str(run.info.run_id)

    def start_cycle(self, name: str, config: Mapping[str, BaseModel] | None = None) -> str:
        """Start the parent run of a training cycle and return its run id.

        Pass the id to child jobs (``parent_run_id=`` or env ``CXV_PARENT_RUN_ID``).
        """
        run_id = self._create_run(name, {"job_type": "cycle"})
        if config:
            self._log_config(run_id, config)
        return run_id

    def start_run(
        self,
        job_type: str,
        config: Mapping[str, BaseModel],
        lineage: LineageRecord | None = None,
        *,
        parent_run_id: str | None = None,
        parent: str | None = None,
    ) -> str:
        """Start a child run (sft, opd, eval...) and return its run id.

        The parent is an existing run id: ``parent_run_id`` (``parent`` is an alias), else
        ``$CXV_PARENT_RUN_ID``, else none (top-level run). Works across containers.
        """
        parent_id = parent_run_id or parent or os.environ.get(PARENT_RUN_ENV) or None
        tags = {"job_type": job_type}
        if parent_id:
            self._require_run(parent_id)
            tags[PARENT_TAG] = parent_id
        run_id = self._create_run(job_type, tags)
        self._log_config(run_id, config)
        if lineage is not None:
            self._log_lineage(run_id, lineage)
        return run_id

    def _require_run(self, run_id: str) -> None:
        with _guard(f"parent run lookup ({run_id})"):
            self.client.get_run(run_id)

    def _log_config(self, run_id: str, config: Mapping[str, BaseModel]) -> None:
        items = list(flatten_params(config).items())
        resolved = {k: m.model_dump(mode="json") for k, m in config.items()}
        with _guard("config logging"):
            self.client.set_tag(run_id, "config_hash", config_hash(*config.values()))
            for i in range(0, len(items), _BATCH):
                chunk = [Param(k, v) for k, v in items[i : i + _BATCH]]
                self.client.log_batch(run_id, params=chunk)
            self.client.log_text(
                run_id, yaml.safe_dump(resolved, sort_keys=True), "resolved_config.yaml"
            )

    def _log_lineage(self, run_id: str, lineage: LineageRecord) -> None:
        with _guard("lineage logging"):
            self.client.log_dict(run_id, lineage.model_dump(mode="json"), "lineage.json")
            self.client.set_tag(run_id, "dataset_revision", lineage.dataset_revision)

    def finish_run(self, run_id: str, ok: bool = True) -> None:
        status = RunStatus.to_string(RunStatus.FINISHED if ok else RunStatus.FAILED)
        with _guard("finish_run"):
            self.client.set_terminated(run_id, status)

    @contextmanager
    def run(self, job_type: str, config: Mapping[str, BaseModel], **kw: Any) -> Iterator[str]:
        run_id = self.start_run(job_type, config, **kw)
        try:
            yield run_id
        except BaseException:
            self.finish_run(run_id, ok=False)
            raise
        self.finish_run(run_id)

    # -- datasets ------------------------------------------------------------------------

    def log_dataset(
        self,
        run_id: str,
        repo: str,
        tag: str,
        revision: str,
        *,
        context: str = "training",
        name: str | None = None,
    ) -> None:
        """Record the dataset as a run input. The source is the HF repo at ``tag``; no upload."""
        source = HuggingFaceDatasetSource(path=repo, revision=tag)
        digest = revision[:16] or hashlib.sha256(tag.encode()).hexdigest()[:16]
        ds = Dataset(
            name=name or repo,
            digest=digest,
            source_type="hugging_face",
            source=source.to_json(),
        )
        entity = DatasetInput(ds, [InputTag("mlflow.data.context", context)])
        with _guard("log_dataset"):
            self.client.log_inputs(run_id, datasets=[entity])
            self.client.set_tag(run_id, "dataset_ref", hf_reference(repo, "dataset", revision))
            self.client.set_tag(run_id, "dataset_tag", tag)

    def mark_approved(self, run_id: str) -> None:
        """Tag the dataset-build run ``approved=true`` (a tag, not a registry alias)."""
        with _guard("mark_approved"):
            self.client.set_tag(run_id, "approved", "true")

    # -- registry ------------------------------------------------------------------------

    def register_model_version(
        self,
        track_base: str,
        hub_repo: str,
        revision: str,
        lineage: LineageRecord,
        model_card_md: str,
        *,
        hub_tag: str | None = None,
        run_id: str | None = None,
    ) -> str:
        """Register the checkpoint ``hub_repo@revision`` as a version of ``cx-voice-<base>``.

        Called by ``cxv gate`` at the candidate checkpoint, before any ``vK`` tag exists.
        Idempotent: if a version already carries ``hub_revision=<revision>`` it is returned and
        nothing is registered. ``cxv publish`` later adds ``vK`` with ``tag_published``.
        Stores only lineage JSON + model card; returns the version number as a string.
        """
        if not revision:
            raise ValueError("revision (the checkpoint commit sha) is required")
        if hub_tag is not None:
            check_hub_tag(hub_tag)
        name = model_name(track_base)
        existing = self._find_by_tag(name, "hub_revision", revision)
        if existing is not None:
            return existing
        own_run = run_id is None
        rid = run_id or self._create_run(f"register-{revision[:8]}", {"job_type": "register"})
        manifest = {
            "hub_repo": hub_repo,
            "hub_tag": hub_tag,
            "hub_revision": revision,
            "hub_uri": hf_reference(hub_repo, "model", revision),
            "lineage": lineage.model_dump(mode="json"),
        }
        tags = {
            "hub_repo": hub_repo,
            "hub_revision": revision,
            "config_hash": lineage.config_hash,
        }
        if hub_tag is not None:
            tags["hub_tag"] = hub_tag
        with _guard("register_model_version"):
            self.client.log_dict(rid, manifest, f"{MANIFEST_DIR}/lineage.json")
            self.client.log_text(rid, model_card_md, f"{MANIFEST_DIR}/MODEL_CARD.md")
            self._ensure_registered_model(name)
            mv = self.client.create_model_version(
                name, source=f"runs:/{rid}/{MANIFEST_DIR}", run_id=rid, tags=tags
            )
        if own_run:
            self.finish_run(rid)
        return str(mv.version)

    def _ensure_registered_model(self, name: str) -> None:
        try:
            self.client.create_registered_model(name)
        except MlflowException as exc:
            if "RESOURCE_ALREADY_EXISTS" not in str(getattr(exc, "error_code", "")):
                raise

    def _find_by_tag(self, name: str, key: str, value: str) -> str | None:
        """Version of ``name`` whose tag ``key`` equals ``value`` (lowest version), else None."""
        safe = value.replace("'", "''")
        with _guard(f"model version search ({key})"):
            found = self.client.search_model_versions(f"name='{name}' and tag.{key}='{safe}'")
        if not found:
            return None
        return str(min(int(mv.version) for mv in found))

    def set_version_tags(self, track_base: str, version: str, tags: Mapping[str, str]) -> None:
        """Set tags on a registered version of ``cx-voice-<base>``."""
        name = model_name(track_base)
        with _guard("set_version_tags"):
            for k, v in tags.items():
                self.client.set_model_version_tag(name, str(version), k, v)

    def tag_published(self, track_base: str, version: str, hub_tag: str) -> None:
        """``cxv publish``: record that ``version`` was published as Hub tag ``vK``."""
        check_hub_tag(hub_tag)
        owner = self.version_for_tag(track_base, hub_tag)
        if owner is not None and owner != str(version):
            raise TrackingError(f"hub tag {hub_tag} already belongs to version {owner}")
        self.set_version_tags(track_base, version, {"hub_tag": hub_tag})

    def version_for_tag(self, track_base: str, hub_tag: str) -> str | None:
        """Version number carrying Hub tag ``vK``, or None."""
        return self._find_by_tag(model_name(track_base), "hub_tag", check_hub_tag(hub_tag))

    def resolve_alias(self, track_base: str, alias: str) -> ResolvedVersion:
        """Version an alias points to, with the Hub repo/revision/tag from its manifest tags."""
        check_alias(alias)
        name = model_name(track_base)
        with _guard(f"resolve_alias ({alias})"):
            mv = self.client.get_model_version_by_alias(name, alias)
        tags = mv.tags or {}
        if "hub_repo" not in tags or "hub_revision" not in tags:
            raise TrackingError(f"{name} version {mv.version} has no Hub coordinates")
        return ResolvedVersion(
            track_base=track_base,
            version=str(mv.version),
            hub_repo=tags["hub_repo"],
            hub_revision=tags["hub_revision"],
            hub_tag=tags.get("hub_tag"),
        )

    def set_alias(self, track_base: str, alias: str, version: str, *, caller: str) -> None:
        """Point ``alias`` at ``version``. ``gate`` may set ``candidate``; ``serve`` ``uat`` and
        ``champion``. Any other caller or alias raises."""
        check_caller_alias(caller, alias)
        with _guard("set_alias"):
            self.client.set_registered_model_alias(model_name(track_base), alias, str(version))

    # -- traces --------------------------------------------------------------------------

    def _trace(
        self,
        name: str,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        tags: Mapping[str, str],
    ) -> str:
        with _guard("trace logging"):
            span = mlflow.start_span_no_context(
                name, inputs=dict(inputs), experiment_id=self.experiment_id()
            )
            span.set_outputs(dict(outputs))
            span.end()
            trace_id = str(span.trace_id)
            mlflow.flush_trace_async_logging()
            for k, v in tags.items():
                self.client.set_trace_tag(trace_id, k, v)
        return trace_id

    def trace_judged_pair(
        self,
        *,
        prompt: str,
        response_a: str,
        response_b: str,
        verdict: str,
        rationale: str,
        judge_model: str,
        run_id: str | None = None,
    ) -> str:
        """One trace per L2 judged pair. Returns the trace id."""
        tags = {"kind": "l2_judged_pair", "judge_model": judge_model}
        if run_id:
            tags["run_id"] = run_id
        return self._trace(
            "l2_judged_pair",
            {"prompt": prompt, "response_a": response_a, "response_b": response_b},
            {"verdict": verdict, "rationale": rationale},
            tags,
        )

    def trace_uat_decision(
        self,
        *,
        prompt: str,
        response: str,
        decision: str,
        reviewer_id: str,
        rationale: str | None = None,
        model_version: str | None = None,
    ) -> str:
        """Log a UAT trace and attach the reviewer decision as HUMAN feedback."""
        if "@" in reviewer_id:
            raise ValueError("reviewer_id must be pseudonymous, not an email address")
        tags = {"kind": "uat_decision"}
        if model_version:
            tags["model_version"] = model_version
        trace_id = self._trace("uat_decision", {"prompt": prompt}, {"response": response}, tags)
        with _guard("log_feedback"):
            mlflow.log_feedback(
                trace_id=trace_id,
                name="uat_decision",
                value=decision,
                rationale=rationale,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.HUMAN, source_id=reviewer_id
                ),
            )
        return trace_id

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
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.data.meta_dataset import MetaDataset
from mlflow.entities import AssessmentSource, AssessmentSourceType, RunStatus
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
Caller = Literal["gate", "serve"]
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


class _HubDataset(MetaDataset):
    """Metadata-only dataset. MLflow 3.18 ``MetaDataset`` leaves abstract ``profile`` unset."""

    @property
    def profile(self) -> Any | None:
        return None


def _wrap(what: str, exc: Exception) -> TrackingError:
    return TrackingError(f"MLflow {what} failed: {type(exc).__name__}: {exc}")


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
        """Preflight: raise ``TrackingServerError`` if the server is unreachable or auth fails."""
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", str(timeout_s))
        try:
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
            try:
                exp = self.client.get_experiment_by_name(name)
                self._experiment_id = (
                    exp.experiment_id
                    if exp
                    else self.client.create_experiment(name, self._artifact_location)
                )
            except MlflowException as exc:
                raise _wrap("experiment lookup", exc) from None
        return self._experiment_id

    def _create_run(self, name: str, tags: dict[str, str]) -> str:
        try:
            run = self.client.create_run(self.experiment_id(), tags={RUN_NAME_TAG: name, **tags})
        except MlflowException as exc:
            raise _wrap("create_run", exc) from None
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
        try:
            self.client.get_run(run_id)
        except MlflowException as exc:
            raise _wrap(f"parent run lookup ({run_id})", exc) from None

    def _log_config(self, run_id: str, config: Mapping[str, BaseModel]) -> None:
        items = list(flatten_params(config).items())
        resolved = {k: m.model_dump(mode="json") for k, m in config.items()}
        try:
            self.client.set_tag(run_id, "config_hash", config_hash(*config.values()))
            for i in range(0, len(items), _BATCH):
                chunk = [Param(k, v) for k, v in items[i : i + _BATCH]]
                self.client.log_batch(run_id, params=chunk)
            self.client.log_text(
                run_id, yaml.safe_dump(resolved, sort_keys=True), "resolved_config.yaml"
            )
        except MlflowException as exc:
            raise _wrap("config logging", exc) from None

    def _log_lineage(self, run_id: str, lineage: LineageRecord) -> None:
        try:
            self.client.log_dict(run_id, lineage.model_dump(mode="json"), "lineage.json")
            self.client.set_tag(run_id, "dataset_revision", lineage.dataset_revision)
        except MlflowException as exc:
            raise _wrap("lineage logging", exc) from None

    def finish_run(self, run_id: str, ok: bool = True) -> None:
        status = RunStatus.to_string(RunStatus.FINISHED if ok else RunStatus.FAILED)
        try:
            self.client.set_terminated(run_id, status)
        except MlflowException as exc:
            raise _wrap("finish_run", exc) from None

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
        from mlflow.data.huggingface_dataset_source import HuggingFaceDatasetSource

        source = HuggingFaceDatasetSource(path=repo, revision=tag)
        ds = _HubDataset(source, name=name or repo, digest=revision[:16])
        entity = DatasetInput(ds._to_mlflow_entity(), [InputTag("mlflow.data.context", context)])
        try:
            self.client.log_inputs(run_id, datasets=[entity])
            self.client.set_tag(run_id, "dataset_ref", hf_reference(repo, "dataset", revision))
            self.client.set_tag(run_id, "dataset_tag", tag)
        except MlflowException as exc:
            raise _wrap("log_dataset", exc) from None

    def mark_approved(self, run_id: str) -> None:
        """Tag the dataset-build run ``approved=true`` (a tag, not a registry alias)."""
        try:
            self.client.set_tag(run_id, "approved", "true")
        except MlflowException as exc:
            raise _wrap("mark_approved", exc) from None

    # -- registry ------------------------------------------------------------------------

    def register_model_version(
        self,
        track_base: str,
        hub_repo: str,
        tag_vK: str,  # noqa: N803
        revision: str,
        lineage: LineageRecord,
        model_card_md: str,
        *,
        run_id: str | None = None,
    ) -> str:
        """Add a version to ``cx-voice-<base>``. Stores only lineage JSON + model card."""
        name = model_name(track_base)
        rid = run_id or self._create_run(f"register-{tag_vK}", {"job_type": "register"})
        manifest = {
            "hub_repo": hub_repo,
            "hub_tag": tag_vK,
            "hub_revision": revision,
            "hub_uri": hf_reference(hub_repo, "model", revision),
            "lineage": lineage.model_dump(mode="json"),
        }
        try:
            self.client.log_dict(rid, manifest, f"{MANIFEST_DIR}/lineage.json")
            self.client.log_text(rid, model_card_md, f"{MANIFEST_DIR}/MODEL_CARD.md")
            self._ensure_registered_model(name)
            mv = self.client.create_model_version(
                name,
                source=f"runs:/{rid}/{MANIFEST_DIR}",
                run_id=rid,
                tags={
                    "hub_repo": hub_repo,
                    "hub_tag": tag_vK,
                    "hub_revision": revision,
                    "config_hash": lineage.config_hash,
                },
            )
        except MlflowException as exc:
            raise _wrap("register_model_version", exc) from None
        if run_id is None:
            self.finish_run(rid)
        return str(mv.version)

    def _ensure_registered_model(self, name: str) -> None:
        try:
            self.client.create_registered_model(name)
        except MlflowException as exc:
            if "RESOURCE_ALREADY_EXISTS" not in str(getattr(exc, "error_code", "")):
                raise

    def set_alias(self, name: str, alias: str, version: str, *, caller: str) -> None:
        """Point ``alias`` at ``version``. Only ``cxv gate`` / ``cxv serve`` may call this."""
        check_caller(caller)
        check_alias(alias)
        try:
            self.client.set_registered_model_alias(name, alias, str(version))
        except MlflowException as exc:
            raise _wrap("set_alias", exc) from None

    # -- traces --------------------------------------------------------------------------

    def _trace(
        self,
        name: str,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        tags: Mapping[str, str],
    ) -> str:
        try:
            span = mlflow.start_span_no_context(
                name, inputs=dict(inputs), experiment_id=self.experiment_id()
            )
            span.set_outputs(dict(outputs))
            span.end()
            trace_id = str(span.trace_id)
            mlflow.flush_trace_async_logging()
            for k, v in tags.items():
                self.client.set_trace_tag(trace_id, k, v)
        except MlflowException as exc:
            raise _wrap("trace logging", exc) from None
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
        try:
            mlflow.log_feedback(
                trace_id=trace_id,
                name="uat_decision",
                value=decision,
                rationale=rationale,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.HUMAN, source_id=reviewer_id
                ),
            )
        except MlflowException as exc:
            raise _wrap("log_feedback", exc) from None
        return trace_id

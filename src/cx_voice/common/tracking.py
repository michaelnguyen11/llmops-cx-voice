"""Thin MLflow 3 client (ADR-009): runs, config/lineage logging, registry, aliases.

Weights never go to MLflow. A registered version is a lineage index: its source is a run
artifact folder (``manifest/lineage.json`` + ``MODEL_CARD.md``) and the Hub coordinates are
version tags (``hub_repo``, ``hub_revision``, ``hub_tag``).

Parent/child runs across containers: the host creates the parent (``start_cycle``) and, for a
containerised ``swift`` run with ``report_to mlflow``, pre-creates a child run
(``create_child_run``) and passes ``MLFLOW_RUN_ID=<child>`` (see ``child_env``); the HF
MLflow callback then logs into that run. Our own jobs read ``CXV_PARENT_RUN_ID`` instead.

Failure policy: ``check_server`` runs first (callers map ``TrackingServerError`` to exit 3);
later failures raise ``TrackingError``. Lineage is never skipped silently.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import yaml
from mlflow import MlflowClient
from mlflow.entities import RunStatus
from mlflow.entities.param import Param
from mlflow.exceptions import MlflowException

from cx_voice.common.config import config_hash
from cx_voice.common.env import Settings
from cx_voice.common.lineage import LineageRecord

PARENT_RUN_ENV = "CXV_PARENT_RUN_ID"
PARENT_TAG = "mlflow.parentRunId"
RUN_NAME_TAG = "mlflow.runName"
MANIFEST_DIR = "manifest"
# Which aliases each caller may set (ADR-009): gate only `candidate`, serve `uat`/`champion`.
CALLER_ALIASES: Mapping[str, frozenset[str]] = {
    "gate": frozenset({"candidate"}),
    "serve": frozenset({"uat", "champion"}),
}
ALIASES = frozenset().union(*CALLER_ALIASES.values())
_HUB_TAG = re.compile(r"^v\d+$")
_MAX_PARAM = 5000
_BATCH = 100


class TrackingError(RuntimeError):
    """Any tracking failure. Never contains credentials."""


class TrackingServerError(TrackingError):
    """Server unreachable or login rejected. CLI callers exit with code 3."""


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


def child_env(run_id: str, experiment_name: str = "cx-voice") -> dict[str, str]:
    """Env for a containerised ``swift`` run so its MLflow callback logs into ``run_id``."""
    return {"MLFLOW_RUN_ID": run_id, "MLFLOW_EXPERIMENT_NAME": experiment_name}


def _is_absent(exc: MlflowException) -> bool:
    """Model or alias not found (MLflow reports a missing alias as INVALID_PARAMETER_VALUE)."""
    if "RESOURCE_DOES_NOT_EXIST" in str(exc.error_code):
        return True
    return "alias" in str(exc).lower() and "not found" in str(exc).lower()


@contextmanager
def _guard(what: str) -> Iterator[None]:
    try:
        yield
    except TrackingError:
        raise
    except Exception as exc:
        raise TrackingError(f"MLflow {what} failed: {type(exc).__name__}: {exc}") from exc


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
        user, pw = settings.mlflow_tracking_username, settings.mlflow_tracking_password
        if user and pw:
            os.environ["MLFLOW_TRACKING_USERNAME"] = user.get_secret_value()
            os.environ["MLFLOW_TRACKING_PASSWORD"] = pw.get_secret_value()
        self.client = MlflowClient(
            tracking_uri=settings.mlflow_tracking_uri, registry_uri=settings.mlflow_tracking_uri
        )
        self._experiment_id: str | None = None

    def check_server(self, timeout_s: int = 10) -> None:
        """Preflight: raise ``TrackingServerError`` if unreachable or the login is rejected."""
        fast = {
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
            "MLFLOW_HTTP_REQUEST_TIMEOUT": str(timeout_s),
        }
        try:
            with _temp_env(fast):
                self.client.search_experiments(max_results=1)
        except Exception as exc:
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

    def create_child_run(self, name: str, parent_run_id: str | None = None) -> str:
        """Create a run, child of ``parent_run_id`` or ``$CXV_PARENT_RUN_ID`` if set."""
        parent = parent_run_id or os.environ.get(PARENT_RUN_ENV) or None
        tags = {RUN_NAME_TAG: name}
        with _guard("create_run"):
            if parent:
                self.client.get_run(parent)  # unknown parent raises
                tags[PARENT_TAG] = parent
            run = self.client.create_run(self.experiment_id(), tags=tags)
        return str(run.info.run_id)

    def start_cycle(self, name: str) -> str:
        """Parent run of a training cycle; pass its id to children."""
        with _guard("create_run"):
            run = self.client.create_run(
                self.experiment_id(), tags={RUN_NAME_TAG: name, "job_type": "cycle"}
            )
        return str(run.info.run_id)

    def log_config(self, run_id: str, config: Mapping[str, Any]) -> str:
        """Log the resolved config as params, ``resolved_config.yaml`` and tag ``config_hash``."""
        digest = config_hash(config)
        items = list(flatten_params(config).items())
        with _guard("config logging"):
            self.client.set_tag(run_id, "config_hash", digest)
            for i in range(0, len(items), _BATCH):
                self.client.log_batch(
                    run_id, params=[Param(k, v) for k, v in items[i : i + _BATCH]]
                )
            self.client.log_text(
                run_id, yaml.safe_dump(dict(config), sort_keys=True), "resolved.yaml"
            )
        return digest

    def log_lineage(self, run_id: str, lineage: LineageRecord) -> None:
        with _guard("lineage logging"):
            self.client.log_batch(
                run_id, params=[Param(k, v) for k, v in lineage.to_params().items()]
            )
            self.client.log_dict(run_id, lineage.model_dump(mode="json"), "lineage.json")
            self.client.log_text(run_id, lineage.to_markdown(), "lineage.md")

    def finish_run(self, run_id: str, ok: bool = True) -> None:
        status = RunStatus.FINISHED if ok else RunStatus.FAILED
        with _guard("finish_run"):
            self.client.set_terminated(run_id, RunStatus.to_string(status))

    @contextmanager
    def run(
        self,
        name: str,
        config: Mapping[str, Any],
        lineage: LineageRecord | None = None,
        *,
        parent_run_id: str | None = None,
    ) -> Iterator[str]:
        """Run context: logs config + lineage, marks FAILED if the body raises."""
        run_id = self.create_child_run(name, parent_run_id)
        try:
            self.log_config(run_id, config)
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
    ) -> str:
        """Register ``hub_repo@revision`` as a version of ``cx-voice-<base>``.

        Idempotent per Hub commit SHA: an existing version with that ``hub_revision`` is
        returned and nothing is created. Returns the version number as a string.
        """
        if not revision:
            raise ValueError("revision (the checkpoint commit sha) is required")
        if hub_tag is not None and not _HUB_TAG.fullmatch(hub_tag):
            raise ValueError(f"hub tag must look like 'v3', got '{hub_tag}'")
        name = model_name(base)
        existing = self._versions_with_tag(name, "hub_revision", revision)
        if existing:
            return str(min(existing))
        run_id = self.create_child_run(f"register-{revision[:8]}")
        manifest = {
            "hub_repo": hub_repo,
            "hub_revision": revision,
            "hub_tag": hub_tag,
            "lineage": lineage.model_dump(mode="json"),
        }
        tags = {"hub_repo": hub_repo, "hub_revision": revision, "config_hash": lineage.config_hash}
        if hub_tag:
            tags["hub_tag"] = hub_tag
        with _guard("register_version"):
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
        self.finish_run(run_id)
        return str(mv.version)

    def _versions_with_tag(self, name: str, key: str, value: str) -> list[int]:
        safe = value.replace("'", "''")
        with _guard(f"model version search ({key})"):
            found = self.client.search_model_versions(f"name='{name}' and tag.{key}='{safe}'")
        return [int(mv.version) for mv in found]

    def set_alias(self, base: str, alias: str, version: str, *, caller: str) -> None:
        """Only ``gate`` (``candidate``) and ``serve`` (``uat``, ``champion``) may call this."""
        check_alias_caller(alias, caller)
        with _guard("set_alias"):
            self.client.set_registered_model_alias(model_name(base), alias, str(version))

    def alias_exists(self, base: str, alias: str) -> bool:
        """False if the alias (or the model) is absent; ``TrackingServerError`` if unreachable."""
        try:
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
        with _guard("get_alias"):
            return str(self.client.get_model_version_by_alias(model_name(base), alias).version)

    def resolve_alias(self, base: str, alias: str) -> ResolvedVersion:
        """Alias to Hub coordinates (repo, revision, tag) from the version's tags."""
        name = model_name(base)
        with _guard(f"resolve_alias ({alias})"):
            mv = self.client.get_model_version_by_alias(name, alias)
        tags = mv.tags or {}
        if "hub_repo" not in tags or "hub_revision" not in tags:
            raise TrackingError(f"{name} version {mv.version} has no Hub coordinates")
        return ResolvedVersion(
            name, str(mv.version), tags["hub_repo"], tags["hub_revision"], tags.get("hub_tag")
        )

"""W&B wrapper: runs, reference artifacts to Hub revisions, and stage aliases.

No data or weights are uploaded; artifacts only hold ``hf://`` references. Respects
``WANDB_MODE`` (``offline`` / ``disabled``) so tests and dry runs need no network.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Literal

import wandb
from pydantic import BaseModel

from cx_voice.common.config import config_hash
from cx_voice.common.env import Settings
from cx_voice.common.hub import RepoType, hf_reference
from cx_voice.common.lineage import LineageRecord

ALIASES = ("approved", "candidate", "uat", "champion")
ArtifactType = Literal["dataset", "model"]


class TrackingError(RuntimeError):
    pass


def wandb_mode() -> str:
    return os.environ.get("WANDB_MODE", "online").lower()


def is_offline() -> bool:
    return wandb_mode() in ("offline", "disabled", "dryrun")


def check_alias(alias: str) -> str:
    if alias not in ALIASES:
        raise ValueError(f"unknown alias '{alias}': expected one of {', '.join(ALIASES)}")
    return alias


class Tracker:
    def __init__(self, settings: Settings, wandb_module: Any = wandb) -> None:
        self.settings = settings
        self.wandb = wandb_module

    def start_run(
        self,
        job_type: str,
        config: Mapping[str, BaseModel],
        lineage: LineageRecord | None = None,
    ) -> Any:
        """Start a run; logs each resolved config by name plus ``config_hash``."""
        logged: dict[str, Any] = {k: v.model_dump(mode="json") for k, v in config.items()}
        logged["config_hash"] = config_hash(*config.values())
        if lineage is not None:
            logged["lineage"] = lineage.model_dump(mode="json")
        if not is_offline():
            self.wandb.login(key=self.settings.wandb_api_key.get_secret_value())
        return self.wandb.init(
            project=self.settings.wandb_project,
            entity=self.settings.wandb_entity,
            job_type=job_type,
            config=logged,
            mode=wandb_mode(),
        )

    def log_reference_artifact(
        self,
        run: Any,
        name: str,
        artifact_type: ArtifactType,
        repo_id: str,
        repo_type: RepoType,
        revision: str,
        aliases: tuple[str, ...] = (),
    ) -> Any:
        """Log an artifact that only references a Hub revision (no upload)."""
        for alias in aliases:
            check_alias(alias)
        uri = hf_reference(repo_id, repo_type, revision)
        artifact = self.wandb.Artifact(
            name,
            type=artifact_type,
            metadata={"repo_id": repo_id, "repo_type": repo_type, "revision": revision},
        )
        artifact.add_reference(uri, name="hub", checksum=False)
        return run.log_artifact(artifact, aliases=list(aliases))

    def set_alias(self, artifact_name: str, version: str, alias: str) -> None:
        """Set or move an alias to ``name:version``. W&B keeps one holder per alias."""
        check_alias(alias)
        if is_offline():
            raise TrackingError("cannot move aliases while WANDB_MODE is offline/disabled")
        s = self.settings
        api = self.wandb.Api(overrides={"entity": s.wandb_entity, "project": s.wandb_project})
        artifact = api.artifact(f"{s.wandb_entity}/{s.wandb_project}/{artifact_name}:{version}")
        if alias not in artifact.aliases:
            artifact.aliases.append(alias)
            artifact.save()

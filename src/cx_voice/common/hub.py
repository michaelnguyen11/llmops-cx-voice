"""Thin wrapper over ``huggingface_hub.HfApi`` (spec section 4 naming).

Nothing here creates Hub resources on its own: ``ensure_repo`` must be called explicitly,
and only with user approval.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from huggingface_hub import HfApi

RepoType = Literal["dataset", "model"]

DATA_REPO_NAME = "cx-voice-data"
_VERSION_TAG = re.compile(r"^v\d+$")
_EVAL_TAG = re.compile(r"^eval-v\d+$")


def dataset_repo_id(org: str) -> str:
    return f"{org}/{DATA_REPO_NAME}"


def model_repo_id(org: str, base: str) -> str:
    return f"{org}/cx-voice-{base}"


def check_tag(tag: str) -> str:
    """Accept ``vN`` (dataset/model version) or ``eval-vE`` (eval set)."""
    if not (_VERSION_TAG.match(tag) or _EVAL_TAG.match(tag)):
        raise ValueError(f"invalid tag '{tag}': expected vN or eval-vE")
    return tag


def hf_reference(repo_id: str, repo_type: RepoType, revision: str) -> str:
    """``hf://`` URI pinned to a revision, for MLflow dataset sources and manifests."""
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"hf://{prefix}{repo_id}@{revision}"


class HubClient:
    def __init__(self, api: HfApi, org: str) -> None:
        self.api = api
        self.org = org

    @classmethod
    def from_token(cls, token: str, org: str) -> HubClient:
        return cls(HfApi(token=token), org)

    def dataset_repo(self) -> str:
        return dataset_repo_id(self.org)

    def model_repo(self, base: str) -> str:
        return model_repo_id(self.org, base)

    def ensure_repo(self, repo_id: str, repo_type: RepoType, *, private: bool = True) -> str:
        """Create the repo if missing. Never called automatically: needs user approval."""
        self.api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
        return repo_id

    def push_folder(
        self, repo_id: str, repo_type: RepoType, folder: Path, message: str, path_in_repo: str = ""
    ) -> str:
        """Upload a folder as one commit; returns the commit sha."""
        info = self.api.upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=str(folder),
            path_in_repo=path_in_repo or None,
            commit_message=message,
        )
        return str(info.oid)

    def create_tag(
        self, repo_id: str, repo_type: RepoType, tag: str, revision: str | None = None
    ) -> None:
        self.api.create_tag(repo_id, tag=check_tag(tag), revision=revision, repo_type=repo_type)

    def resolve_tag(self, repo_id: str, repo_type: RepoType, tag: str) -> str:
        """Tag (or any revision) to a commit sha."""
        info = self.api.repo_info(repo_id, revision=tag, repo_type=repo_type)
        if not info.sha:
            raise LookupError(f"{repo_id}@{tag} has no commit sha")
        return str(info.sha)

    def list_tags(self, repo_id: str, repo_type: RepoType) -> dict[str, str]:
        """Tag name to commit sha."""
        refs = self.api.list_repo_refs(repo_id, repo_type=repo_type)
        return {t.name: t.target_commit for t in refs.tags}

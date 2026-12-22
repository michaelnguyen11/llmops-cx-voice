"""Hugging Face Hub helpers (spec section 4 naming). The token is never printed or logged."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, snapshot_download

RepoType = Literal["dataset", "model"]
_TAG = re.compile(r"^(v\d+[a-z]?|v\d+[a-z]?-approved|eval-v\d+|eval-grounded-v\d+)$")


def check_tag(tag: str) -> str:
    """Accept ``vN`` (version), ``vN-approved`` (approval, spec 4), ``eval-vE`` (eval set) or
    ``eval-grounded-vE`` (grounded eval set, G.11)."""
    if not _TAG.fullmatch(tag):
        raise ValueError(
            f"invalid tag '{tag}': expected vN, vN-approved, eval-vE or eval-grounded-vE"
        )
    return tag


class HubClient:
    def __init__(self, token: str, api: HfApi | None = None) -> None:
        self._token = token
        self.api = api or HfApi(token=token)

    def __repr__(self) -> str:
        return "HubClient()"

    def ensure_repo(self, repo_id: str, repo_type: RepoType, *, private: bool = True) -> str:
        if not private:
            raise ValueError("Hub repos must be private")
        self.api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
        return repo_id

    def upload_folder(
        self,
        repo_id: str,
        repo_type: RepoType,
        folder: Path,
        message: str,
        path_in_repo: str | None = None,
        ignore_patterns: list[str] | None = None,
        allow_patterns: list[str] | None = None,
        parent_commit: str | None = None,
    ) -> str:
        """Upload ``folder`` as one commit under ``path_in_repo``; returns the commit sha."""
        info = self.api.upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=str(folder),
            path_in_repo=path_in_repo or None,
            commit_message=message,
            ignore_patterns=ignore_patterns,
            allow_patterns=allow_patterns,
            parent_commit=parent_commit,
        )
        return str(info.oid)

    def commit_files(
        self,
        repo_id: str,
        repo_type: RepoType,
        folder: Path,
        add: list[str],
        delete: list[str],
        message: str,
        parent_commit: str | None = None,
    ) -> str:
        """Add the ``add`` files of ``folder`` and delete the ``delete`` repo paths in ONE commit.

        ``HfApi.create_commit`` makes exactly one commit for all operations (huggingface_hub
        ``hf_api.py`` ``create_commit``); ``upload_folder`` may split a large folder into several
        commits (``_upload_pipeline.py``), so it cannot give a version a clean tree atomically.
        With ``parent_commit`` the commit fails when ``main`` has moved. Returns the commit sha.
        """
        ops: list[CommitOperationAdd | CommitOperationDelete] = [
            CommitOperationDelete(path_in_repo=p, is_folder=False) for p in delete
        ]
        ops += [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(folder / n)) for n in add]
        info = self.api.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            operations=ops,
            commit_message=message,
            parent_commit=parent_commit,
        )
        return str(info.oid)

    def list_files(self, repo_id: str, repo_type: RepoType, revision: str) -> list[str]:
        """Paths of all files of the repo at ``revision`` (sha, tag or branch)."""
        files = self.api.list_repo_files(repo_id, repo_type=repo_type, revision=revision)
        return [str(f) for f in files]

    def repo_exists(self, repo_id: str, repo_type: RepoType) -> bool:
        return bool(self.api.repo_exists(repo_id, repo_type=repo_type))

    def is_private(self, repo_id: str, repo_type: RepoType) -> bool:
        return bool(self.api.repo_info(repo_id, repo_type=repo_type).private)

    def commit_title(self, repo_id: str, repo_type: RepoType, revision: str) -> str:
        """Title (first message line) of the commit at ``revision``; ``""`` if it has none."""
        commits = self.api.list_repo_commits(repo_id, repo_type=repo_type, revision=revision)
        return str(commits[0].title) if commits else ""

    def list_tags(self, repo_id: str, repo_type: RepoType) -> list[str]:
        """Names of all tags of the repo."""
        refs = self.api.list_repo_refs(repo_id, repo_type=repo_type)
        return [t.name for t in refs.tags]

    def read_file(self, repo_id: str, repo_type: RepoType, path: str, revision: str) -> bytes:
        """Bytes of ``path`` at ``revision`` (tag, branch or sha), through the HF cache."""
        local = self.api.hf_hub_download(
            repo_id, path, repo_type=repo_type, revision=revision, token=self._token
        )
        return Path(local).read_bytes()

    def create_tag(
        self, repo_id: str, repo_type: RepoType, tag: str, revision: str | None = None
    ) -> None:
        self.api.create_tag(repo_id, tag=check_tag(tag), revision=revision, repo_type=repo_type)

    def resolve_revision(self, repo_id: str, repo_type: RepoType, revision: str) -> str:
        """Tag, branch or sha to a commit sha."""
        info = self.api.repo_info(repo_id, revision=revision, repo_type=repo_type)
        if not info.sha:
            raise LookupError(f"{repo_id}@{revision} has no commit sha")
        return str(info.sha)

    def download_snapshot(
        self,
        repo_id: str,
        repo_type: RepoType,
        revision: str,
        local_dir: Path,
        allow_patterns: list[str] | None = None,
    ) -> Path:
        """Download the repo at an exact revision into ``local_dir`` (ms-swift cannot pin)."""
        path = snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            local_dir=str(local_dir),
            allow_patterns=allow_patterns,
            token=self._token,
        )
        return Path(path)

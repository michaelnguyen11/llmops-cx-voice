"""Fake Hub for the ``cxv train`` tests: tags, files per revision, uploads recorded."""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

from cx_voice.common.hub import RepoType

DATA_SHA = "d" * 40
ADAPTER_SHA = "a" * 40
PUSH_SHA = "p" * 40


class FakeHub:
    def __init__(self, data_repo: str, model_repo: str) -> None:
        self.data_repo, self.model_repo = data_repo, model_repo
        self.tags: dict[str, str] = {"v1": DATA_SHA, "v1-approved": DATA_SHA}
        self.dataset_files: dict[str, str] = {
            "sft/train.jsonl": '{"messages": []}\n',
            "sft/dev.jsonl": '{"messages": []}\n',
            "opsd/voice.jsonl": '{"messages": []}\n',
            "opsd/base.jsonl": '{"messages": []}\n',
            "grounded/sft/train.jsonl": '{"messages": []}\n',
            "grounded/sft/dev.jsonl": "",
            "grounded/opsd/voice.jsonl": '{"messages": []}\n',
            "manifest.json": json.dumps({"files": {}}),
        }
        self.model_exists = True
        self.model_files: dict[str, str] = {"runs/sft-prev/adapter_model.safetensors": "w"}
        self.branches = {"main": ADAPTER_SHA}
        self.uploads: list[dict[str, object]] = []

    def list_tags(self, repo_id: str, repo_type: RepoType) -> list[str]:
        return list(self.tags)

    def resolve_revision(self, repo_id: str, repo_type: RepoType, revision: str) -> str:
        table = self.tags if repo_type == "dataset" else self.branches
        if revision not in table:
            raise LookupError(f"{repo_id}@{revision} not found")
        return table[revision]

    def repo_exists(self, repo_id: str, repo_type: RepoType) -> bool:
        return repo_type == "dataset" or self.model_exists

    def read_file(self, repo_id: str, repo_type: RepoType, path: str, revision: str) -> bytes:
        return self.dataset_files[path].encode()

    def download_snapshot(
        self,
        repo_id: str,
        repo_type: RepoType,
        revision: str,
        local_dir: Path,
        allow_patterns: list[str] | None = None,
    ) -> Path:
        files = self.dataset_files if repo_type == "dataset" else self.model_files
        for rel, text in files.items():
            if allow_patterns and not any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                continue
            dst = local_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text)
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir

    def upload_folder(
        self,
        repo_id: str,
        repo_type: RepoType,
        folder: Path,
        message: str,
        path_in_repo: str | None = None,
    ) -> str:
        files = {
            str(p.relative_to(folder)): p.read_text() for p in folder.rglob("*") if p.is_file()
        }
        self.uploads.append(
            {"repo": repo_id, "path": path_in_repo, "message": message, "files": files}
        )
        return PUSH_SHA

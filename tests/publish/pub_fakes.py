"""Fakes for the `cxv publish` tests: tracker, Hub and queue, all in memory."""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cx_voice.common.tracking import (
    PromotionRefused,
    TrackingServerError,
    VersionInfo,
)
from cx_voice.ops.queue import DONE, FAILED, Job

SECRET = "hf_secret_token_value"
ADAPTER_SHA = "a" * 40
DATA_SHA = "d" * 40
MAIN_SHA = "m" * 40
NEW_SHA = "n" * 40
MODEL_REPO = "acme/cx-voice-qwen35-4b"
DATA_REPO = "acme/cx-voice-data"
RUN = "sft-20261201-aaaaaa"
LINEAGE = {
    "dataset_repo": DATA_REPO,
    "dataset_revision": DATA_SHA,
    "dataset_approved": True,
    "base_model": "Qwen/Qwen3.5-4B",
    "base_revision": "b" * 40,
}
RESOLVED = "model: Qwen/Qwen3.5-4B\nmodel_revision: " + "b" * 40 + "\nuse_hf: true\n"


class FakeTracker:
    def __init__(self) -> None:
        self.server_ok = True
        self.aliases: dict[str, str] = {"candidate": "7"}
        self.refuse: str | None = None
        self.versions: dict[str, VersionInfo] = {
            "7": VersionInfo(
                "cx-voice-qwen35-4b",
                "7",
                {
                    "hub_repo": MODEL_REPO,
                    "hub_revision": ADAPTER_SHA,
                    "config_hash": "cfg123",
                    "cxv.train.run_id": RUN,
                    "cxv.adapter_path": f"runs/{RUN}",
                    "cxv.filter_version": "of-7",
                    "cxv.gate.run_id": "gate-run",
                },
                "reg-run",
            )
        }
        self.run_tags: dict[str, dict[str, str]] = {
            "reg-run": {"cxv.train.run_id": RUN, "cxv.dataset_approved": "true"},
            "build-run": {"approved": "true", "dataset_version": "v1"},
        }
        self.build_runs: dict[str, str] = {"v1": "build-run"}
        self.runs: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.alias_sets: list[tuple[str, ...]] = []
        self.fail_set_tags: Exception | None = None

    def check_server(self, timeout_s: int = 10) -> None:
        if not self.server_ok:
            raise TrackingServerError("tracking server not usable")

    def get_alias(self, base: str, alias: str) -> str | None:
        return self.aliases.get(alias)

    def check_promotable(self, base: str, version: str, alias: str) -> None:
        self.calls.append(("check_promotable", (version, alias)))
        if self.refuse:
            raise PromotionRefused(self.refuse)

    def get_version(self, base: str, version: str) -> VersionInfo:
        return self.versions[version]

    def find_versions_by_tag(self, base: str, key: str, value: str) -> list[int]:
        return [int(v) for v, i in self.versions.items() if i.tags.get(key) == value]

    def set_version_tags(self, base: str, version: str, tags: Mapping[str, str]) -> None:
        if self.fail_set_tags:
            raise self.fail_set_tags
        self.calls.append(("set_version_tags", (version, dict(tags))))
        old = self.versions[version]
        self.versions[version] = VersionInfo(
            old.model_name, version, {**old.tags, **tags}, old.run_id
        )

    def get_run_tags(self, run_id: str) -> dict[str, str]:
        return dict(self.run_tags.get(run_id, {}))

    def find_run_by_tag(self, key: str, value: str) -> str | None:
        return self.build_runs.get(value) if key == "dataset_version" else None

    def experiment_id(self) -> str:
        return "1"

    def create_child_run(
        self, name: str, parent_run_id: str | None = None, tags: Mapping[str, str] | None = None
    ) -> str:
        run_id = f"run{len(self.runs) + 1}"
        self.runs[run_id] = {
            "name": name,
            "tags": dict(tags or {}),
            "params": {},
            "texts": {},
            "dicts": {},
            "status": "RUNNING",
        }
        return run_id

    def set_tags(self, run_id: str, tags: Mapping[str, str]) -> None:
        self.runs[run_id]["tags"].update(tags)

    def log_params(self, run_id: str, params: Mapping[str, str]) -> None:
        self.runs[run_id]["params"].update(params)

    def log_text(self, run_id: str, text: str, artifact_file: str) -> None:
        self.runs[run_id]["texts"][artifact_file] = text

    def log_dict(self, run_id: str, data: Mapping[str, Any], artifact_file: str) -> None:
        self.runs[run_id]["dicts"][artifact_file] = dict(data)

    def finish_run_if_running(self, run_id: str) -> bool:
        return self._end(run_id, "FINISHED")

    def fail_run_if_running(self, run_id: str) -> bool:
        return self._end(run_id, "FAILED")

    def _end(self, run_id: str, status: str) -> bool:
        if self.runs[run_id]["status"] != "RUNNING":
            return False
        self.runs[run_id]["status"] = status
        return True


class FakeHub:
    """Model repo ``MODEL_REPO`` (main at ``MAIN_SHA``) and dataset repo ``DATA_REPO``."""

    def __init__(self) -> None:
        self.model_exists = True
        self.model_files: dict[str, str] = {
            f"runs/{RUN}/adapter_model.safetensors": "weights",
            f"runs/{RUN}/adapter_config.json": "{}",
            f"runs/{RUN}/args.json": "{}",
            f"runs/{RUN}/lineage.json": json.dumps(LINEAGE),
            f"runs/{RUN}/resolved.yaml": RESOLVED,
            f"runs/{RUN}/README.md": "train readme",
            f"runs/{RUN}/tokenizer.json": "{}",
        }
        self.model_tags: dict[str, str] = {}
        self.dataset_tags: dict[str, str] = {"v1": DATA_SHA, "v1-approved": DATA_SHA}
        self.manifest: dict[str, Any] = {
            "licenses": {"written": ["unknown"], "jira": ["MIT"]},
            "build": {"mlflow_run_id": "build-run"},
        }
        self.manifest_error: Exception | None = None
        self.private = True
        self.titles: dict[str, str] = {}
        self.fail_after_commit: Exception | None = None
        self.commits: list[dict[str, Any]] = []
        self.created_tags: list[tuple[str, str | None]] = []
        self.downloads: list[tuple[str, list[str] | None]] = []
        self.main = MAIN_SHA
        self.fail_commit: Exception | None = None

    def repo_exists(self, repo_id: str, repo_type: str) -> bool:
        return self.model_exists if repo_type == "model" else True

    def is_private(self, repo_id: str, repo_type: str) -> bool:
        return self.private

    def commit_title(self, repo_id: str, repo_type: str, revision: str) -> str:
        return self.titles.get(revision, "")

    def list_tags(self, repo_id: str, repo_type: str) -> list[str]:
        return list(self.model_tags if repo_type == "model" else self.dataset_tags)

    def list_files(self, repo_id: str, repo_type: str, revision: str) -> list[str]:
        return sorted(self.model_files)

    def resolve_revision(self, repo_id: str, repo_type: str, revision: str) -> str:
        tags = self.model_tags if repo_type == "model" else self.dataset_tags
        if revision == "main":
            return self.main
        return tags.get(revision, revision)

    def read_file(self, repo_id: str, repo_type: str, path: str, revision: str) -> bytes:
        if repo_type == "dataset":
            if path == "manifest.json":
                if self.manifest_error:
                    raise self.manifest_error
                return json.dumps(self.manifest).encode()
            raise FileNotFoundError(path)
        return self.model_files[path].encode()

    def download_snapshot(
        self,
        repo_id: str,
        repo_type: str,
        revision: str,
        local_dir: Path,
        allow_patterns: list[str] | None = None,
    ) -> Path:
        self.downloads.append((revision, allow_patterns))
        for name, text in self.model_files.items():
            if any(fnmatch.fnmatch(name, p) for p in allow_patterns or ["*"]):
                dst = local_dir / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(text)
        return local_dir

    def commit_files(
        self,
        repo_id: str,
        repo_type: str,
        folder: Path,
        add: list[str],
        delete: list[str],
        message: str,
        parent_commit: str | None = None,
    ) -> str:
        if self.fail_commit:
            raise self.fail_commit
        self.commits.append(
            {
                "add": list(add),
                "delete": list(delete),
                "message": message,
                "parent": parent_commit,
                "contents": {n: (folder / n).read_text() for n in add},
            }
        )
        for d in delete:
            self.model_files.pop(d, None)
        for n in add:
            self.model_files[n] = (folder / n).read_text()
        self.main = NEW_SHA
        self.titles[NEW_SHA] = message
        if self.fail_after_commit:  # the commit landed but the response was lost
            raise self.fail_after_commit
        return NEW_SHA

    def create_tag(
        self, repo_id: str, repo_type: str, tag: str, revision: str | None = None
    ) -> None:
        self.created_tags.append((tag, revision))
        self.model_tags[tag] = revision or self.main


class FakeQueue:
    """Records submissions. ``auto`` finishes a job at submit time and writes ``merged/`` like
    ``swift export`` would (to the host path behind the container path)."""

    def __init__(self, cache_container: Path) -> None:
        self.root = cache_container
        self.jobs: dict[str, Job] = {}
        self.submitted: list[tuple[list[str], str | None, dict[str, str]]] = []
        self.auto = True
        self.final = DONE
        self.write_merged = True

    def host_of(self, container_path: str) -> Path:
        return self.root / container_path.removeprefix("/cx-cache/")

    def submit(
        self,
        command: list[str],
        image: str | None = None,
        env: Mapping[str, str] | None = None,
        max_seconds: float | None = None,
    ) -> Job:
        job = Job(job_id=f"job{len(self.jobs) + 1}", command=command, image=image)
        self.submitted.append((list(command), image, dict(env or {})))
        self.jobs[job.job_id] = job
        if self.auto:
            self.finish(job.job_id)
        return job

    def finish(self, job_id: str) -> None:
        job = self.jobs[job_id]
        job.status = self.final
        job.note = "boom" if self.final == FAILED else ""
        out = self.host_of(job.command[job.command.index("--output_dir") + 1])
        if self.final == DONE and self.write_merged:
            assert not out.exists(), "exist_ok is False: the merged dir must not pre-exist"
            out.mkdir(parents=True)
            (out / "config.json").write_text("{}")
            (out / "model-00001.safetensors").write_text("merged")
            (out / "args.json").write_text("{}")

    def status(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def cancel(self, job_id: str) -> Job:
        return self.jobs[job_id]

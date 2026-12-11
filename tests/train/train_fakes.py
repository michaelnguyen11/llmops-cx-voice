"""Fake Hub for the ``cxv train`` tests: tags, files per revision, uploads recorded."""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

from cx_voice.common.hub import RepoType
from cx_voice.ops.queue import DONE, Job
from cx_voice.train.run import RunDeps

REPO = Path(__file__).resolve().parents[2]
SECRET = "hf_secret_token_value"

DATA_SHA = "d" * 40
ADAPTER_SHA = "a" * 40
PUSH_SHA = "p" * 40


class FakeHub:
    def __init__(self, data_repo: str, model_repo: str) -> None:
        self.data_repo, self.model_repo = data_repo, model_repo
        self.tags: dict[str, str] = {"v1": DATA_SHA, "v1-approved": DATA_SHA}
        self.dataset_files: dict[str, str] = {
            "sft/train.jsonl": '{"messages": []}\n',
            "sft/test.jsonl": '{"messages": []}\n',
            "opsd/voice.jsonl": '{"messages": []}\n',
            "opsd/base.jsonl": '{"messages": []}\n',
            "grounded/sft/train.jsonl": '{"messages": []}\n',
            "grounded/sft/test.jsonl": "",
            "grounded/opsd/voice.jsonl": '{"messages": []}\n',
            "manifest.json": json.dumps({"files": {}}),
        }
        self.model_exists = True
        self.model_files: dict[str, str] = {
            "runs/sft-prev/adapter_model.safetensors": "w",
            "runs/sft-prev/lineage.json": json.dumps(
                {"experiment_only": False, "dataset_approved": True}
            ),
        }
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
        files = self.dataset_files if repo_type == "dataset" else self.model_files
        return files[path].encode()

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


def complete_job(
    deps: RunDeps, run_dir: Path, job_id: str, status: str = DONE, *, write_output: bool = True
) -> Job:
    """Mark the queued job finished and, for ``done``, leave what ms-swift would leave."""
    job = deps.queue.status(job_id)
    job.status, job.submitted_at, job.started_at, job.finished_at = status, 90.0, 100.0, 160.0
    job.peak_used_gb, job.min_available_gb = 50.0, 20.0
    deps.queue._save(job)
    if status == DONE and write_output:
        out = run_dir / "output"
        ckpt = out / "checkpoint-20"
        (ckpt / "global_step20").mkdir(parents=True)
        for name in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state_0.pth",
            "args.json",
            "training_args.bin",
            "global_step20/zero.pt",
        ):
            (ckpt / name).write_text(name)
        # what PEFT writes inside the swift container: the local HF cache path as the base model
        cache = "/hf-cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e8"
        (ckpt / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": cache}))
        (ckpt / "README.md").write_text(f"---\nbase_model: {cache}\nlibrary_name: peft\n---\n")
        history = [
            {"loss": 2.0, "step": 5},
            {"eval_loss": 1.7, "step": 10},
            {"loss": 1.5, "step": 20},
            {"eval_loss": 1.4, "step": 20},
        ]
        rec = {
            "last_model_checkpoint": str(ckpt),
            "best_model_checkpoint": None,
            "best_metric": None,
            "global_step": 20,
            "log_history": history,
            "memory": {"device:0": "12.30GiB"},
        }
        (out / "logging.jsonl").write_text(
            json.dumps({"loss": 2.0}) + "\n" + json.dumps(rec) + "\n"
        )
    return job

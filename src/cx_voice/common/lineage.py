"""Lineage record written to every model card, MLflow run and registry version (NFR-1, NFR-2)."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from cx_voice.common.config import config_hash

DIGEST_VAR = "CXV_CONTAINER_DIGEST"
UNKNOWN = "unknown"


class DirtyTreeError(RuntimeError):
    """Release runs need a clean, known git tree."""


class LineageRecord(BaseModel):
    dataset_repo: str
    dataset_revision: str
    base_model: str
    base_revision: str
    config_hash: str
    container_digest: str = UNKNOWN
    seed: int
    git_commit: str = UNKNOWN
    git_dirty: bool = True
    parent_run_ids: list[str] = Field(default_factory=list)
    gate_report_id: str | None = None

    def to_markdown(self) -> str:
        parents = ", ".join(self.parent_run_ids) or "none"
        commit = f"`{self.git_commit}`" + (" (dirty)" if self.git_dirty else "")
        rows = [
            ("Dataset", f"`{self.dataset_repo}` @ `{self.dataset_revision}`"),
            ("Base model", f"`{self.base_model}` @ `{self.base_revision}`"),
            ("Config hash", f"`{self.config_hash}`"),
            ("Container digest", f"`{self.container_digest}`"),
            ("Seed", str(self.seed)),
            ("Git commit", commit),
            ("Parent runs", parents),
            ("Gate report", self.gate_report_id or "none"),
        ]
        lines = ["## Lineage", "", "| Field | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in rows]
        return "\n".join(lines) + "\n"


def _git(args: list[str], cwd: Path | None) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def git_state(cwd: Path | None = None) -> tuple[str, bool]:
    """(commit, dirty). Unknown state is reported as dirty so release runs fail closed.

    Untracked files count as dirty: they are source that the commit does not describe.
    Inside a GPU container git may be unusable (worktree ``.git`` outside the mount, or
    "dubious ownership"), so the host launcher passes ``CXV_GIT_COMMIT`` and
    ``CXV_GIT_DIRTY`` (``0``/``1``); when both are set they win.
    """
    env_commit = os.environ.get("CXV_GIT_COMMIT", "")
    env_dirty = os.environ.get("CXV_GIT_DIRTY", "")
    if env_commit and env_dirty in ("0", "1"):
        return env_commit, env_dirty == "1"
    commit = _git(["rev-parse", "HEAD"], cwd)
    status = _git(["status", "--porcelain"], cwd)
    if not commit or status is None:
        return UNKNOWN, True
    return commit, bool(status)


def collect_lineage(
    *,
    dataset_repo: str,
    dataset_revision: str,
    base_model: str,
    base_revision: str,
    configs: Sequence[BaseModel],
    seed: int,
    parent_run_ids: Sequence[str] = (),
    gate_report_id: str | None = None,
    cwd: Path | None = None,
) -> LineageRecord:
    commit, dirty = git_state(cwd)
    return LineageRecord(
        dataset_repo=dataset_repo,
        dataset_revision=dataset_revision,
        base_model=base_model,
        base_revision=base_revision,
        config_hash=config_hash(*configs),
        container_digest=os.environ.get(DIGEST_VAR) or UNKNOWN,
        seed=seed,
        git_commit=commit,
        git_dirty=dirty,
        parent_run_ids=list(parent_run_ids),
        gate_report_id=gate_report_id,
    )


def require_clean_tree(record: LineageRecord | None = None, cwd: Path | None = None) -> None:
    """Raise for release runs on a dirty (or unknown) git tree. Checks live state if no record."""
    dirty = record.git_dirty if record else git_state(cwd)[1]
    if dirty:
        raise DirtyTreeError("release runs need a clean git tree: commit or stash changes")

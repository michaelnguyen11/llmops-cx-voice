import subprocess
from pathlib import Path

import pytest

from cx_voice.common.config import LoraConfig, config_hash
from cx_voice.common.lineage import (
    DirtyTreeError,
    LineageRecord,
    collect_lineage,
    git_state,
    require_clean_tree,
)


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def collect(repo: Path, **kw: object) -> LineageRecord:
    return collect_lineage(
        dataset_repo="acme/cx-voice-data",
        dataset_revision="v1",
        base_model="google/gemma",
        base_revision="rev",
        configs=[LoraConfig()],
        seed=42,
        cwd=repo,
        **kw,  # type: ignore[arg-type]
    )


def test_collect_clean(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CXV_CONTAINER_DIGEST", "sha256:abc")
    rec = collect(repo, parent_run_ids=["r1"], gate_report_id="g1")
    assert rec.git_dirty is False
    assert len(rec.git_commit) == 40
    assert rec.container_digest == "sha256:abc"
    assert rec.config_hash == config_hash(LoraConfig())
    assert rec.parent_run_ids == ["r1"]
    require_clean_tree(rec)
    require_clean_tree(cwd=repo)


def test_digest_defaults_unknown(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CXV_CONTAINER_DIGEST", raising=False)
    assert collect(repo).container_digest == "unknown"


def test_dirty_tree_rejected(repo: Path) -> None:
    (repo / "a.txt").write_text("changed")
    assert collect(repo).git_dirty is True
    with pytest.raises(DirtyTreeError):
        require_clean_tree(collect(repo))
    with pytest.raises(DirtyTreeError):
        require_clean_tree(cwd=repo)


def test_untracked_counts_as_dirty(repo: Path) -> None:
    (repo / "new.py").write_text("x")
    assert git_state(repo)[1] is True


def test_not_a_repo_fails_closed(tmp_path: Path) -> None:
    assert git_state(tmp_path) == ("unknown", True)


def test_to_markdown() -> None:
    rec = LineageRecord(
        dataset_repo="acme/cx-voice-data",
        dataset_revision="v1",
        base_model="google/gemma",
        base_revision="rev",
        config_hash="abc123",
        seed=7,
        git_commit="deadbeef",
        git_dirty=False,
        parent_run_ids=["r1", "r2"],
    )
    md = rec.to_markdown()
    assert "acme/cx-voice-data" in md and "abc123" in md and "r1, r2" in md
    assert "(dirty)" not in md
    assert "| Gate report | none |" in md


def test_git_state_prefers_launcher_env(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setenv("CXV_GIT_COMMIT", "abc123")
    monkeypatch.setenv("CXV_GIT_DIRTY", "0")
    assert git_state() == ("abc123", False)
    monkeypatch.setenv("CXV_GIT_DIRTY", "maybe")  # invalid: fall back to git
    assert git_state()[0] != "abc123"

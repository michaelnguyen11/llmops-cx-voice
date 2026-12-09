"""Publish, eval-vE frozen rule, dataset card, approve and CLI glue (task 1.7). No network.

The Hub is an in-memory fake with the HubClient methods the publisher uses; MLflow is a real
tracker on a temporary sqlite file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from build_helpers import StubJudge, build_result, make_cfg, patch_loaders, write_config
from typer.testing import CliRunner

from cx_voice import cli
from cx_voice.common.env import Settings
from cx_voice.common.tracking import Tracker
from cx_voice.data import cli_ops
from cx_voice.data import publish as pub
from cx_voice.data.build import BuildResult
from cx_voice.data.publish import EvalFrozenError, PublishRefused

GIT = ("a" * 40, False)
REPO = "acme/cx-voice-data"


class FakeHub:
    """In-memory stand-in for ``HubClient`` (repo ``acme/cx-voice-data``)."""

    def __init__(self, *, exists: bool = True) -> None:
        self.exists = exists
        self.tags: dict[str, str] = {}
        self.files: dict[tuple[str, str], bytes] = {}  # (revision, path) -> bytes
        self.uploads: list[dict[str, Any]] = []
        self._n = 0

    def repo_exists(self, repo_id: str, repo_type: str) -> bool:
        return self.exists

    def list_tags(self, repo_id: str, repo_type: str) -> list[str]:
        return list(self.tags)

    def read_file(self, repo_id: str, repo_type: str, path: str, revision: str) -> bytes:
        return self.files[(self.tags.get(revision, revision), path)]

    def upload_folder(
        self,
        repo_id: str,
        repo_type: str,
        folder: Path,
        message: str,
        path_in_repo: str | None = None,
        ignore_patterns: list[str] | None = None,
    ) -> str:
        self._n += 1
        sha = f"{self._n:040x}"
        skip = set(ignore_patterns or [])
        pushed = {
            p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob("*")
            if p.is_file() and p.relative_to(folder).as_posix() not in skip
        }
        self.files.update({(sha, k): v for k, v in pushed.items()})
        self.uploads.append({"sha": sha, "files": sorted(pushed), "ignore": ignore_patterns})
        return sha

    def create_tag(
        self, repo_id: str, repo_type: str, tag: str, revision: str | None = None
    ) -> None:
        assert revision is not None
        self.tags[tag] = revision

    def resolve_revision(self, repo_id: str, repo_type: str, revision: str) -> str:
        return self.tags[revision]


def seed_eval(hub: FakeHub, content: bytes, rev: str = "f" * 40) -> None:
    hub.tags["eval-v1"] = rev
    hub.files[(rev, "eval/eval-v1.jsonl")] = content


@pytest.fixture(autouse=True)
def _fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


@pytest.fixture
def built(tmp_path: Path) -> BuildResult:
    return build_result(tmp_path / "out", StubJudge())


@pytest.fixture
def unscored(tmp_path: Path) -> BuildResult:
    return build_result(tmp_path / "out_unscored", None)


def run_publish(
    hub: FakeHub, tracker: Tracker, res: BuildResult, version: str | None = None
) -> pub.Published:
    return pub.publish(hub, tracker, make_cfg(), res, git=GIT, version=version)  # type: ignore[arg-type]


# --- publish ---------------------------------------------------------------------------------


def test_publish_tags_and_logs_lineage(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, built)
    assert done.version == "v1" and done.eval_state == "new" and done.scored
    assert hub.tags == {"v1": done.revision, "eval-v1": done.revision}
    assert "README.md" in hub.uploads[0]["files"] and "manifest.json" in hub.uploads[0]["files"]
    run = tracker.client.get_run(done.run_id)
    assert run.info.status == "FINISHED"
    p, t = run.data.params, run.data.tags
    assert p["hf_id"] == REPO and p["hf_revision"] == done.revision and p["git_commit"] == GIT[0]
    assert p["student_system_sha256"] == built.manifest["student_system_sha256"]
    assert p["lineage.dataset_revision"] == done.revision
    assert t["scored"] == "true" and t["dataset_version"] == "v1" and "approved" not in t
    assert run.data.metrics["stage.load.out"] > 0
    inputs = run.inputs.dataset_inputs
    assert [d.dataset.name for d in inputs] == [f"{REPO}:v1"]
    names = {a.path for a in tracker.client.list_artifacts(done.run_id)}
    assert {"README.md", "manifest.json", "lineage.json"} <= names


def test_next_version_and_taken_version(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    hub.tags = {"v1": "1" * 40, "v3": "3" * 40, "v1-approved": "1" * 40, "eval-v7": "7" * 40}
    assert pub.next_version(list(hub.tags)) == "v4"
    with pytest.raises(PublishRefused, match="not a free"):
        run_publish(hub, tracker, built, "v3")


def test_missing_repo_is_refused_not_created(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub(exists=False)
    with pytest.raises(PublishRefused, match="does not exist"):
        run_publish(hub, tracker, built)
    assert hub.uploads == []


def test_eval_frozen_refuses_different_file_before_any_push(
    tracker: Tracker, built: BuildResult
) -> None:
    hub = FakeHub()
    seed_eval(hub, b'{"different": true}\n')
    with pytest.raises(EvalFrozenError, match="eval-v1 is frozen"):
        run_publish(hub, tracker, built)
    assert hub.uploads == [] and set(hub.tags) == {"eval-v1"}
    assert tracker.find_run_by_tag("dataset_version", "v1") is None  # no run was opened


def test_eval_identical_is_not_pushed_again(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    seed_eval(hub, (built.out_dir / "eval" / "eval-v1.jsonl").read_bytes())
    done = run_publish(hub, tracker, built)
    assert done.eval_state == "identical"
    assert hub.uploads[0]["ignore"] == ["eval/eval-v1.jsonl"]
    assert "eval/eval-v1.jsonl" not in hub.uploads[0]["files"]
    assert hub.tags["eval-v1"] == "f" * 40  # the frozen tag was not moved
    assert hub.tags["v1"] == done.revision


def test_failed_push_marks_run_failed(
    tracker: Tracker, built: BuildResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub()

    def boom(*a: Any, **k: Any) -> str:
        raise OSError("hub down")

    monkeypatch.setattr(hub, "upload_folder", boom)
    with pytest.raises(OSError):
        run_publish(hub, tracker, built)
    run_id = tracker.client.search_runs([tracker.experiment_id()])[0].info.run_id
    assert tracker.client.get_run(run_id).info.status == "FAILED"


# --- card ------------------------------------------------------------------------------------


def test_card_contents(tracker: Tracker, built: BuildResult, unscored: BuildResult) -> None:
    card = pub.render_card(make_cfg(), built, "v1", git_commit=GIT[0], git_dirty=True)
    sha = built.manifest["student_system_sha256"]
    for needle in (
        "CX Voice data v1",
        "`abcd`".replace("`", ""),
        "MIT",
        "CC-BY-NC-SA-4.0",
        "CDLA-Sharing-1.0",
        "Presidio",
        "Ozzy",
        "tool responses are trained on",
        "claude-test",
        sha,
        "(dirty tree)",
        "Internal use only",
        GIT[0],
    ):
        assert needle in card, needle
    assert "UNSCORED" not in card and "scored=true" in card
    raw = pub.render_card(make_cfg(), unscored, "v1", git_commit=GIT[0], git_dirty=False)
    assert "UNSCORED" in raw and "scored=false" in raw and "--allow-unscored" in raw
    assert "claude-test" not in raw


def test_card_is_pushed_with_the_dataset(tracker: Tracker, unscored: BuildResult) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, unscored)
    pushed = hub.files[(done.revision, "README.md")].decode()
    assert "scored=false" in pushed
    tags = tracker.get_run_tags(done.run_id)
    assert tags["scored"] == "false" and tags["score_model"] == "none"


# --- approve ---------------------------------------------------------------------------------


def test_approve_tags_hub_and_mlflow(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, built)
    out = pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]
    assert out.scored and not out.already and out.run_id == done.run_id
    assert hub.tags["v1-approved"] == done.revision
    tags = tracker.get_run_tags(done.run_id)
    assert tags["approved"] == "true" and "approved_unscored" not in tags
    assert pub.approve(hub, tracker, REPO, "v1").already  # type: ignore[arg-type]


def test_approve_refuses_unscored_without_flag(tracker: Tracker, unscored: BuildResult) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, unscored)
    with pytest.raises(PublishRefused, match="--allow-unscored"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]
    assert "v1-approved" not in hub.tags and "approved" not in tracker.get_run_tags(done.run_id)
    out = pub.approve(hub, tracker, REPO, "v1", allow_unscored=True)  # type: ignore[arg-type]
    assert not out.scored and "v1-approved" in hub.tags
    tags = tracker.get_run_tags(done.run_id)
    assert tags["approved"] == "true" and tags["approved_unscored"] == "true"


def test_approve_unscored_manifest_wins_over_a_scored_mlflow_tag(
    tracker: Tracker, unscored: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, unscored)
    tracker.set_tags(done.run_id, {"scored": "true"})  # tag tampered; the Hub manifest disagrees
    with pytest.raises(PublishRefused, match="scores"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]


def test_approve_refusals(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    with pytest.raises(PublishRefused, match="no tag v1"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]
    with pytest.raises(PublishRefused, match="expected vN"):
        pub.approve(hub, tracker, REPO, "v1-approved")  # type: ignore[arg-type]
    hub.tags["v2"] = "2" * 40  # on the Hub but never built here
    with pytest.raises(PublishRefused, match="no MLflow build run"):
        pub.approve(hub, tracker, REPO, "v2")  # type: ignore[arg-type]


# --- CLI glue --------------------------------------------------------------------------------


def logs() -> tuple[list[str], Any]:
    seen: list[str] = []
    return seen, seen.append


def test_limit_requires_no_publish(settings: Settings, tmp_path: Path) -> None:
    opts = cli_ops.BuildOptions(write_config(tmp_path), limit=5)
    code, out = cli_ops.run_build(settings, opts, logs()[1])
    assert code == 3 and "--no-publish" in out["error"]


def test_no_score_local_run_warns_and_never_touches_hub(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    seen, log = logs()
    hub = FakeHub()
    opts = cli_ops.BuildOptions(write_config(tmp_path), no_score=True, no_publish=True, limit=3)
    code, out = cli_ops.run_build(settings, opts, log, hub=hub, analyzer=lambda t: [])  # type: ignore[arg-type]
    assert code == 0 and out["status"] == "built_local" and out["scored"] is False
    assert any("WITHOUT quality scores" in m for m in seen)
    assert hub.uploads == [] and hub.tags == {}
    assert (Path(out["out_dir"]) / "manifest.json").is_file()
    assert out["out_dir"].endswith("-e1-unscored")


def test_missing_api_key_refuses_and_names_no_score(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    opts = cli_ops.BuildOptions(write_config(tmp_path), no_publish=True)
    code, out = cli_ops.run_build(settings, opts, logs()[1])
    assert code == 3 and "--no-score" in out["error"] and "ANTHROPIC_API_KEY" in out["error"]


def test_publish_through_cli_ops(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    monkeypatch.setattr(cli_ops, "git_state", lambda _repo: GIT)
    hub = FakeHub()
    cfg_path = write_config(tmp_path)
    opts = cli_ops.BuildOptions(cfg_path, no_score=True)
    code, out = cli_ops.run_build(
        settings,
        opts,
        logs()[1],
        hub=hub,
        tracker=tracker,
        analyzer=lambda t: [],  # type: ignore[arg-type]
    )
    assert code == 0 and out["status"] == "published" and out["version"] == "v1"
    assert out["scored"] is False
    code, out = cli_ops.run_approve(
        settings, "v1", False, hub=hub, tracker=tracker, config=cfg_path
    )  # type: ignore[arg-type]
    assert code == 3 and "--allow-unscored" in out["error"]
    code, out = cli_ops.run_approve(settings, "v1", True, hub=hub, tracker=tracker, config=cfg_path)  # type: ignore[arg-type]
    assert code == 0 and out["hub_tag"] == "v1-approved"
    assert hub.tags["v1-approved"] == hub.tags["v1"]


def test_eval_frozen_is_exit_3_in_cli_ops(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    hub = FakeHub()
    seed_eval(hub, b"other\n")
    opts = cli_ops.BuildOptions(write_config(tmp_path), no_score=True)
    code, out = cli_ops.run_build(
        settings,
        opts,
        logs()[1],
        hub=hub,
        tracker=tracker,
        analyzer=lambda t: [],  # type: ignore[arg-type]
    )
    assert code == 3 and "frozen" in out["error"] and hub.uploads == []


def test_typer_command_prints_json_and_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: Settings
) -> None:
    monkeypatch.setattr(cli, "_settings", lambda: settings)
    res = CliRunner().invoke(
        cli.app, ["data", "build", "--config", str(write_config(tmp_path)), "--limit", "2"]
    )
    assert res.exit_code == 3
    assert json.loads(res.stdout)["status"] == "refused"


def test_sha_of_manifest_eval_matches_file(built: BuildResult) -> None:
    blob = (built.out_dir / "eval" / "eval-v1.jsonl").read_bytes()
    assert built.eval_sha256 == hashlib.sha256(blob).hexdigest()

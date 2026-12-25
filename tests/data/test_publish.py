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
        self.head = "0" * 40
        self.events: list[str] = []
        self._n = 0

    def repo_exists(self, repo_id: str, repo_type: str) -> bool:
        return self.exists

    def list_tags(self, repo_id: str, repo_type: str) -> list[str]:
        return list(self.tags)

    def read_file(self, repo_id: str, repo_type: str, path: str, revision: str) -> bytes:
        return self.files[(self.tags.get(revision, revision), path)]

    def list_files(self, repo_id: str, repo_type: str, revision: str) -> list[str]:
        rev = self.tags.get(revision, revision)
        return sorted(p for r, p in self.files if r == rev)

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
        """One commit: the parent tree minus ``delete`` plus ``add`` (atomic)."""
        if parent_commit != self.head:
            raise OSError("412: parent commit is not the head of main")
        self._n += 1
        sha = f"{self._n:040x}"
        parent = {p: v for (r, p), v in self.files.items() if r == self.head}
        missing = sorted(set(delete) - set(parent))
        if missing:  # the real Hub rejects a delete of a path that is not in the parent tree
            raise OSError(f"404: cannot delete missing paths {missing}")
        tree = {p: v for p, v in parent.items() if p not in delete}
        pushed = {n: (folder / n).read_bytes() for n in add}
        tree.update(pushed)
        self.files.update({(sha, p): v for p, v in tree.items()})
        self.uploads.append(
            {
                "sha": sha,
                "files": sorted(pushed),
                "parent": parent_commit,
                "allow": add,
                "deleted": sorted(delete),
                "tree": sorted(tree),
            }
        )
        self.head = sha
        return sha

    def create_tag(
        self, repo_id: str, repo_type: str, tag: str, revision: str | None = None
    ) -> None:
        assert revision is not None
        self.tags[tag] = revision
        self.events.append(tag)

    def resolve_revision(self, repo_id: str, repo_type: str, revision: str) -> str:
        return self.head if revision == "main" else self.tags[revision]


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
    hub: FakeHub,
    tracker: Tracker,
    res: BuildResult,
    version: str | None = None,
    freeze: bool = True,
) -> pub.Published:
    return pub.publish(
        hub, tracker, make_cfg(), res, git=GIT, version=version, freeze_unscored_eval=freeze
    )  # type: ignore[arg-type]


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


def test_publish_never_uploads_stage_checkpoints(tracker: Tracker, built: BuildResult) -> None:
    stages = built.out_dir / ".stages"
    assert stages.is_dir() and any(stages.iterdir())  # the build did write checkpoints
    hub = FakeHub()
    run_publish(hub, tracker, built)
    upload = hub.uploads[0]
    assert not any(f.startswith(".stages") for f in upload["files"])
    assert not any(a.startswith(".stages") or "*" in a for a in upload["allow"])
    allowed = {*built.manifest["files"], "manifest.json", "README.md"}
    assert set(upload["allow"]) == allowed


def test_next_version_and_taken_version(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    hub.tags = {"v1": "1" * 40, "v3": "3" * 40, "v1-approved": "1" * 40, "eval-v7": "7" * 40}
    assert pub.next_version(list(hub.tags)) == "v4"
    with pytest.raises(PublishRefused, match="not a free"):
        run_publish(hub, tracker, built, "v3")


def test_next_version_ignores_variant_tags() -> None:
    assert pub.next_version(["v1", "v2", "v3", "v3b"]) == "v4"
    assert pub.next_version(["v3b"]) == "v1"


@pytest.mark.parametrize("bad", ["v3B", "v3bb", "v3-b", "vb", "3b", "eval-v3b", "v3b-approved"])
def test_publish_refuses_malformed_version(tracker: Tracker, built: BuildResult, bad: str) -> None:
    hub = FakeHub()
    with pytest.raises((ValueError, PublishRefused), match="invalid tag|not a free"):
        run_publish(hub, tracker, built, bad)
    assert hub.uploads == [] and hub.tags == {}


def test_publish_variant_version_free_or_taken(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    hub.tags = {"v3": "3" * 40, "v3b": "b" * 40}
    with pytest.raises(PublishRefused, match="not a free"):
        run_publish(hub, tracker, built, "v3b")
    del hub.tags["v3b"]
    done = run_publish(hub, tracker, built, "v3b")
    assert done.version == "v3b" and hub.tags["v3b"] == done.revision
    assert hub.tags["v3"] == "3" * 40
    assert tracker.get_run_tags(done.run_id)["dataset_version"] == "v3b"


def test_approve_variant_uses_its_own_tag(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, built, "v3b")
    hub.tags["v3-approved"] = "3" * 40  # another version's approval does not count
    out = pub.approve(hub, tracker, REPO, "v3b")  # type: ignore[arg-type]
    assert not out.already and hub.tags["v3b-approved"] == done.revision
    assert hub.tags["v3-approved"] == "3" * 40
    assert pub.approve(hub, tracker, REPO, "v3b").already  # type: ignore[arg-type]


def test_approve_base_is_not_satisfied_by_variant_approval(
    tracker: Tracker, built: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, built, "v3")
    hub.tags["v3b-approved"] = done.revision
    out = pub.approve(hub, tracker, REPO, "v3")  # type: ignore[arg-type]
    assert not out.already and hub.tags["v3-approved"] == done.revision


def test_grounded_build_with_prompt_v2_is_published(tracker: Tracker, built: BuildResult) -> None:
    """G.5: target rule 3 exists, so the N6 guard is removed and a grounded build publishes."""
    from cx_voice.common.rag_prompt import TEMPLATE_ID

    hub = FakeHub()
    built.manifest["build"]["grounded"] = {"template": {"id": TEMPLATE_ID}}  # retrieve-only build
    run_publish(hub, tracker, built)
    assert len(hub.uploads) == 1
    assert not hasattr(pub, "link_targets_refusal")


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


def test_eval_identical_is_uploaded_but_not_retagged(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    seed_eval(hub, (built.out_dir / "eval" / "eval-v1.jsonl").read_bytes())
    done = run_publish(hub, tracker, built)
    assert done.eval_state == "identical"
    assert "eval/eval-v1.jsonl" in hub.uploads[0]["files"]  # identical bytes: no change
    assert hub.tags["eval-v1"] == "f" * 40  # the frozen tag was not moved
    assert hub.tags["v1"] == done.revision


def test_tags_eval_before_version_and_uploads_only_manifest_files(
    tracker: Tracker, built: BuildResult
) -> None:
    hub = FakeHub()
    (built.out_dir / "stray.txt").write_text("not part of the dataset")
    run_publish(hub, tracker, built)
    assert hub.events == ["eval-v1", "v1"]
    files = hub.uploads[0]["files"]
    assert "stray.txt" not in files
    assert set(files) == {*built.manifest["files"], "manifest.json", "README.md"}


def test_push_is_pinned_to_the_checked_head(tracker: Tracker, built: BuildResult) -> None:
    hub = FakeHub()
    hub.head = "9" * 40
    run_publish(hub, tracker, built)
    assert hub.uploads[0]["parent"] == "9" * 40


def test_racing_build_fails_without_tags(
    tracker: Tracker, built: BuildResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub()
    real = hub.resolve_revision

    def moved(repo: str, kind: str, rev: str) -> str:
        sha = real(repo, kind, rev)
        hub.head = "8" * 40  # another build pushed after our check
        return sha

    monkeypatch.setattr(hub, "resolve_revision", moved)
    with pytest.raises(OSError, match="parent commit"):
        run_publish(hub, tracker, built)
    assert hub.tags == {} and hub.uploads == []


def test_unscored_build_cannot_freeze_a_new_eval_by_default(
    tracker: Tracker, unscored: BuildResult
) -> None:
    hub = FakeHub()
    with pytest.raises(PublishRefused, match="--freeze-unscored-eval"):
        run_publish(hub, tracker, unscored, freeze=False)
    assert hub.uploads == [] and hub.tags == {}
    done = run_publish(hub, tracker, unscored, freeze=True)
    assert hub.tags["eval-v1"] == done.revision


def test_unscored_build_on_an_existing_identical_eval_needs_no_flag(
    tracker: Tracker, unscored: BuildResult
) -> None:
    hub = FakeHub()
    seed_eval(hub, (unscored.out_dir / "eval" / "eval-v1.jsonl").read_bytes())
    assert run_publish(hub, tracker, unscored, freeze=False).eval_state == "identical"


def test_failed_push_marks_run_failed(
    tracker: Tracker, built: BuildResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub()

    def boom(*a: Any, **k: Any) -> str:
        raise OSError("hub down")

    monkeypatch.setattr(hub, "commit_files", boom)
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
        "`jira`".replace("`", ""),
        "MIT",
        "CC-BY-NC-SA-4.0",
        "CDLA-Sharing-1.0",
        "Presidio",
        "Ozzy",
        "plus its `tool` result",
        "not loss targets",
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


def test_approve_refuses_a_scored_build_without_the_strict_review(
    tracker: Tracker, tmp_path: Path
) -> None:
    hub = FakeHub()
    run_publish(hub, tracker, build_result(tmp_path / "old", StubJudge(), reviewer=None))
    with pytest.raises(PublishRefused, match="strict review"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]
    assert "v1-approved" not in hub.tags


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
    assert out["out_dir"].endswith("-e1-unscored-limit3")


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
    opts = cli_ops.BuildOptions(cfg_path, no_score=True, freeze_unscored_eval=True)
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


def test_unscored_publish_refused_early_without_freeze_flag(
    settings: Settings, tracker: Tracker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    hub = FakeHub()
    opts = cli_ops.BuildOptions(write_config(tmp_path), no_score=True)
    code, out = cli_ops.run_build(
        settings,
        opts,
        logs()[1],
        hub=hub,
        tracker=tracker,
        analyzer=lambda t: [],  # type: ignore[arg-type]
    )
    assert code == 3 and "--freeze-unscored-eval" in out["error"]
    assert "out_dir" not in out and hub.uploads == []  # refused before the pipeline ran


def test_sample_run_then_full_run_both_succeed(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_loaders(monkeypatch)
    cfg = write_config(tmp_path)
    kw: dict[str, Any] = {"analyzer": lambda t: []}
    sample = cli_ops.BuildOptions(cfg, no_score=True, no_publish=True, limit=1)
    full = cli_ops.BuildOptions(cfg, no_score=True, no_publish=True)
    c1, p1 = cli_ops.run_build(settings, sample, logs()[1], **kw)
    c2, p2 = cli_ops.run_build(settings, full, logs()[1], **kw)
    assert (c1, c2) == (0, 0), (p1, p2)
    assert p1["out_dir"] != p2["out_dir"]


def test_approve_never_creates_the_experiment(settings: Settings, tmp_path: Path) -> None:
    tracker = Tracker(settings, artifact_location=str(tmp_path / "artifacts"))
    hub = FakeHub()
    hub.tags["v1"] = "1" * 40
    with pytest.raises(PublishRefused, match="no MLflow build run"):
        pub.approve(hub, tracker, REPO, "v1")  # type: ignore[arg-type]
    assert tracker.client.get_experiment_by_name(settings.mlflow_experiment_name) is None


def test_token_is_not_in_card_manifest_or_mlflow(
    settings: Settings, tracker: Tracker, built: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, built)
    secret = settings.hf_token.get_secret_value()
    run = tracker.client.get_run(done.run_id)
    blobs = [
        (built.out_dir / "README.md").read_text(),
        (built.out_dir / "manifest.json").read_text(),
        json.dumps(run.data.params),
        json.dumps(run.data.tags),
    ]
    assert not any(secret in b for b in blobs)


def test_card_shows_the_voice_keep_mix() -> None:
    from cx_voice.data.publish import _voice_keep_lines

    assert _voice_keep_lines({}) == []
    mix = {
        "voice_keep": {
            "written": {
                "keep": 0.5,
                "conversations": {"before": 40, "after": 20},
                "rows": {
                    "sft_train": {"before": 80, "after": 40},
                    "opsd_voice": {"before": 40, "after": 20},
                },
            }
        },
        "voice_keep_mix": {
            "before": {
                "sft": {
                    "rows": 100,
                    "by_source": {
                        "jira": {"rows": 20, "share": 0.2},
                        "written": {"rows": 80, "share": 0.8},
                    },
                },
            },
            "after": {
                "sft": {
                    "rows": 60,
                    "by_source": {
                        "jira": {"rows": 20, "share": 0.3333},
                        "written": {"rows": 40, "share": 0.6667},
                    },
                },
            },
        },
    }
    text = "\n".join(_voice_keep_lines(mix))
    assert "keep 0.5 of train conversations (40 -> 20)" in text
    assert "`sft/train` rows 80 -> 40" in text
    assert "written 80.0% -> 66.7%" in text
    # adopted for promotion (owner 2026-12-22): no experiment marker, approval is the tag
    assert "**Experiment dataset:**" not in text
    assert "not for promotion" not in text
    assert "ADR-021" in text

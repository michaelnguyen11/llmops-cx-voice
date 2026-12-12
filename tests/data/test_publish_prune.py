"""Publish deletes files of the parent tree that the new version does not list [G.11 follow-up].

Same fake Hub as ``test_publish.py``; its commit is one add+delete operation set, so the tree at
the ``vN`` tag is exactly what the version uploads. No network.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from build_helpers import StubJudge, build_result, patch_loaders
from test_publish import REPO, FakeHub, run_publish
from test_publish_grounded import EVAL_G, GROUNDED_FILES, make_grounded, run_pub

from cx_voice.common.tracking import Tracker
from cx_voice.data import eval_freeze as fz
from cx_voice.data import publish as pub
from cx_voice.data.build import BuildResult

PARENT = "1" * 40
OLD = {
    "sft/dev.jsonl": b"old dev",
    "eval/eval-v1.jsonl": b"old eval",
    "grounded/eval/eval-grounded-v1.jsonl": b"old grounded eval",
    "notes.txt": b"keep me",
    "README.md": b"old card",
    ".gitattributes": b"*.jsonl filter=lfs",
    "manifest.json": b"{}",
}


@pytest.fixture(autouse=True)
def _fake_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_loaders(monkeypatch)


@pytest.fixture
def built(tmp_path: Path) -> BuildResult:
    return build_result(tmp_path / "out", StubJudge())


def seeded_hub() -> FakeHub:
    hub = FakeHub()
    hub.head = PARENT
    hub.files.update({(PARENT, p): v for p, v in OLD.items()})
    return hub


def test_stale_data_files_are_deleted_and_others_kept(tracker: Tracker, built: BuildResult) -> None:
    hub = seeded_hub()
    done = run_publish(hub, tracker, built, freeze=True)
    # eval-v1.jsonl is part of this complete build, so only the stale ones go
    assert done.deleted == ("grounded/eval/eval-grounded-v1.jsonl", "sft/dev.jsonl")
    up = hub.uploads[0]
    assert up["deleted"] == list(done.deleted)
    tree = set(up["tree"])
    assert {"sft/train.jsonl", "sft/test.jsonl", "eval/eval-v1.jsonl"} <= tree
    assert {"notes.txt", "README.md", ".gitattributes", "manifest.json"} <= tree
    assert not tree & {"sft/dev.jsonl", "grounded/eval/eval-grounded-v1.jsonl"}
    assert hub.files[(done.revision, "notes.txt")] == b"keep me"


def test_eval_file_not_in_new_version_is_deleted(tracker: Tracker, built: BuildResult) -> None:
    hub = seeded_hub()
    hub.files[(PARENT, "eval/eval-v0.jsonl")] = b"older eval"
    done = run_publish(hub, tracker, built)
    assert "eval/eval-v0.jsonl" in done.deleted and "eval/eval-v1.jsonl" not in done.deleted


def test_partial_publish_leaves_no_eval_files_in_the_tree(
    tracker: Tracker, built: BuildResult
) -> None:
    built.partial = True
    hub = seeded_hub()
    done = run_publish(hub, tracker, built, freeze=False)
    tree = hub.uploads[0]["tree"]
    assert not [p for p in tree if pub.is_eval_file(p)]
    assert "eval/eval-v1.jsonl" in done.deleted
    assert {"notes.txt", "README.md", ".gitattributes"} <= set(tree)


def test_first_publish_to_an_empty_repo_deletes_nothing(
    tracker: Tracker, built: BuildResult
) -> None:
    hub = FakeHub()
    done = run_publish(hub, tracker, built)
    assert done.deleted == () and hub.uploads[0]["deleted"] == []
    run = tracker.client.get_run(done.run_id)
    assert run.data.params[pub.DELETED_PARAM] == "none"


def test_deletes_share_the_commit_with_the_upload_and_tag(
    tracker: Tracker, built: BuildResult
) -> None:
    hub = seeded_hub()
    done = run_publish(hub, tracker, built)
    assert len(hub.uploads) == 1  # one commit, no separate delete commit
    assert hub.tags["v1"] == done.revision == hub.uploads[0]["sha"]
    clean = hub.list_files(REPO, "dataset", "v1")
    assert "sft/dev.jsonl" not in clean and "sft/test.jsonl" in clean
    assert hub.list_files(REPO, "dataset", PARENT) == sorted(OLD)  # the parent tree is untouched


def test_deleted_paths_are_logged_in_mlflow(tracker: Tracker, built: BuildResult) -> None:
    hub = seeded_hub()
    done = run_publish(hub, tracker, built)
    params = tracker.client.get_run(done.run_id).data.params
    assert params[pub.DELETED_PARAM] == ",".join(done.deleted)


def test_stale_paths_never_touch_root_files_or_other_dirs() -> None:
    files = ["README.md", ".gitattributes", "manifest.json", "notes.txt", "docs/x", "sft/a", "sft"]
    assert pub.stale_paths(files, ["sft/b"]) == ["sft/a"]
    assert pub.stale_paths(["sft/manifest.json"], []) == ["sft/manifest.json"]


def test_grounded_build_over_a_grounded_parent_keeps_the_grounded_files(
    tmp_path: Path, tracker: Tracker, built: BuildResult
) -> None:
    make_grounded(built, tmp_path)
    hub = seeded_hub()
    hub.files.update({(PARENT, p): b"old grounded" for p in GROUNDED_FILES})
    done = run_pub(hub, tracker, built, fz.FreezeIndex(tmp_path / "runs"))
    assert not [p for p in done.deleted if p.startswith("grounded/")]
    tree = set(hub.uploads[0]["tree"])
    assert tree >= GROUNDED_FILES and "grounded/manifest.json" in tree
    assert hub.files[(done.revision, "grounded/manifest.json")] != b"old grounded"


def test_plain_build_over_a_grounded_parent_deletes_every_grounded_path(
    tracker: Tracker, built: BuildResult
) -> None:
    hub = seeded_hub()
    hub.files.update({(PARENT, p): b"old grounded" for p in GROUNDED_FILES})
    done = run_publish(hub, tracker, built, freeze=True)
    gone = {p for p in done.deleted if p.startswith("grounded/")}
    assert gone == GROUNDED_FILES | {EVAL_G} and "grounded/manifest.json" in gone
    assert not [p for p in hub.uploads[0]["tree"] if p.startswith("grounded/")]
    assert hub.list_files(REPO, "dataset", PARENT) == sorted({*OLD, *GROUNDED_FILES})


def test_fake_hub_refuses_a_delete_of_a_path_not_in_the_parent(
    tracker: Tracker, built: BuildResult, tmp_path: Path
) -> None:
    hub = seeded_hub()
    with pytest.raises(OSError, match="missing"):
        hub.commit_files(REPO, "dataset", tmp_path, [], ["sft/nope.jsonl"], "m", PARENT)

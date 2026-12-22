from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pub_fakes import (
    ADAPTER_SHA,
    MAIN_SHA,
    MODEL_REPO,
    NEW_SHA,
    RUN,
    SECRET,
    FakeHub,
    FakeQueue,
    FakeTracker,
)

from cx_voice.eval.output_filter import FILTER_VERSION
from cx_voice.ops.queue import DONE, FAILED
from cx_voice.publish import model as pub
from cx_voice.publish.model import PublishDeps, PublishOptions


def run(deps: PublishDeps, **kw: object) -> tuple[int, dict[str, object]]:
    return pub.run_publish(deps, PublishOptions(**kw))  # type: ignore[arg-type]


# --- preconditions ----------------------------------------------------------------------------


def test_refuses_when_mlflow_unreachable(deps: PublishDeps, tracker: FakeTracker) -> None:
    tracker.server_ok = False
    code, out = run(deps)
    assert code == 3 and out["status"] == "refused"
    assert "tracking server" in str(out["error"])


def test_refuses_without_candidate_alias(deps: PublishDeps, tracker: FakeTracker) -> None:
    tracker.aliases.clear()
    code, out = run(deps)
    assert code == 3 and "candidate" in str(out["error"])


def test_refuses_unpromotable_candidate(deps: PublishDeps, tracker: FakeTracker) -> None:
    tracker.refuse = "alias 'candidate' refused: experiment-only"
    code, out = run(deps)
    assert code == 3 and "experiment-only" in str(out["error"])


def test_refuses_dirty_tree(deps: PublishDeps) -> None:
    deps.git = lambda _repo: ("g" * 40, True)
    code, out = run(deps)
    assert code == 3 and "git tree" in str(out["error"])


def test_refuses_missing_model_repo_and_never_creates_it(deps: PublishDeps, hub: FakeHub) -> None:
    hub.model_exists = False
    code, out = run(deps)
    assert code == 3 and "never creates" in str(out["error"])
    assert hub.commits == [] and hub.created_tags == []


def test_refuses_provisional_grounded_eval(deps: PublishDeps, tracker: FakeTracker) -> None:
    tracker.run_tags["build-run"]["cxv.eval_provisional"] = "true"
    code, out = run(deps)
    assert code == 3 and "provisional" in str(out["error"])


def test_refuses_when_provisional_cannot_be_ruled_out(deps: PublishDeps, hub: FakeHub) -> None:
    hub.dataset_tags.clear()  # the dataset commit has no vN tag: fail closed
    code, out = run(deps)
    assert code == 3 and "provisional" in str(out["error"])


@pytest.mark.parametrize(
    "tags",
    [
        {"hub_revision": ADAPTER_SHA},
        {"hub_repo": MODEL_REPO},
        {"hub_repo": "x/y", "hub_revision": "r"},
    ],
)
def test_refuses_bad_candidate_tags(
    deps: PublishDeps, tracker: FakeTracker, tags: dict[str, str]
) -> None:
    old = tracker.versions["7"]
    tracker.versions["7"] = type(old)(old.model_name, "7", tags, old.run_id)
    code, _ = run(deps)
    assert code == 3


@pytest.mark.parametrize("key", ["cxv.adapter_path", "cxv.filter_version", "cxv.gate.run_id"])
def test_refuses_without_gate_tags(deps: PublishDeps, tracker: FakeTracker, key: str) -> None:
    del tracker.versions["7"].tags[key]
    code, out = run(deps)
    assert code == 3 and key in str(out["error"])


def test_train_run_falls_back_to_register_run_tag(deps: PublishDeps, tracker: FakeTracker) -> None:
    del tracker.versions["7"].tags["cxv.train.run_id"]
    assert run(deps)[0] == 0


def test_refusal_creates_nothing(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    tracker.refuse = "no"
    run(deps)
    assert tracker.runs == {} and queue.submitted == [] and hub.commits == []


# --- happy path -------------------------------------------------------------------------------


def test_publish_happy_path(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    hub.model_tags = {"v1": "x" * 40, "v2": "y" * 40, "v2-approved": "y" * 40, "v3b": "z" * 40}
    hub.model_files.update(
        {
            "adapter/old_adapter.bin": "old",
            "merged/old-shard.safetensors": "old",
            "merged/config.json": "old",
            "README.md": "old card",
        }
    )
    code, out = run(deps, session="s9", pr="77")
    assert code == 0, out
    assert out["status"] == "published" and out["tag"] == "v3"
    assert out["version"] == "7" and out["commit"] == NEW_SHA and out["job_id"] == "job1"

    (commit,) = hub.commits
    assert commit["parent"] == MAIN_SHA
    assert commit["delete"] == ["adapter/old_adapter.bin", "merged/old-shard.safetensors"]
    add = set(commit["add"])
    assert {"README.md", "merged/config.json", "merged/model-00001.safetensors"} <= add
    assert {"adapter/adapter_model.safetensors", "adapter/lineage.json"} <= add
    assert "adapter/README.md" not in add  # the train README is replaced by the card
    assert not any(p.startswith("runs/") for p in add | set(commit["delete"]))  # runs/ kept
    assert hub.created_tags == [("v3", NEW_SHA)]  # the tag names the commit, not main

    assert tracker.versions["7"].tags["hub_tag"] == "v3"
    assert tracker.versions["7"].tags["hub_model_revision"] == NEW_SHA
    assert tracker.versions["7"].tags["hub_revision"] == ADAPTER_SHA  # adapter commit untouched
    assert tracker.aliases == {"candidate": "7"}  # alias untouched
    assert not any(c[0] == "set_alias" for c in tracker.calls)

    (rid,) = tracker.runs
    r = tracker.runs[rid]
    assert out["run_id"] == rid and r["name"] == "publish-v3" and r["status"] == "FINISHED"
    assert r["tags"]["cxv.session"] == "s9" and r["tags"]["cxv.pr"] == "77"
    assert r["tags"]["cxv.task"] == "5.1"
    assert r["params"]["tag"] == "v3" and r["params"]["filter_version"] == FILTER_VERSION
    assert r["params"]["export_job_id"] == "job1" and r["params"]["commit"] == NEW_SHA
    assert r["params"]["adapter_revision"] == ADAPTER_SHA
    assert (
        r["params"]["cxv.filter_version"] == "of-7" and r["params"]["cxv.gate.run_id"] == "gate-run"
    )
    assert "MODEL_CARD.md" in r["texts"]
    assert r["dicts"]["publish_manifest.json"]["commit"] == NEW_SHA


def test_first_publish_is_v1(deps: PublishDeps, hub: FakeHub) -> None:
    code, out = run(deps)
    assert code == 0 and out["tag"] == "v1"
    assert hub.commits[0]["delete"] == []


def test_adapter_downloaded_at_exact_revision_with_run_pattern(
    deps: PublishDeps, hub: FakeHub
) -> None:
    run(deps)
    assert hub.downloads == [(ADAPTER_SHA, [f"runs/{RUN}/*"])]


def test_swift_export_argv_and_env(deps: PublishDeps, queue: FakeQueue) -> None:
    run(deps)
    ((argv, image, env),) = queue.submitted
    assert image == "swift"
    assert argv == [
        "swift", "export",
        "--adapters", "/cx-cache/publish/7/adapter",
        "--model", "Qwen/Qwen3.5-4B",
        "--model_revision", "b" * 40,
        "--use_hf", "true",
        "--merge_lora", "true",
        "--output_dir", "/cx-cache/publish/7/merged",
    ]  # fmt: skip
    assert "--push_to_hub" not in argv
    assert env["CXV_PARENT_RUN_ID"] == "run1" and env["CXV_SESSION"] == "sess-1"
    assert "HF_TOKEN" not in env


def test_card_content(deps: PublishDeps, hub: FakeHub) -> None:
    run(deps)
    card = hub.commits[0]["contents"]["README.md"]
    assert card.startswith("---\n") and "base_model: Qwen/Qwen3.5-4B" in card
    assert FILTER_VERSION in card and "ADR-020" in card
    assert "never claims to be human" in card
    assert "Internal use only" in card and "twitter: unknown" in card
    assert (
        "Thinking is off" in card
        and f"gate certified with filter of-7; served behind output filter {FILTER_VERSION} "
        "(>= certified)"
        in card
        and "gate-run" in card
    )
    assert "tag `v1`, approved" in card and RUN in card and "cfg123" in card
    assert SECRET not in card and "hf_" not in card


def test_no_secret_in_any_commit_or_output(deps: PublishDeps, hub: FakeHub) -> None:
    _, out = run(deps)
    assert SECRET not in json.dumps(out)
    assert SECRET not in json.dumps(hub.commits)


def test_hub_failure_reports_error_without_token(
    deps: PublishDeps, hub: FakeHub, tracker: FakeTracker
) -> None:
    hub.fail_commit = RuntimeError(f"412 precondition failed for {SECRET}")
    code, out = run(deps)
    assert code == 1 and SECRET not in json.dumps(out)
    (r,) = tracker.runs.values()
    assert r["status"] == "FAILED" and "cxv.failure" in r["tags"]
    assert hub.created_tags == [] and "hub_tag" not in tracker.versions["7"].tags


def test_next_tag_ignores_non_version_tags() -> None:
    assert pub.next_tag([]) == "v1"
    assert pub.next_tag(["v1", "v9", "v10", "v3b", "v10-approved", "eval-v12", "latest"]) == "v11"


# --- idempotence and resume ---------------------------------------------------------------------


def test_already_published(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    assert run(deps)[0] == 0
    n_runs, n_jobs, n_commits = len(tracker.runs), len(queue.submitted), len(hub.commits)
    code, out = run(deps)
    assert code == 0 and out["status"] == "already_published" and out["tag"] == "v1"
    assert out["commit"] == NEW_SHA
    assert (len(tracker.runs), len(queue.submitted), len(hub.commits)) == (
        n_runs,
        n_jobs,
        n_commits,
    )


def test_stale_mlflow_tag_without_hub_tag_republishes(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub
) -> None:
    tracker.set_version_tags("qwen35-4b", "7", {"hub_tag": "v5"})
    code, out = run(deps)
    assert code == 0 and out["status"] == "published" and out["tag"] == "v1"
    assert hub.commits


def test_resume_after_export_done_does_not_export_again(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    hub.fail_commit = RuntimeError("network down")
    assert run(deps)[0] == 1
    assert len(queue.submitted) == 1
    hub.fail_commit = None
    code, out = run(deps)
    assert code == 0 and out["tag"] == "v1"
    assert len(queue.submitted) == 1 and len(hub.downloads) == 1  # merged and adapter reused
    assert len(hub.commits) == 1 and hub.created_tags == [("v1", NEW_SHA)]
    assert out["job_id"] == "job1"


def test_resume_after_commit_without_tag_only_tags(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    class Boom(RuntimeError): ...

    orig = hub.create_tag

    def fail(*a: object, **k: object) -> None:
        raise Boom("tag failed")

    hub.create_tag = fail  # type: ignore[method-assign,assignment]
    assert run(deps)[0] == 1 and len(hub.commits) == 1
    hub.create_tag = orig  # type: ignore[method-assign]
    code, out = run(deps)
    assert code == 0 and out["commit"] == NEW_SHA
    assert len(hub.commits) == 1 and len(queue.submitted) == 1  # no second commit or export
    assert hub.created_tags == [("v1", NEW_SHA)]
    assert tracker.versions["7"].tags["hub_tag"] == "v1"


def test_resume_refuses_to_move_an_existing_tag(
    deps: PublishDeps, hub: FakeHub, tracker: FakeTracker
) -> None:
    hub.fail_commit = None
    orig = hub.create_tag

    def fail(*a: object, **k: object) -> None:
        raise RuntimeError("x")

    hub.create_tag = fail  # type: ignore[method-assign,assignment]
    run(deps)
    hub.create_tag = orig  # type: ignore[method-assign]
    hub.model_tags["v1"] = "o" * 40  # someone else took v1 in between
    code, out = run(deps)
    assert code == 3 and "v1" in str(out["error"]) and hub.created_tags == []


# --- queue handling -----------------------------------------------------------------------------


def test_no_wait_returns_job_then_rerun_resumes(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    queue.auto = False
    code, out = run(deps, wait=False)
    assert code == 0 and out["status"] == "submitted" and out["job_id"] == "job1"
    assert hub.commits == [] and tracker.runs["run1"]["status"] == "RUNNING"
    queue.finish("job1")
    code, out = run(deps, wait=False)
    assert code == 0 and out["status"] == "published" and out["run_id"] == "run1"
    assert len(queue.submitted) == 1


def test_wait_polls_until_done(deps: PublishDeps, queue: FakeQueue) -> None:
    queue.auto = False
    polls = []

    def sleep(_s: float) -> None:
        polls.append(1)
        if len(polls) == 2:
            queue.finish("job1")

    deps.sleep = sleep
    code, out = run(deps)
    assert code == 0 and len(polls) == 2


def test_failed_export_exit_1_then_rerun_resubmits(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    queue.final = FAILED
    code, out = run(deps)
    assert code == 1 and out["status"] == "failed" and out["job_id"] is None
    assert tracker.runs["run1"]["status"] == "FAILED" and hub.commits == []
    queue.final = DONE
    code, out = run(deps)
    assert code == 0, out
    assert len(queue.submitted) == 2 and out["run_id"] == "run2"


def test_export_without_weights_is_an_error(
    deps: PublishDeps, queue: FakeQueue, hub: FakeHub
) -> None:
    queue.write_merged = False
    code, out = run(deps)
    assert code == 1 and "safetensors" in str(out["error"]) and hub.commits == []


def test_stale_merged_dir_is_removed_before_a_new_export(
    deps: PublishDeps, queue: FakeQueue
) -> None:
    stale = deps.work_dir("7") / "merged"
    stale.mkdir(parents=True)
    (stale / "partial.bin").write_text("x")
    code, _ = run(deps)  # the fake queue asserts that merged/ does not pre-exist
    assert code == 0


def test_container_path_is_under_the_mounted_cache(deps: PublishDeps) -> None:
    assert deps.container_path(deps.work_dir("7") / "adapter") == "/cx-cache/publish/7/adapter"


def test_stage_tree_skips_adapter_readme_and_hidden(tmp_path: Path) -> None:
    ad, mg = tmp_path / "ad", tmp_path / "mg"
    (ad / ".cache").mkdir(parents=True)
    (ad / ".cache" / "x").write_text("x")
    (ad / "README.md").write_text("r")
    (ad / "a.json").write_text("a")
    mg.mkdir()
    (mg / "config.json").write_text("c")
    paths = pub.stage_tree(ad, mg, "card", tmp_path / "stage")
    assert paths == ["README.md", "adapter/a.json", "merged/config.json"]
    assert (tmp_path / "stage" / "README.md").read_text() == "card"


def test_refuses_without_train_run_anywhere(deps: PublishDeps, tracker: FakeTracker) -> None:
    del tracker.versions["7"].tags["cxv.train.run_id"]
    del tracker.run_tags["reg-run"]["cxv.train.run_id"]
    code, out = run(deps)
    assert code == 3 and "cxv.train.run_id" in str(out["error"])


# --- review fixes (idempotent commit, lineage approval, gate evidence, private repo) ------------


def _set_tag(tracker: FakeTracker, key: str, value: str) -> None:
    tracker.versions["7"].tags[key] = value


def test_lost_commit_response_does_not_commit_twice(
    deps: PublishDeps, hub: FakeHub, tracker: FakeTracker, queue: FakeQueue
) -> None:
    hub.fail_after_commit = TimeoutError("response lost")
    code, _ = run(deps)
    assert code == 1 and len(hub.commits) == 1
    hub.fail_after_commit = None
    deps.now = lambda: datetime(2027, 1, 1, tzinfo=UTC)  # a later clock must not change the card
    code, out = run(deps)
    assert code == 0 and out["status"] == "published", out
    assert len(hub.commits) == 1 and out["commit"] == NEW_SHA
    assert hub.created_tags == [("v1", NEW_SHA)] and len(queue.submitted) == 1
    assert tracker.versions["7"].tags["hub_model_revision"] == NEW_SHA
    assert "2026-12-22" in hub.commits[0]["contents"]["README.md"]


def test_adopts_head_whose_readme_names_this_tag_and_version(
    deps: PublishDeps, hub: FakeHub
) -> None:
    hub.fail_after_commit = TimeoutError("lost")
    run(deps)
    hub.fail_after_commit = None
    hub.titles.clear()  # no title match: the README decides
    code, _ = run(deps)
    assert code == 0 and len(hub.commits) == 1


def test_does_not_adopt_an_unrelated_head(deps: PublishDeps, hub: FakeHub) -> None:
    hub.titles[MAIN_SHA] = "someone else's commit"
    assert run(deps)[0] == 0 and len(hub.commits) == 1


@pytest.mark.parametrize(
    "flag,value",
    [("dataset_approved", False), ("experiment_only", True), ("dataset_partial", True)],
)
def test_refuses_unclean_lineage(deps: PublishDeps, hub: FakeHub, flag: str, value: bool) -> None:
    path = f"runs/{RUN}/lineage.json"
    hub.model_files[path] = json.dumps({**json.loads(hub.model_files[path]), flag: value})
    code, out = run(deps)
    assert code == 3 and "lineage" in str(out["error"]) and hub.commits == []


def test_refuses_unapproved_dataset_tag(deps: PublishDeps, hub: FakeHub) -> None:
    del hub.dataset_tags["v1-approved"]
    code, out = run(deps)
    assert code == 3 and "not approved" in str(out["error"])


def test_refuses_approved_tag_on_another_commit(deps: PublishDeps, hub: FakeHub) -> None:
    hub.dataset_tags["v1-approved"] = "e" * 40
    code, out = run(deps)
    assert code == 3 and "not approved" in str(out["error"])


@pytest.mark.parametrize(
    "key,value,expect",
    [
        ("cxv.filter_version", "v7", "cxv.filter_version"),
        ("cxv.filter_version", "of-6", "below the minimum"),
        ("cxv.filter_version", "of-99", "older than certified"),
        ("cxv.gate.run_id", "bad id", "cxv.gate.run_id"),
    ],
)
def test_refuses_bad_gate_evidence(
    deps: PublishDeps, tracker: FakeTracker, key: str, value: str, expect: str
) -> None:
    _set_tag(tracker, key, value)
    code, out = run(deps)
    assert code == 3 and expect in str(out["error"])


def test_refuses_grounded_manifest_without_final_eval(deps: PublishDeps, hub: FakeHub) -> None:
    hub.manifest["build"]["grounded"] = {"variants": {}}
    code, out = run(deps)
    assert code == 3 and "grounded" in str(out["error"])


def test_refuses_unreadable_manifest(deps: PublishDeps, hub: FakeHub) -> None:
    hub.manifest_error = FileNotFoundError("manifest.json")
    code, out = run(deps)
    assert code == 3 and "manifest.json" in str(out["error"])


def test_refuses_build_run_of_another_dataset_version(
    deps: PublishDeps, tracker: FakeTracker
) -> None:
    tracker.run_tags["build-run"]["dataset_version"] = "v9"
    code, out = run(deps)
    assert code == 3 and "build run" in str(out["error"])


def test_without_manifest_run_id_the_found_run_must_match_the_repo(
    deps: PublishDeps, hub: FakeHub, tracker: FakeTracker
) -> None:
    del hub.manifest["build"]["mlflow_run_id"]
    code, out = run(deps)
    assert code == 3 and "not shown to belong" in str(out["error"])
    tracker.run_tags["build-run"]["dataset_repo"] = "acme/cx-voice-data"
    assert run(deps)[0] == 0


def test_refuses_tag_held_by_another_version_before_any_hub_write(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub, queue: FakeQueue
) -> None:
    from cx_voice.common.tracking import VersionInfo

    tracker.versions["6"] = VersionInfo("m", "6", {"hub_tag": "v1"}, None)
    code, out = run(deps)
    assert code == 3 and "hub_tag=v1" in str(out["error"])
    assert hub.commits == [] and queue.submitted == [] and tracker.runs == {}


def test_tag_switch_ends_the_old_run_failed(
    deps: PublishDeps, tracker: FakeTracker, hub: FakeHub
) -> None:
    hub.fail_commit = RuntimeError("down")
    assert run(deps)[0] == 1
    hub.fail_commit = None
    # a live run of the old tag, then someone takes v1 on the Hub before our commit
    work = deps.work_dir("7")
    state = json.loads((work / "state.json").read_text())
    old_id = tracker.create_child_run("publish-v1")
    state["run_id"] = old_id
    (work / "state.json").write_text(json.dumps(state))
    hub.model_tags["v1"] = "o" * 40
    code, out = run(deps)
    assert code == 0 and out["tag"] == "v2"
    old = tracker.runs[old_id]
    assert old["status"] == "FAILED" and "v2" in old["tags"]["cxv.failure"]


def test_already_published_refuses_when_tag_moved(deps: PublishDeps, hub: FakeHub) -> None:
    assert run(deps)[0] == 0
    hub.model_tags["v1"] = "o" * 40
    code, out = run(deps)
    assert code == 3 and "hub_model_revision" in str(out["error"])


def test_refuses_public_model_repo(deps: PublishDeps, hub: FakeHub) -> None:
    hub.private = False
    code, out = run(deps)
    assert code == 3 and "not private" in str(out["error"]) and hub.commits == []


def test_merged_ok_requires_every_indexed_shard(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model-00001-of-00002.safetensors").write_text("a")
    assert pub.merged_ok(tmp_path)  # no index: one shard is enough
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    assert not pub.merged_ok(tmp_path)
    (tmp_path / "model-00002-of-00002.safetensors").write_text("b")
    assert pub.merged_ok(tmp_path)
    index.write_text("not json")
    assert not pub.merged_ok(tmp_path)

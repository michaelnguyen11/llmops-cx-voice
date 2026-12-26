"""``cxv train run`` / ``finish`` with a fake Hub, a real Tracker (sqlite) and a real queue."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from train_fakes import DATA_SHA, PUSH_SHA, REPO, SECRET, FakeHub, complete_job

from cx_voice.common.config import load_data_config, load_gates, load_yaml, run_config_hash
from cx_voice.common.tracking import Tracker
from cx_voice.data.cli_ops import DEFAULT_CONFIG
from cx_voice.ops.queue import CANCELLED, FAILED
from cx_voice.train import run as tr
from cx_voice.train import swift_compat
from cx_voice.train.generate import find_adapter
from cx_voice.train.run import RunDeps, RunOptions

SFT = REPO / "configs/swift/sft-qwen35-4b.yaml"
SFT_G = REPO / "configs/swift/sft-qwen35-4b-grounded.yaml"
OPSD = REPO / "configs/swift/opsd-qwen35-4b.yaml"
OPSD_G = REPO / "configs/swift/opsd-qwen35-4b-grounded.yaml"
OPSD_FT = REPO / "configs/swift/opsd-qwen35-4b-fixed-teacher.yaml"


@pytest.fixture(autouse=True)
def _base_ok(base_rows_allowed: None) -> None:
    """Most tests here are not about base rows: let the default plain OPSD run through."""


def break_mixed_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(swift_compat, "MIXED_BASE_BROKEN", frozenset({swift_compat.MSWIFT_PIN}))


def run(deps: RunDeps, swift: Path = SFT, **kw: Any) -> tuple[int, dict[str, Any]]:
    kw.setdefault("wait", False)
    opts = RunOptions(swift, "v1", **kw)
    code, out = tr.run_train(deps, opts, lambda _m: None)
    assert SECRET not in json.dumps(out)
    return code, out


def state_of(deps: RunDeps, run_id: str) -> dict[str, Any]:
    path = deps.settings.cxv_runs_dir / run_id / "train_run.json"
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def tags_of(tracker: Tracker, run_id: str) -> dict[str, str]:
    return tracker.get_run_tags(run_id)


def run_status(tracker: Tracker, run_id: str) -> str:
    return str(tracker.client.get_run(run_id).info.status)


def n_runs(tracker: Tracker) -> int:
    return len(tracker.client.search_runs([tracker.experiment_id()], max_results=1000))


# --- refusals ---------------------------------------------------------------------------------


def test_bad_swift_yaml_lists_errors(deps: RunDeps, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"model": "x", "dataset": ["a"]}))
    code, out = run(deps, bad)
    assert code == 3 and out["status"] == "refused"
    assert any("missing required key" in e for e in out["errors"])
    assert any("dataset" in e for e in out["errors"])


def test_refuses_without_vn_tag(deps: RunDeps, hub: FakeHub) -> None:
    del hub.tags["v1"], hub.tags["v1-approved"]
    assert run(deps)[0] == 3


def test_refuses_missing_approved_tag(deps: RunDeps, hub: FakeHub) -> None:
    del hub.tags["v1-approved"]
    code, out = run(deps)
    assert code == 3 and "v1-approved" in out["error"]


def _add_variant(hub: FakeHub, tracker: Tracker, *, approved_tag: str | None) -> str:
    """``v3`` and ``v3b`` on different commits, each with a build run tagged approved."""
    sha3, sha3b = "3" * 40, "b" * 40
    hub.tags.update({"v3": sha3, "v3-approved": sha3, "v3b": sha3b})
    if approved_tag:
        hub.tags[approved_tag] = sha3b
    for v in ("v3", "v3b"):
        rid = tracker.create_child_run(f"build-{v}", tags={"dataset_version": v})
        tracker.set_tags(rid, {"approved": "true"})
        tracker.finish_run(rid)
    return sha3b


def test_variant_tag_resolves_its_own_commit_and_records_it(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    sha3b = _add_variant(hub, tracker, approved_tag="v3b-approved")
    code, out = tr.run_train(deps, RunOptions(SFT, "v3b", wait=False), lambda _m: None)
    assert code == 0 and out["dataset_sha"] == sha3b != "3" * 40
    ptags = tags_of(tracker, out["parent_run_id"])
    assert ptags["cxv.dataset_version"] == "v3b" and ptags["cxv.dataset_approved"] == "true"


def test_variant_approval_is_exact(deps: RunDeps, hub: FakeHub, tracker: Tracker) -> None:
    _add_variant(hub, tracker, approved_tag=None)  # v3-approved exists, v3b-approved does not
    code, out = tr.run_train(deps, RunOptions(SFT, "v3b", wait=False), lambda _m: None)
    assert code == 3 and "v3b-approved" in out["error"]
    del hub.tags["v3-approved"]  # and the other way round
    hub.tags["v3b-approved"] = hub.tags["v3b"]
    code, out = tr.run_train(deps, RunOptions(SFT, "v3", wait=False), lambda _m: None)
    assert code == 3 and "v3-approved" in out["error"]


@pytest.mark.parametrize("bad", ["v3B", "v3bb", "v3-b", "vb", "3b", "eval-v3b", "v3b-approved"])
def test_malformed_dataset_version_refused(deps: RunDeps, bad: str) -> None:
    code, out = tr.run_train(deps, RunOptions(SFT, bad, wait=False), lambda _m: None)
    assert code == 3 and "not a dataset version" in out["error"]


def test_refuses_sha_mismatch(deps: RunDeps, hub: FakeHub) -> None:
    hub.tags["v1-approved"] = "e" * 40
    code, out = run(deps)
    assert code == 3 and "different commits" in out["error"]


def test_refuses_mlflow_tag_missing(deps: RunDeps, tracker: Tracker) -> None:
    build = tracker.find_run_by_tag("dataset_version", "v1")
    assert build
    tracker.set_tags(build, {"approved": "false"})
    code, out = run(deps)
    assert code == 3 and "approved=true" in out["error"]
    assert not list(deps.settings.cxv_runs_dir.glob("*"))


def test_refuses_missing_model_repo_when_pushing(deps: RunDeps, hub: FakeHub) -> None:
    hub.model_exists = False
    code, out = run(deps, push=True, dry_run=True)
    assert code == 3 and "never creates" in out["error"] and "--no-push" in out["error"]
    assert run(deps, push=False, dry_run=True)[1]["status"] == "dry_run"


def test_refuses_missing_adapter(deps: RunDeps, hub: FakeHub) -> None:
    code, _ = run(deps, OPSD, adapter="runs/none@nope", dry_run=True)
    assert code == 3
    code, out = run(deps, OPSD, adapter="runs/not-there", dry_run=True)
    assert code == 3 and "no folder" in out["error"]
    assert not list(deps.settings.cxv_runs_dir.glob("*"))  # the run dir was removed


def test_refuses_empty_dataset_file(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/train.jsonl"] = "\n"
    code, out = run(deps, dry_run=True)
    assert code == 3 and "sft/train.jsonl" in out["error"]
    assert not list(deps.settings.cxv_runs_dir.glob("*"))


def test_refuses_bad_max_steps(deps: RunDeps) -> None:
    assert run(deps, max_steps=0)[0] == 3


# --- injection --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("swift", "kind", "variant", "files", "val"),
    [
        (SFT, "sft", "plain", ["sft/train.jsonl", "sft/test.jsonl"], True),
        (OPSD, "rlhf", "plain", ["opsd/voice.jsonl", "opsd/base.jsonl"], False),
        (SFT_G, "sft", "grounded", ["grounded/sft/train.jsonl"], False),  # test is empty
        (OPSD_G, "rlhf", "grounded", ["grounded/opsd/voice.jsonl"], False),
    ],
)
def test_injected_keys(
    deps: RunDeps, swift: Path, kind: str, variant: str, files: list[str], val: bool
) -> None:
    code, out = run(deps, swift, dry_run=True)
    assert code == 0 and out["status"] == "dry_run"
    assert out["kind"] == kind and out["variant"] == variant and out["files"] == files
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    data = run_dir / "inputs" / "data"
    train_files = [f for f in files if not f.endswith("sft/test.jsonl")]
    assert resolved["dataset"] == [str(data / f) for f in train_files]
    assert ("val_dataset" in resolved) is val
    assert resolved["output_dir"] == str(run_dir / "output")
    assert resolved["run_name"] == f"swift-{kind}-{out['run_id']}"
    assert resolved["logging_dir"] == str(run_dir / "logs")
    assert resolved["add_version"] is False and "adapters" not in resolved
    assert "max_steps" not in resolved or resolved["max_steps"] == load_yaml(swift)["max_steps"]
    assert out["dataset_sha"] == DATA_SHA
    assert out["run_id"].startswith(f"{kind}-20261211T093000Z-")
    assert "dataset" in out["injected"]


def test_empty_test_leaves_out_val_and_reports(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/test.jsonl"] = ""
    _, out = run(deps, dry_run=True)
    assert "val_dataset" not in yaml.safe_load(Path(out["resolved"]).read_text())
    assert "sft/test.jsonl" in out["val_note"]
    hub.dataset_files["sft/test.jsonl"] = '{"messages": []}\n'
    _, out = run(deps, dry_run=True)
    assert "val_dataset" in yaml.safe_load(Path(out["resolved"]).read_text())
    assert "val_note" not in out


def test_max_steps_and_adapter_injected(deps: RunDeps) -> None:
    _, out = run(deps, OPSD, dry_run=True, max_steps=20, adapter="runs/sft-prev")
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    assert resolved["max_steps"] == 20
    adir = deps.settings.cxv_runs_dir / out["run_id"] / "inputs" / "adapter" / "runs/sft-prev"
    assert resolved["adapters"] == [str(adir)]
    assert (adir / "adapter_model.safetensors").is_file()


def test_config_hash_matches_run_config_hash(deps: RunDeps) -> None:
    _, out = run(deps, dry_run=True)
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    env = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-test"}
    expect = run_config_hash(
        resolved,
        load_data_config(DEFAULT_CONFIG, env=env),
        load_gates(REPO / "configs/gates/thresholds.yaml", env=env),
    )
    assert out["config_hash"] == expect


def test_dry_run_makes_no_run_and_no_job(deps: RunDeps, tracker: Tracker) -> None:
    before = n_runs(tracker)
    code, out = run(deps, dry_run=True)
    assert code == 0 and deps.queue.list() == [] and n_runs(tracker) == before
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    lineage = json.loads((run_dir / "lineage.json").read_text())
    assert lineage["dataset_revision"] == DATA_SHA and lineage["image_digest"] == "sha256:img"
    assert lineage["ms_swift_commit"] == "93e0f54f4866bc09569d69e2901989f675ffce25"
    assert lineage["git_sha"] == "g" * 40 and lineage["experiment_only"] is False


# --- submit -----------------------------------------------------------------------------------


def test_submit_job_runs_and_tags(deps: RunDeps, tracker: Tracker) -> None:
    code, out = run(deps, session="s1", pr="12", max_steps=20)
    assert code == 0 and out["status"] == "submitted"
    parent, child = out["parent_run_id"], out["child_run_id"]
    job = deps.queue.status(out["job_id"])
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    assert job.command == ["swift", "sft", str(run_dir / "resolved.yaml")]
    assert job.image == "swift"
    assert job.env == {
        "MLFLOW_RUN_ID": child,
        "CXV_PARENT_RUN_ID": parent,
        "CXV_TRAIN_PARENT_RUN_ID": parent,
        "CXV_SESSION": "s1",
        "CXV_TASK": "2.3",
        "CXV_PR": "12",
    }
    exp = tracker.experiment_id()
    for rid in (parent, child):  # configured experiment, never Default
        assert tracker.client.get_run(rid).info.experiment_id == exp != "0"
        tags = tags_of(tracker, rid)
        assert tags["cxv.session"] == "s1" and tags["cxv.pr"] == "12"
        assert tags["cxv.task"] == "2.3" and tags["cxv.dataset_approved"] == "true"
        assert "cxv.experiment_only" not in tags
    ptags = tags_of(tracker, parent)
    assert ptags["cxv.kind"] == "train" and ptags["cxv.train.kind"] == "sft"
    assert ptags["cxv.train.variant"] == "plain" and ptags["cxv.train.run_id"] == out["run_id"]
    assert ptags["cxv.dataset_version"] == "v1" and ptags["cxv.max_steps"] == "20"
    assert ptags["cxv.dataset_repo"] == "acme/cx-voice-data"
    assert ptags["cxv.base_model"] == "Qwen/Qwen3.5-4B" and ptags["cxv.base_revision"]
    assert "dataset_version" not in ptags  # `cxv data approve` searches that key
    assert ptags["config_hash"] == out["config_hash"]
    assert tags_of(tracker, child)["mlflow.parentRunId"] == parent
    names = {a.path for a in tracker.client.list_artifacts(parent)}
    assert {"swift_config.yaml", "resolved.yaml", "lineage.json"} <= names
    assert state_of(deps, out["run_id"])["job_id"] == out["job_id"]


def test_task_default_for_rlhf_and_explicit(deps: RunDeps, tracker: Tracker) -> None:
    _, out = run(deps, OPSD)
    assert tags_of(tracker, out["parent_run_id"])["cxv.task"] == "3.1"
    _, out = run(deps, task="2.9")
    assert tags_of(tracker, out["child_run_id"])["cxv.task"] == "2.9"
    assert "cxv.session" not in tags_of(tracker, out["parent_run_id"])


def test_submit_failure_ends_runs_failed(deps: RunDeps, tracker: Tracker) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise OSError("spool full")

    deps.queue.submit = boom  # type: ignore[method-assign]
    code, out = run(deps)
    assert code == 1 and "spool full" in out["error"]
    runs = tracker.client.search_runs([tracker.experiment_id()], max_results=100)
    train = [r for r in runs if r.data.tags.get("cxv.kind", "").startswith("train")]
    assert len(train) == 2 and all(r.info.status == "FAILED" for r in train)


# --- unapproved (experiment-only) -------------------------------------------------------------


def test_allow_unapproved_tags_runs_and_records(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    del hub.tags["v1-approved"]
    hub.dataset_files["manifest.json"] = json.dumps({"partial": True})
    assert run(deps)[0] == 3
    code, out = run(deps, allow_unapproved=True)
    assert code == 0 and out["experiment_only"] is True
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert t["cxv.experiment_only"] == "true" and t["cxv.dataset_approved"] == "false"
        assert t["cxv.dataset_partial"] == "true"
    assert state_of(deps, out["run_id"])["experiment_only"] is True


@pytest.mark.parametrize(
    ("manifest", "want"),
    [
        ({"build": {"partial": True}}, "true"),  # PARTIAL v1 layout (cxv data build)
        ({"build": {"partial": False}}, "false"),
        ({"partial": False, "build": {"partial": True}}, "true"),
        ({"partial": True, "build": {"partial": False}}, "true"),
        ({"build": {"partial": None}}, None),
        ({"build": "x"}, None),
    ],
)
def test_partial_flag_read_from_manifest_build(
    deps: RunDeps, hub: FakeHub, tracker: Tracker, manifest: dict[str, Any], want: str | None
) -> None:
    del hub.tags["v1-approved"]
    hub.dataset_files["manifest.json"] = json.dumps(manifest)
    code, out = run(deps, allow_unapproved=True)
    assert code == 0
    assert tags_of(tracker, out["parent_run_id"]).get("cxv.dataset_partial") == want


def test_unapproved_partial_unknown_has_no_partial_tag(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    del hub.tags["v1-approved"]
    _, out = run(deps, allow_unapproved=True)
    t = tags_of(tracker, out["parent_run_id"])
    assert t["cxv.experiment_only"] == "true" and "cxv.dataset_partial" not in t


def test_allow_unapproved_still_needs_vn(deps: RunDeps, hub: FakeHub) -> None:
    hub.tags.clear()
    assert run(deps, allow_unapproved=True)[0] == 3


def test_pushed_lineage_records_experiment_only(deps: RunDeps, hub: FakeHub) -> None:
    del hub.tags["v1-approved"]
    _, out = run(deps, allow_unapproved=True)
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    complete_job(deps, run_dir, out["job_id"])
    assert tr.finish_train(deps, out["run_id"], lambda _m: None)[0] == 0
    pushed = json.loads(hub.uploads[0]["files"]["lineage.json"])  # type: ignore[index]
    assert pushed["experiment_only"] is True and pushed["dataset_approved"] is False


# --- finish -----------------------------------------------------------------------------------


def finish(deps: RunDeps, run_id: str) -> tuple[int, dict[str, Any]]:
    code, out = tr.finish_train(deps, run_id, lambda _m: None)
    assert SECRET not in json.dumps(out)
    return code, out


def test_finish_done_logs_pushes_and_is_idempotent(
    deps: RunDeps, tracker: Tracker, hub: FakeHub
) -> None:
    _, sub = run(deps, session="s1")
    run_id, parent = sub["run_id"], sub["parent_run_id"]
    assert finish(deps, run_id)[0] == 1  # still queued
    assert run_status(tracker, parent) == "RUNNING"
    run_dir = deps.settings.cxv_runs_dir / run_id
    complete_job(deps, run_dir, sub["job_id"])
    code, out = finish(deps, run_id)
    assert code == 0 and out["status"] == "finished"
    assert out["parent_run_id"] == parent and out["child_run_id"] == sub["child_run_id"]
    ref = f"runs/{run_id}@{PUSH_SHA}"
    assert out["adapter_ref"] == ref and tags_of(tracker, parent)["cxv.adapter_ref"] == ref
    metrics = tracker.client.get_run(parent).data.metrics
    assert metrics["train.global_step"] == 20
    assert metrics["train.final_loss"] == 1.5 and metrics["train.final_eval_loss"] == 1.4
    assert metrics["train.gpu_mem_peak_gib"] == pytest.approx(12.3)
    assert metrics["train.wall_time_s"] == 60 and metrics["train.queue_wait_s"] == 10
    assert metrics["host.mem_peak_used_gb"] == 50 and metrics["host.mem_min_available_gb"] == 20
    assert "train.best_metric" not in metrics
    arts = {a.path for a in tracker.client.list_artifacts(parent)}
    assert {"train_result.json", "log_history.json"} <= arts
    assert run_status(tracker, parent) == "FINISHED"
    (up,) = hub.uploads
    assert up["repo"] == "acme/cx-voice-qwen35-4b" and up["path"] == f"runs/{run_id}"
    assert set(up["files"]) == {  # type: ignore[arg-type]
        "adapter_model.safetensors",
        "adapter_config.json",
        "trainer_state.json",
        "lineage.json",
        "resolved.yaml",
        "README.md",
    }
    assert "/hf-cache/" not in up["files"]["README.md"]  # type: ignore[index]
    assert "/hf-cache/" not in up["files"]["adapter_config.json"]  # type: ignore[index]
    assert state_of(deps, run_id)["adapter_ref"] == ref
    code2, again = finish(deps, run_id)  # idempotent
    assert code2 == 0 and again["already_finished"] and len(hub.uploads) == 1
    assert again["adapter_ref"] == ref


def test_finish_no_push(deps: RunDeps, tracker: Tracker, hub: FakeHub) -> None:
    _, sub = run(deps, push=False, max_steps=20)
    complete_job(deps, deps.settings.cxv_runs_dir / sub["run_id"], sub["job_id"])
    code, out = finish(deps, sub["run_id"])
    assert code == 0 and out["adapter_ref"] is None and hub.uploads == []
    assert run_status(tracker, sub["parent_run_id"]) == "FINISHED"


@pytest.mark.parametrize(("status", "mlflow"), [(FAILED, "FAILED"), (CANCELLED, "KILLED")])
def test_finish_failed_or_cancelled(
    deps: RunDeps, tracker: Tracker, hub: FakeHub, status: str, mlflow: str
) -> None:
    _, sub = run(deps)
    complete_job(deps, deps.settings.cxv_runs_dir / sub["run_id"], sub["job_id"], status)
    code, out = finish(deps, sub["run_id"])
    assert (
        code == 1
        and out["status"] == status
        and run_status(tracker, sub["parent_run_id"]) == mlflow
    )
    assert hub.uploads == [] and finish(deps, sub["run_id"])[0] == 1


def test_finish_done_without_output_fails_parent(deps: RunDeps, tracker: Tracker) -> None:
    _, sub = run(deps)
    complete_job(
        deps, deps.settings.cxv_runs_dir / sub["run_id"], sub["job_id"], write_output=False
    )
    code, _ = finish(deps, sub["run_id"])
    assert code == 3 and run_status(tracker, sub["parent_run_id"]) == "FAILED"


def test_finish_unknown_run(deps: RunDeps) -> None:
    assert finish(deps, "sft-20260101T000000Z-abcdef")[0] == 3
    assert finish(deps, "../x")[0] == 3


# --- wait -------------------------------------------------------------------------------------


def test_wait_polls_then_finishes(deps: RunDeps, tracker: Tracker) -> None:
    calls: list[float] = []
    messages: list[str] = []

    def sleep(s: float) -> None:
        calls.append(s)
        if len(calls) == 2:
            (job,) = deps.queue.list()
            complete_job(deps, Path(job.command[2]).parent, job.job_id)

    deps.sleep = sleep
    code, out = tr.run_train(deps, RunOptions(SFT, "v1"), messages.append)
    assert code == 0 and out["status"] == "finished" and len(calls) == 2
    assert out["adapter_ref"].endswith(PUSH_SHA)
    assert "queued" in " ".join(messages)


def test_wait_ctrl_c_leaves_job_alone(deps: RunDeps, tracker: Tracker) -> None:
    def sleep(_s: float) -> None:
        raise KeyboardInterrupt

    deps.sleep = sleep
    code, out = tr.run_train(deps, RunOptions(SFT, "v1"), lambda _m: None)
    assert code == 1 and out["status"] == "interrupted"
    assert f"cxv train finish {out['run_id']}" in out["hint"]
    (job,) = deps.queue.list()
    assert job.status == "queued"


# --- helpers ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expect"),
    [
        ("12.3GiB", 12.3),
        (4, 4.0),
        ({"device:0": "1.00GiB", "device:1": "3.5GiB"}, 3.5),
        ("512MiB", 0.5),
        ("lots", None),
        (None, None),
        (True, None),
    ],
)
def test_parse_gib(value: object, expect: float | None) -> None:
    got = tr.parse_gib(value)
    assert got == pytest.approx(expect) if expect is not None else got is None


def test_stage_push_copies_when_link_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "checkpoint-1"
    ckpt.mkdir()
    (ckpt / "adapter_model.safetensors").write_text("w")
    (ckpt / "optimizer.pt").write_text("o")
    (tmp_path / "lineage.json").write_text("{}")
    (tmp_path / "resolved.yaml").write_text("model: Qwen/Qwen3.5-4B")

    def no_link(*_a: object, **_k: object) -> None:
        raise OSError("cross-device")

    monkeypatch.setattr(tr.os, "link", no_link)
    push = tr.stage_push(ckpt, tmp_path)
    assert sorted(p.name for p in push.iterdir()) == [
        "README.md",
        "adapter_model.safetensors",
        "lineage.json",
        "resolved.yaml",
    ]


CONTAINER_BASE = (
    "/hf-cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
)


@pytest.mark.parametrize("experiment_only", [True, False])
def test_stage_push_hub_safe_metadata_keeps_checkpoint(
    tmp_path: Path, experiment_only: bool
) -> None:
    """PEFT writes the container's cache path as base_model; the Hub refuses that README."""
    ckpt = tmp_path / "checkpoint-1200"
    ckpt.mkdir()
    peft_readme = f"---\nbase_model: {CONTAINER_BASE}\nlibrary_name: peft\n---\n# Model Card\n"
    (ckpt / "README.md").write_text(peft_readme)
    cfg = {"base_model_name_or_path": CONTAINER_BASE, "r": 64}
    (ckpt / "adapter_config.json").write_text(json.dumps(cfg))
    (ckpt / "adapter_model.safetensors").write_text("w")
    (tmp_path / "lineage.json").write_text(json.dumps({"experiment_only": experiment_only}))
    (tmp_path / "resolved.yaml").write_text("model: Qwen/Qwen3.5-4B\nmodel_revision: abc\n")
    push = tr.stage_push(ckpt, tmp_path)

    card = (push / "README.md").read_text()
    front = yaml.safe_load(card.split("---")[1])
    assert front["base_model"] == "Qwen/Qwen3.5-4B"
    assert "/hf-cache" not in card
    assert ("experiment-only" in front["tags"]) is experiment_only
    assert ("never promotable" in card) is experiment_only
    pushed_cfg = json.loads((push / "adapter_config.json").read_text())
    assert pushed_cfg == {"base_model_name_or_path": "Qwen/Qwen3.5-4B", "r": 64, "revision": "abc"}
    # the checkpoint (hardlinked into push/) is untouched
    assert (ckpt / "README.md").read_text() == peft_readme
    assert json.loads((ckpt / "adapter_config.json").read_text()) == cfg
    assert (push / "adapter_model.safetensors").samefile(ckpt / "adapter_model.safetensors")


PEFT_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "peft_checkpoint"


def test_stage_push_real_peft_checkpoint_metadata(tmp_path: Path) -> None:
    """Regression (pilot A, sft-20261211T104452Z-13e36f): the README.md and adapter_config.json
    PEFT wrote in the swift container name the local HF cache path, which the Hub refused."""
    ckpt = tmp_path / "checkpoint-1200"
    shutil.copytree(PEFT_FIXTURE, ckpt)
    (ckpt / "adapter_model.safetensors").write_text("w")
    assert "/hf-cache/" in (ckpt / "README.md").read_text()  # the fixture is the failing case
    (tmp_path / "lineage.json").write_text(json.dumps({"experiment_only": True}))
    (tmp_path / "resolved.yaml").write_text(
        "model: Qwen/Qwen3.5-4B\nmodel_revision: 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a\n"
    )
    push = tr.stage_push(ckpt, tmp_path)
    for name in ("README.md", "adapter_config.json"):
        text = (push / name).read_text()
        assert "/hf-cache/" not in text and "snapshots/" not in text, name
    front = yaml.safe_load((push / "README.md").read_text().split("---")[1])
    assert front["base_model"] == "Qwen/Qwen3.5-4B"  # the Hub validates this as a model id
    pushed = json.loads((push / "adapter_config.json").read_text())
    original = json.loads((ckpt / "adapter_config.json").read_text())
    assert pushed["base_model_name_or_path"] == "Qwen/Qwen3.5-4B"
    assert pushed["revision"] == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    changed = {"base_model_name_or_path", "revision"}
    assert {k: v for k, v in pushed.items() if k not in changed} == {
        k: v for k, v in original.items() if k not in changed
    }


# --- review fixes -----------------------------------------------------------------------------

ADAPTER_LINEAGE = "runs/sft-prev/lineage.json"


def test_start_adapter_recorded_everywhere(deps: RunDeps, tracker: Tracker, hub: FakeHub) -> None:
    code, out = run(deps, OPSD, adapter="runs/sft-prev")
    assert code == 0
    t = tags_of(tracker, out["parent_run_id"])
    sha = hub.branches["main"]
    assert t["cxv.start_adapter_ref"] == f"runs/sft-prev@{sha}"
    assert t["cxv.start_adapter_repo"] == "acme/cx-voice-qwen35-4b"
    assert "cxv.experiment_only" not in t and t["cxv.dataset_approved"] == "true"
    want = {"repo": "acme/cx-voice-qwen35-4b", "path": "runs/sft-prev", "revision": "main"}
    state = state_of(deps, out["run_id"])
    assert state["start_adapter"] == {**want, "sha": sha}
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    assert json.loads((run_dir / "lineage.json").read_text())["start_adapter"]["sha"] == sha


@pytest.mark.parametrize(
    "lineage",
    [
        None,  # missing file: fail closed
        "not json",
        {"dataset_approved": False},
        {"dataset_approved": True, "experiment_only": True},
        {"dataset_approved": True, "dataset_partial": True},
        {},
    ],
)
def test_dirty_start_adapter_taints_an_approved_dataset(
    deps: RunDeps, tracker: Tracker, hub: FakeHub, lineage: Any
) -> None:
    if lineage is None:
        del hub.model_files[ADAPTER_LINEAGE]
    else:
        hub.model_files[ADAPTER_LINEAGE] = (
            lineage if isinstance(lineage, str) else json.dumps(lineage)
        )
    code, out = run(deps, OPSD, adapter="runs/sft-prev")
    assert code == 0 and out["experiment_only"] is True and out["dataset_approved"] is False
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert t["cxv.experiment_only"] == "true" and t["cxv.dataset_approved"] == "false"
        assert t["cxv.experiment_only_reason"] == "start_adapter"
    if isinstance(lineage, dict) and lineage.get("dataset_partial"):
        assert tags_of(tracker, out["parent_run_id"])["cxv.dataset_partial"] == "true"


def test_unapproved_flag_reason_and_true_state(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    code, out = run(deps, allow_unapproved=True)  # the dataset IS approved; the flag still taints
    t = tags_of(tracker, out["parent_run_id"])
    assert code == 0 and t["cxv.experiment_only"] == "true"
    assert t["cxv.experiment_only_reason"] == "flag"
    del hub.tags["v1-approved"]
    _, out = run(deps, allow_unapproved=True)
    t = tags_of(tracker, out["parent_run_id"])
    assert t["cxv.experiment_only_reason"] == "unapproved_dataset"
    assert t["cxv.dataset_approved"] == "false"


def test_dataset_config_hash_tag_and_variant_data_config(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    hub.dataset_files["manifest.json"] = json.dumps({"config_hash": "abc123def456"})
    _, plain = run(deps)
    assert tags_of(tracker, plain["parent_run_id"])["cxv.dataset_config_hash"] == "abc123def456"
    _, grounded = run(deps, SFT_G, dry_run=True)
    env = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-test"}
    resolved = yaml.safe_load(Path(grounded["resolved"]).read_text())
    expect = run_config_hash(
        resolved,
        load_data_config(REPO / "configs/data/b2b-grounded.yaml", env=env),
        load_gates(REPO / "configs/gates/thresholds.yaml", env=env),
    )
    assert grounded["config_hash"] == expect


def _manifest_hash(path: Path) -> str:
    from cx_voice.data.format import data_config_hash

    env = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-test"}
    return data_config_hash(load_data_config(path, env=env))


def _expect_hash(resolved_path: str, data_config: Path) -> str:
    env = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-test"}
    return run_config_hash(
        yaml.safe_load(Path(resolved_path).read_text()),
        load_data_config(data_config, env=env),
        load_gates(REPO / "configs/gates/thresholds.yaml", env=env),
    )


def test_config_hash_covers_the_data_config_that_built_the_dataset(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    # task 1.6 regression: a plain run on a dataset built by a non-default config (v3k)
    # hashed the default config; it must hash the config whose data_config_hash is the manifest's
    built_by = REPO / "configs/data/b2b-grounded.yaml"
    hub.dataset_files["manifest.json"] = json.dumps({"config_hash": _manifest_hash(built_by)})
    _, out = run(deps)
    assert out["data_config"] == "configs/data/b2b-grounded.yaml"
    assert out["data_config_matched"] is True
    assert out["config_hash"] == _expect_hash(out["resolved"], built_by)
    assert out["config_hash"] != _expect_hash(out["resolved"], DEFAULT_CONFIG)
    tags = tags_of(tracker, out["parent_run_id"])
    assert tags["cxv.data_config"] == "configs/data/b2b-grounded.yaml"
    assert tags["cxv.data_config_matched"] == "true"
    lineage = json.loads((Path(out["run_dir"]) / "lineage.json").read_text())
    assert lineage["data_config"] == "configs/data/b2b-grounded.yaml"
    assert lineage["config_hash"] == out["config_hash"]


def test_config_hash_prefers_the_variant_default_when_it_built_the_dataset(
    deps: RunDeps, hub: FakeHub
) -> None:
    hub.dataset_files["manifest.json"] = json.dumps({"config_hash": _manifest_hash(DEFAULT_CONFIG)})
    _, out = run(deps, dry_run=True)
    assert out["data_config"] == "configs/data/b2b-support.yaml"
    assert out["data_config_matched"] is True
    assert out["config_hash"] == _expect_hash(out["resolved"], DEFAULT_CONFIG)


def test_config_hash_falls_back_to_the_variant_default_without_a_match(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    hub.dataset_files["manifest.json"] = json.dumps({"config_hash": "000000000000"})
    logs: list[str] = []
    _, out = tr.run_train(deps, RunOptions(SFT, "v1", wait=False), logs.append)
    assert out["data_config"] == "configs/data/b2b-support.yaml"
    assert out["data_config_matched"] is False
    assert out["config_hash"] == _expect_hash(out["resolved"], DEFAULT_CONFIG)
    assert tags_of(tracker, out["parent_run_id"])["cxv.data_config_matched"] == "false"
    assert any("000000000000" in m and "no data config" in m for m in logs)


def test_finish_refuses_without_final_summary(deps: RunDeps, tracker: Tracker) -> None:
    _, sub = run(deps)
    run_dir = deps.settings.cxv_runs_dir / sub["run_id"]
    complete_job(deps, run_dir, sub["job_id"])
    (run_dir / "output" / "logging.jsonl").write_text('{"loss": 1.0, "global_step": 5}\n')
    code, out = finish(deps, sub["run_id"])
    assert code == 3 and "final summary" in out["error"]
    assert run_status(tracker, sub["parent_run_id"]) == "FAILED"


def test_finish_keeps_the_checkpoint_with_the_lowest_validation_loss(
    deps: RunDeps, tracker: Tracker, hub: FakeHub
) -> None:
    _, sub = run(deps)
    run_id = sub["run_id"]
    run_dir = deps.settings.cxv_runs_dir / run_id
    complete_job(deps, run_dir, sub["job_id"])
    out_dir = run_dir / "output"
    shutil.copytree(out_dir / "checkpoint-20", out_dir / "checkpoint-10")
    (out_dir / "checkpoint-10" / "adapter_model.safetensors").write_text("best")
    log = out_dir / "logging.jsonl"
    rec = json.loads(log.read_text().splitlines()[-1])
    rec["best_model_checkpoint"] = f"/container/only/{run_id}/output/checkpoint-10"
    log.write_text(json.dumps(rec) + "\n")
    code, out = finish(deps, run_id)
    assert code == 0 and out["checkpoint"] == "checkpoint-10"
    assert hub.uploads[0]["files"]["adapter_model.safetensors"] == "best"  # type: ignore[index]
    assert tags_of(tracker, sub["parent_run_id"])["cxv.final_checkpoint"] == "checkpoint-10"
    # the evaluations read the same checkpoint
    assert find_adapter(run_dir, None).name == "checkpoint-10"
    # and refuse, never fall back to another one, when its folder is gone
    shutil.rmtree(out_dir / "checkpoint-10")
    with pytest.raises(tr.Refused, match="checkpoint-10"):
        find_adapter(run_dir, None)


@pytest.mark.parametrize("done", [{"finished": True}, {"adapter_ref": "runs/x@abc"}])
def test_run_pushed_before_the_best_checkpoint_rule_keeps_its_last(
    deps: RunDeps, done: dict[str, Any]
) -> None:
    _, sub = run(deps)
    run_dir = deps.settings.cxv_runs_dir / sub["run_id"]
    complete_job(deps, run_dir, sub["job_id"])
    out_dir = run_dir / "output"
    (out_dir / "checkpoint-10").mkdir()
    rec = json.loads((out_dir / "logging.jsonl").read_text().splitlines()[-1])
    rec["best_model_checkpoint"] = str(out_dir / "checkpoint-10")
    assert tr.find_checkpoint(run_dir, rec).name == "checkpoint-10"  # not finished yet
    state = state_of(deps, sub["run_id"])
    del state["checkpoint"]
    (run_dir / "train_run.json").write_text(json.dumps({**state, **done}))
    assert tr.find_checkpoint(run_dir, rec).name == "checkpoint-20"


@pytest.mark.parametrize("key", ["last_model_checkpoint", "best_model_checkpoint"])
def test_finish_refuses_missing_named_checkpoint(deps: RunDeps, key: str) -> None:
    _, sub = run(deps)
    run_dir = deps.settings.cxv_runs_dir / sub["run_id"]
    complete_job(deps, run_dir, sub["job_id"])
    log = run_dir / "output" / "logging.jsonl"
    rec = json.loads(log.read_text().splitlines()[-1])
    log.write_text(json.dumps({**rec, key: str(run_dir / "output/nope")}))
    code, out = finish(deps, sub["run_id"])
    assert code == 3 and key in out["error"]


def test_finish_retry_sets_the_checkpoint_tag_a_failed_call_missed(
    deps: RunDeps, tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, sub = run(deps)
    complete_job(deps, deps.settings.cxv_runs_dir / sub["run_id"], sub["job_id"])
    with monkeypatch.context() as m:

        def down(*_a: Any, **_k: Any) -> None:
            raise OSError("mlflow down")

        m.setattr(tracker, "set_tags", down)
        assert finish(deps, sub["run_id"])[0] == 1
    assert finish(deps, sub["run_id"])[0] == 0
    assert tags_of(tracker, sub["parent_run_id"])["cxv.final_checkpoint"] == "checkpoint-20"


def _two_checkpoints(deps: RunDeps, sub: dict[str, Any]) -> Path:
    """The run's job done, with checkpoint-10 next to the final checkpoint-20."""
    run_dir = deps.settings.cxv_runs_dir / sub["run_id"]
    complete_job(deps, run_dir, sub["job_id"])
    out = run_dir / "output"
    shutil.copytree(out / "checkpoint-20", out / "checkpoint-10")
    (out / "checkpoint-10" / "adapter_model.safetensors").write_text("ten")
    return run_dir


def finish_with(deps: RunDeps, run_id: str, name: str) -> tuple[int, dict[str, Any]]:
    return tr.finish_train(deps, run_id, lambda _m: None, name)


def test_finish_keeps_the_chosen_checkpoint(deps: RunDeps, hub: FakeHub) -> None:
    _, sub = run(deps)
    assert finish_with(deps, sub["run_id"], "checkpoint-10")[1]["status"] == "not_finished"
    run_dir = _two_checkpoints(deps, sub)
    code, out = finish_with(deps, sub["run_id"], "checkpoint-10")
    assert code == 0 and out["checkpoint"] == "checkpoint-10"
    assert hub.uploads[0]["files"]["adapter_model.safetensors"] == "ten"  # type: ignore[index]
    assert find_adapter(run_dir, None).name == "checkpoint-10"


def test_finish_replaces_the_pushed_checkpoint(
    deps: RunDeps, tracker: Tracker, hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, sub = run(deps)
    run_id = sub["run_id"]
    run_dir = _two_checkpoints(deps, sub)
    assert finish(deps, run_id)[1]["checkpoint"] == "checkpoint-20"
    assert finish_with(deps, run_id, "checkpoint-20")[1]["already_finished"]  # no second push
    assert len(hub.uploads) == 1
    with monkeypatch.context() as m:

        def down(*_a: Any, **_k: Any) -> str:
            raise OSError("hub down")

        m.setattr(hub, "upload_folder", down)
        assert finish_with(deps, run_id, "checkpoint-10")[0] == 1
    state = state_of(deps, run_id)
    assert not state["finished"] and state["adapter_ref"] is None  # the gate refuses it now
    code, out = finish(deps, run_id)  # a plain retry completes the choice
    assert code == 0 and out["checkpoint"] == "checkpoint-10" and len(hub.uploads) == 2
    assert hub.uploads[1]["files"]["adapter_model.safetensors"] == "ten"  # type: ignore[index]
    assert tags_of(tracker, sub["parent_run_id"])["cxv.final_checkpoint"] == "checkpoint-10"
    assert run_status(tracker, sub["parent_run_id"]) == "FINISHED"
    assert find_adapter(run_dir, None).name == "checkpoint-10"


def test_replacing_retry_repairs_the_adapter_tag(
    deps: RunDeps, tracker: Tracker, hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, sub = run(deps)
    run_id, parent = sub["run_id"], sub["parent_run_id"]
    _two_checkpoints(deps, sub)
    finish(deps, run_id)
    tracker.set_tags(parent, {"cxv.adapter_ref": "runs/old@rev"})  # the fake Hub reuses one sha
    with monkeypatch.context() as m:

        def down(*_a: Any, **_k: Any) -> None:
            raise OSError("mlflow down")

        m.setattr(tracker, "set_tags", down)
        assert finish_with(deps, run_id, "checkpoint-10")[0] == 1
    tags = tags_of(tracker, parent)  # both still name the old one
    assert tags["cxv.final_checkpoint"] == "checkpoint-20"
    assert tags["cxv.adapter_ref"] == "runs/old@rev"
    assert finish(deps, run_id)[0] == 0 and len(hub.uploads) == 2
    tags = tags_of(tracker, parent)
    assert tags["cxv.final_checkpoint"] == "checkpoint-10"
    assert tags["cxv.adapter_ref"] == state_of(deps, run_id)["adapter_ref"] != "runs/old@rev"


def test_another_checkpoint_can_be_chosen_when_the_current_is_gone(deps: RunDeps) -> None:
    _, sub = run(deps)
    run_dir = _two_checkpoints(deps, sub)
    finish(deps, sub["run_id"])
    shutil.rmtree(run_dir / "output" / "checkpoint-20")
    code, out = finish_with(deps, sub["run_id"], "checkpoint-10")
    assert code == 0 and out["checkpoint"] == "checkpoint-10"


@pytest.mark.parametrize("name", ["checkpoint-99", "../x", "checkpoint-10/.."])
def test_finish_refuses_a_checkpoint_that_does_not_exist(deps: RunDeps, name: str) -> None:
    _, sub = run(deps)
    _two_checkpoints(deps, sub)
    assert finish(deps, sub["run_id"])[0] == 0
    code, out = finish_with(deps, sub["run_id"], name)
    assert code == 3 and "no checkpoint" in out["error"]
    assert state_of(deps, sub["run_id"])["finished"]


@pytest.mark.parametrize(
    ("stored", "refused"),
    [
        ("{run}/generate", True),
        ("{run}/safety", True),
        ("eval-ifeval/{run}", True),
        ("eval-select/sel-abc/{run}", True),
        ("eval-select/sel-abc/{run}@t0.7-p0.9-s42", True),
        ("eval-select/sel-abc/select-{run}-vs-human@gold-v1.json", True),
        ("eval-select/sel-abc/select-sft-other-vs-{run}.json", True),
        ("eval-select/sel-abc/select-{run}@checkpoint-10-vs-{run}.json", True),
        ("eval-select/sel-abc/select-{run}@checkpoint-10-vs-human@gold-v1.json", False),
        ("eval-select/sel-abc/{run}@checkpoint-10", False),
        ("{run}/generate-checkpoint-10", False),
    ],
)
@pytest.mark.parametrize("finished", [True, False])
def test_finish_keeps_an_evaluated_checkpoint(
    deps: RunDeps, stored: str, refused: bool, finished: bool
) -> None:
    _, sub = run(deps)
    _two_checkpoints(deps, sub)
    if finished:
        assert finish(deps, sub["run_id"])[0] == 0
    (deps.settings.cxv_runs_dir / stored.format(run=sub["run_id"])).mkdir(parents=True)
    code, out = finish_with(deps, sub["run_id"], "checkpoint-10")
    assert (code == 3 and "already evaluated" in out["error"]) if refused else code == 0


def test_gpu_memory_falls_back_to_log_history() -> None:
    from cx_voice.ops.queue import Job

    rec = {"memory": None, "log_history": [{"memory(GiB)": 10.5}, {"memory(GiB)": 14.0}]}
    assert tr.train_metrics(rec, Job("j", ["x"]))["train.gpu_mem_peak_gib"] == 14.0
    assert tr.train_metrics({"memory": 7.25}, Job("j", ["x"]))["train.gpu_mem_peak_gib"] == 7.25


def test_failed_job_logs_partial_history_and_timing(deps: RunDeps, tracker: Tracker) -> None:
    _, sub = run(deps)
    run_dir = deps.settings.cxv_runs_dir / sub["run_id"]
    (run_dir / "output").mkdir()
    (run_dir / "output" / "logging.jsonl").write_text('{"loss": 2.0, "global_step": 1}\n')
    complete_job(deps, run_dir, sub["job_id"], FAILED)
    assert finish(deps, sub["run_id"])[0] == 1
    parent = sub["parent_run_id"]
    assert tracker.client.get_run(parent).data.metrics["train.wall_time_s"] == 60
    assert "log_history.json" in {a.path for a in tracker.client.list_artifacts(parent)}
    assert run_status(tracker, parent) == "FAILED"


def test_context_env_default_and_explicit_override(
    deps: RunDeps, tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CXV_SESSION", "env-session")
    monkeypatch.setenv("CXV_TASK", "9.9")
    monkeypatch.setenv("CXV_PR", "1")
    _, out = run(deps)  # defaults come from the environment
    job = deps.queue.status(out["job_id"])
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert (t["cxv.session"], t["cxv.task"], t["cxv.pr"]) == ("env-session", "9.9", "1")
    assert (job.env["CXV_SESSION"], job.env["CXV_TASK"], job.env["CXV_PR"]) == (
        "env-session",
        "9.9",
        "1",
    )
    _, out = run(deps, session="mine", task="2.1", pr="66")  # explicit values win
    job = deps.queue.status(out["job_id"])
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert (t["cxv.session"], t["cxv.task"], t["cxv.pr"]) == ("mine", "2.1", "66")
    assert (job.env["CXV_SESSION"], job.env["CXV_TASK"], job.env["CXV_PR"]) == ("mine", "2.1", "66")
    assert job.env["MLFLOW_RUN_ID"] == out["child_run_id"]
    assert job.env["CXV_PARENT_RUN_ID"] == out["parent_run_id"]


@pytest.mark.parametrize(
    "ref", ["../x", "runs/../x", "/runs/x", "runs//x", "runs/./x", "runs/x/", "@main", "."]
)
def test_adapter_path_traversal_refused(deps: RunDeps, ref: str) -> None:
    code, out = run(deps, OPSD, adapter=ref, dry_run=True)
    assert code == 3 and "relative" in out["error"]
    assert not list(deps.settings.cxv_runs_dir.glob("*"))


# --- --val-subset -----------------------------------------------------------------------------


def val_rows(n: int, with_ids: bool = True) -> str:
    rows = [({"id": f"r{i}"} if with_ids else {}) | {"messages": []} for i in range(n)]
    return "".join(json.dumps(r) + "\n" for r in rows)


def seeded(tmp_path: Path, seed: int) -> Path:
    cfg = yaml.safe_load(SFT.read_text())
    cfg["seed"] = seed
    path = tmp_path / f"sft-seed{seed}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def subset_ids(deps: RunDeps, out: dict[str, Any]) -> list[str]:
    doc = json.loads(
        (deps.settings.cxv_runs_dir / out["run_id"] / "val_subset_ids.json").read_text()
    )
    ids: list[str] = doc["ids"]
    return ids


def test_val_subset_injected_deterministic_and_recorded(
    deps: RunDeps, hub: FakeHub, tracker: Tracker, tmp_path: Path
) -> None:
    hub.dataset_files["sft/test.jsonl"] = val_rows(50)
    code, a = run(deps, val_subset=8)
    _, b = run(deps, val_subset=8)
    assert code == 0 and a["val_subset"]["rows_selected"] == 8
    ids = subset_ids(deps, a)
    assert ids == subset_ids(deps, b) and len(set(ids)) == 8
    assert ids == sorted(ids, key=lambda i: int(i[1:]))  # file order
    run_dir = deps.settings.cxv_runs_dir / a["run_id"]
    path = run_dir / "inputs/data/sft/test-subset-8.jsonl"
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    assert resolved["val_dataset"] == [str(path)]
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    assert [r["id"] for r in rows] == ids
    rec = a["val_subset"]
    seed = load_yaml(SFT)["seed"]
    assert (rec["n"], rec["seed"], rec["source_file"], rec["rows_total"]) == (
        8, seed, "sft/test.jsonl", 50
    )  # fmt: skip
    import hashlib

    assert rec["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert state_of(deps, a["run_id"])["val_subset"] == rec
    assert tags_of(tracker, a["parent_run_id"])["cxv.val_subset"] == "8"
    arts = {x.path for x in tracker.client.list_artifacts(a["parent_run_id"])}
    assert "val_subset_ids.json" in arts


def test_val_subset_different_seed_different_rows(
    deps: RunDeps, hub: FakeHub, tmp_path: Path
) -> None:
    hub.dataset_files["sft/test.jsonl"] = val_rows(200)
    _, a = run(deps, seeded(tmp_path, 1), val_subset=10, dry_run=True)
    _, b = run(deps, seeded(tmp_path, 2), val_subset=10, dry_run=True)
    assert subset_ids(deps, a) != subset_ids(deps, b)


def test_val_subset_at_least_rows_uses_whole_file(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/test.jsonl"] = val_rows(5)
    _, out = run(deps, dry_run=True, val_subset=5)
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    assert resolved["val_dataset"][0].endswith("sft/test.jsonl")
    assert out["val_subset"]["whole_file"] is True and "the whole sft/test.jsonl" in out["val_note"]
    assert len(subset_ids(deps, out)) == 5


def test_val_subset_row_without_id_uses_line_index(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/test.jsonl"] = val_rows(6, with_ids=False)
    _, out = run(deps, dry_run=True, val_subset=6)
    assert subset_ids(deps, out) == [f"#{i}" for i in range(6)]


def test_val_subset_without_val_file_is_ignored_with_note(deps: RunDeps) -> None:
    code, out = run(deps, OPSD, dry_run=True, val_subset=4)  # OPSD has no val file
    assert code == 0 and out["val_subset"] is None and "ignored" in out["val_note"]
    assert "val_dataset" not in yaml.safe_load(Path(out["resolved"]).read_text())


def test_val_subset_must_be_positive(deps: RunDeps) -> None:
    # The Typer option has min=1, so this guard is only reachable through the library API.
    assert run(deps, val_subset=0)[0] == 3


def test_val_subset_grounded_variant(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["grounded/sft/test.jsonl"] = val_rows(20)
    _, out = run(deps, SFT_G, dry_run=True, val_subset=4)
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    assert resolved["val_dataset"][0].endswith("grounded/sft/test-subset-4.jsonl")
    assert out["val_subset"]["source_file"] == "grounded/sft/test.jsonl"
    assert out["val_subset"]["rows_total"] == 20 and len(subset_ids(deps, out)) == 4


def test_val_subset_on_legacy_dev_file(deps: RunDeps, hub: FakeHub, tracker: Tracker) -> None:
    del hub.dataset_files["sft/test.jsonl"]
    hub.dataset_files["sft/dev.jsonl"] = val_rows(30)
    code, out = run(deps, val_subset=8)
    assert code == 0
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    path = run_dir / "inputs/data/sft/dev-subset-8.jsonl"
    assert yaml.safe_load((run_dir / "resolved.yaml").read_text())["val_dataset"] == [str(path)]
    assert out["val_subset"]["source_file"] == "sft/dev.jsonl"
    assert out["val_file"] == "sft/dev.jsonl" and out["val_legacy_split"] is True
    assert "predates task 1.6" in out["val_note"]  # no subset note when N < rows
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert t["cxv.val_file"] == "sft/dev.jsonl" and t["cxv.val_legacy_split"] == "true"
    assert tags_of(tracker, out["parent_run_id"])["cxv.val_subset"] == "8"


def test_val_note_combines_legacy_and_whole_file_notes(deps: RunDeps, hub: FakeHub) -> None:
    del hub.dataset_files["sft/test.jsonl"]
    hub.dataset_files["sft/dev.jsonl"] = val_rows(3)
    _, out = run(deps, dry_run=True, val_subset=10)
    assert "predates task 1.6" in out["val_note"] and "the whole sft/dev.jsonl" in out["val_note"]


def test_val_note_combines_missing_val_and_ignored_subset(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/test.jsonl"] = ""
    _, out = run(deps, dry_run=True, val_subset=4)
    assert "sft/test.jsonl" in out["val_note"] and "--val-subset ignored" in out["val_note"]
    assert out["val_subset"] is None


def test_pushed_lineage_records_val_subset_and_val_file(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/test.jsonl"] = val_rows(30)
    _, out = run(deps, val_subset=8)
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    complete_job(deps, run_dir, out["job_id"])
    assert tr.finish_train(deps, out["run_id"], lambda _m: None)[0] == 0
    pushed = json.loads(hub.uploads[0]["files"]["lineage.json"])  # type: ignore[index]
    assert pushed["val_file"] == "sft/test.jsonl" and pushed["val_legacy_split"] is False
    assert pushed["val_subset"] == {
        k: out["val_subset"][k] for k in ("n", "seed", "source_file", "rows_total", "sha256")
    }
    assert pushed["val_subset"]["n"] == 8 and "ids" not in pushed["val_subset"]


def test_pushed_lineage_without_subset_has_no_val_subset(deps: RunDeps, hub: FakeHub) -> None:
    _, out = run(deps)
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    complete_job(deps, run_dir, out["job_id"])
    assert tr.finish_train(deps, out["run_id"], lambda _m: None)[0] == 0
    pushed = json.loads(hub.uploads[0]["files"]["lineage.json"])  # type: ignore[index]
    assert pushed["val_file"] == "sft/test.jsonl" and "val_subset" not in pushed


# --- legacy dev->test shim (#76) ---------------------------------------------------------------

ROW = '{"messages": []}\n'


def val_of(out: dict[str, Any]) -> list[str] | None:
    val: list[str] | None = yaml.safe_load(Path(out["resolved"]).read_text()).get("val_dataset")
    return val


def test_legacy_dev_used_when_no_test_file(deps: RunDeps, hub: FakeHub, tracker: Tracker) -> None:
    del hub.dataset_files["sft/test.jsonl"]
    hub.dataset_files["sft/dev.jsonl"] = ROW
    code, out = run(deps)
    assert code == 0
    (val,) = val_of(out) or [""]
    assert val.endswith("inputs/data/sft/dev.jsonl")
    assert "predates task 1.6" in out["val_note"] and "sft/dev.jsonl" in out["val_note"]
    assert out["val_file"] == "sft/dev.jsonl" and out["val_legacy_split"] is True
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert t["cxv.val_file"] == "sft/dev.jsonl" and t["cxv.val_legacy_split"] == "true"
    st = state_of(deps, out["run_id"])
    assert st["val_file"] == "sft/dev.jsonl" and st["val_legacy_split"] is True


def test_test_file_preferred_and_tagged(deps: RunDeps, hub: FakeHub, tracker: Tracker) -> None:
    hub.dataset_files["sft/dev.jsonl"] = ROW  # both exist: dev is never used
    _, out = run(deps)
    (val,) = val_of(out) or [""]
    assert val.endswith("sft/test.jsonl") and "val_note" not in out
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert t["cxv.val_file"] == "sft/test.jsonl" and t["cxv.val_legacy_split"] == "false"


def test_empty_test_with_dev_present_means_no_val(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/test.jsonl"] = ""
    hub.dataset_files["sft/dev.jsonl"] = ROW
    _, out = run(deps, dry_run=True)
    assert val_of(out) is None and "sft/test.jsonl" in out["val_note"]
    assert out["val_legacy_split"] is False and out["val_file"] is None


def test_legacy_shim_grounded(deps: RunDeps, hub: FakeHub) -> None:
    del hub.dataset_files["grounded/sft/test.jsonl"]
    hub.dataset_files["grounded/sft/dev.jsonl"] = ROW
    _, out = run(deps, SFT_G, dry_run=True)
    (val,) = val_of(out) or [""]
    assert val.endswith("grounded/sft/dev.jsonl") and out["val_legacy_split"] is True


def test_legacy_shim_does_not_touch_rlhf(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/dev.jsonl"] = ROW
    _, out = run(deps, OPSD, dry_run=True)
    assert val_of(out) is None and out["val_file"] is None and "val_note" not in out


def test_legacy_dev_empty_and_no_test_means_no_val_and_names_legacy_file(
    deps: RunDeps, hub: FakeHub
) -> None:
    del hub.dataset_files["sft/test.jsonl"]
    hub.dataset_files["sft/dev.jsonl"] = ""
    _, out = run(deps, dry_run=True)
    assert val_of(out) is None and out["val_file"] is None
    assert "sft/dev.jsonl" in out["val_note"] and "legacy" in out["val_note"]


def test_legacy_shim_grounded_tags_and_note(deps: RunDeps, hub: FakeHub, tracker: Tracker) -> None:
    del hub.dataset_files["grounded/sft/test.jsonl"]
    hub.dataset_files["grounded/sft/dev.jsonl"] = ROW
    code, out = run(deps, SFT_G)
    assert code == 0
    assert "predates task 1.6" in out["val_note"] and "grounded/sft/dev.jsonl" in out["val_note"]
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert t["cxv.val_file"] == "grounded/sft/dev.jsonl"
        assert t["cxv.val_legacy_split"] == "true"


# --- persona record (task 3.6) ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("persona", "want"),
    [
        ({"version": "p1", "sha256": "ab" * 32}, ("p1", "ab" * 32)),
        (None, ("unrecorded", "unrecorded")),  # v1: built before the manifest field
        ({"version": 1, "sha256": "x"}, ("unrecorded", "unrecorded")),  # malformed
    ],
)
def test_opsd_runs_record_the_persona(
    deps: RunDeps,
    hub: FakeHub,
    tracker: Tracker,
    persona: dict[str, Any] | None,
    want: tuple[str, str],
) -> None:
    manifest: dict[str, Any] = {"files": {}}
    if persona is not None:
        manifest["persona"] = persona
    hub.dataset_files["manifest.json"] = json.dumps(manifest)
    _, out = run(deps, OPSD)
    for rid in (out["parent_run_id"], out["child_run_id"]):
        t = tags_of(tracker, rid)
        assert (t["cxv.persona_version"], t["cxv.persona_sha256"]) == want
    lineage = json.loads((deps.settings.cxv_runs_dir / out["run_id"] / "lineage.json").read_text())
    good = persona if want[0] != "unrecorded" else None
    assert lineage["persona"] == good


def test_sft_runs_carry_no_persona(deps: RunDeps, hub: FakeHub, tracker: Tracker) -> None:
    hub.dataset_files["manifest.json"] = json.dumps({"persona": {"version": "p1", "sha256": "x"}})
    _, out = run(deps)
    assert "cxv.persona_version" not in tags_of(tracker, out["parent_run_id"])
    lineage = json.loads((deps.settings.cxv_runs_dir / out["run_id"] / "lineage.json").read_text())
    assert "persona" not in lineage


def test_finish_retry_after_failed_upload_pushes_once(
    deps: RunDeps, tracker: Tracker, hub: FakeHub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pilot A's path: metrics logged, the upload refused, then `finish` run again."""
    _, sub = run(deps)
    run_id, parent = sub["run_id"], sub["parent_run_id"]
    run_dir = deps.settings.cxv_runs_dir / run_id
    complete_job(deps, run_dir, sub["job_id"])
    # `cxv eval ifeval` before finish: swift eval appends host paths to the adapter dir
    eval_out = next((run_dir / "output").glob("checkpoint-*")) / "eval_result.jsonl"
    eval_out.write_text('{"eval_output_dir": "/host/runs"}\n')
    real = hub.upload_folder

    def refuse(*_a: object, **_k: object) -> str:
        raise ValueError("Invalid metadata in README.md")

    monkeypatch.setattr(hub, "upload_folder", refuse)
    code, _ = finish(deps, run_id)
    assert code != 0 and not hub.uploads
    assert "cxv.adapter_ref" not in tags_of(tracker, parent)
    monkeypatch.setattr(hub, "upload_folder", real)
    code, out = finish(deps, run_id)
    assert code == 0 and out["pushed"] and len(hub.uploads) == 1
    hist = tracker.client.get_metric_history(parent, "train.global_step")
    assert len(hist) == 1  # metrics are not logged twice
    ckpt = next((run_dir / "output").glob("checkpoint-*"))
    assert "/hf-cache/" in (ckpt / "README.md").read_text()  # checkpoint untouched by 2 stagings
    files = hub.uploads[0]["files"]
    assert "/hf-cache/" not in files["README.md"]  # type: ignore[index]
    assert not {"args.json", "training_args.bin", "eval_result.jsonl"} & set(files)  # type: ignore[arg-type]


# --- sft/base.jsonl (task 3.2) ----------------------------------------------------------------


def test_sft_tool_file_joins_the_training_data(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/base.jsonl"] = '{"messages": [], "tools": []}\n'
    code, out = run(deps, SFT, dry_run=True)
    assert code == 0 and "data_note" not in out
    assert out["train_files"] == ["sft/train.jsonl", "sft/base.jsonl"]
    assert out["files"] == ["sft/train.jsonl", "sft/base.jsonl", "sft/test.jsonl"]
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    data = deps.settings.cxv_runs_dir / out["run_id"] / "inputs" / "data"
    assert resolved["dataset"] == [str(data / "sft/train.jsonl"), str(data / "sft/base.jsonl")]
    assert resolved["val_dataset"] == [str(data / "sft/test.jsonl")]  # val stays voice-only


@pytest.mark.parametrize("content", [None, ""])
def test_missing_or_empty_sft_tool_file_is_noted(
    deps: RunDeps, hub: FakeHub, content: str | None
) -> None:
    if content is not None:
        hub.dataset_files["sft/base.jsonl"] = content
    code, out = run(deps, SFT, dry_run=True)
    assert code == 0 and out["train_files"] == ["sft/train.jsonl"]
    assert out["data_note"] == "no rows in sft/base.jsonl: not part of the training data"


def test_grounded_and_opsd_runs_never_take_the_sft_tool_file(deps: RunDeps, hub: FakeHub) -> None:
    hub.dataset_files["sft/base.jsonl"] = '{"messages": [], "tools": []}\n'
    for swift, want in (
        (SFT_G, ["grounded/sft/train.jsonl"]),
        (OPSD, ["opsd/voice.jsonl", "opsd/base.jsonl"]),
    ):
        code, out = run(deps, swift, dry_run=True)
        assert code == 0 and out["train_files"] == want and "data_note" not in out


def test_train_files_tag_on_both_runs(deps: RunDeps, tracker: Tracker, hub: FakeHub) -> None:
    hub.dataset_files["sft/base.jsonl"] = '{"messages": [], "tools": []}\n'
    _, out = run(deps)
    for rid in (out["parent_run_id"], out["child_run_id"]):
        assert tags_of(tracker, rid)["cxv.train_files"] == "sft/train.jsonl,sft/base.jsonl"


# --- --no-base: plain OPSD without opsd/base.jsonl (task 3.1) ---------------------------------


def test_no_base_drops_opsd_base_and_is_recorded(deps: RunDeps, tracker: Tracker) -> None:
    code, dry = run(deps, OPSD, dry_run=True, no_base=True)
    assert code == 0 and dry["train_files"] == ["opsd/voice.jsonl"] and dry["opsd_base"] == "off"
    resolved = yaml.safe_load(Path(dry["resolved"]).read_text())
    data = deps.settings.cxv_runs_dir / dry["run_id"] / "inputs" / "data"
    assert resolved["dataset"] == [str(data / "opsd/voice.jsonl")]
    lineage = json.loads((deps.settings.cxv_runs_dir / dry["run_id"] / "lineage.json").read_text())
    assert lineage["train_files"] == ["opsd/voice.jsonl"] and lineage["opsd_base"] == "off"
    _, default = run(deps, OPSD, dry_run=True)
    assert default["train_files"] == ["opsd/voice.jsonl", "opsd/base.jsonl"]
    assert default["opsd_base"] == "on"
    assert default["config_hash"] != dry["config_hash"]  # distinguishable by hash
    _, out = run(deps, OPSD, no_base=True)
    assert state_of(deps, out["run_id"])["train_files"] == ["opsd/voice.jsonl"]
    assert state_of(deps, out["run_id"])["opsd_base"] == "off"
    for rid in (out["parent_run_id"], out["child_run_id"]):
        tags = tags_of(tracker, rid)
        assert tags["cxv.train_files"] == "opsd/voice.jsonl" and tags["cxv.opsd_base"] == "off"


def test_default_opsd_run_tags_base_on(deps: RunDeps, tracker: Tracker) -> None:
    _, out = run(deps, OPSD)
    tags = tags_of(tracker, out["parent_run_id"])
    assert tags["cxv.train_files"] == "opsd/voice.jsonl,opsd/base.jsonl"
    assert tags["cxv.opsd_base"] == "on"
    assert state_of(deps, out["run_id"])["opsd_base"] == "on"


def test_plain_opsd_with_base_refused_at_the_broken_pin(
    deps: RunDeps, tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    break_mixed_base(monkeypatch)
    before = n_runs(tracker)
    for kw in ({}, {"dry_run": True}):
        code, out = run(deps, OPSD, **kw)
        assert code == 3 and out["status"] == "refused"
        for want in (
            "--no-base",
            "gkd_helpers.py:65-76",
            "data.py:97-98,117",
            "utils.py:903",
            "test_opsd_smoke_mixed_rows",
            "MSWIFT_PIN",
        ):
            assert want in out["error"]
    assert n_runs(tracker) == before
    assert not deps.settings.cxv_runs_dir.exists()  # no run dir, nothing downloaded


def test_no_base_and_unaffected_runs_pass_at_the_broken_pin(
    deps: RunDeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    break_mixed_base(monkeypatch)
    for swift, kw in ((OPSD, {"no_base": True}), (OPSD_G, {}), (SFT, {}), (SFT_G, {})):
        code, out = run(deps, swift, dry_run=True, **kw)
        assert code == 0 and "opsd/base.jsonl" not in out["train_files"]


def test_default_plain_opsd_allowed_once_the_pin_is_not_broken(
    deps: RunDeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    break_mixed_base(monkeypatch)
    assert run(deps, OPSD, dry_run=True)[0] == 3
    monkeypatch.setattr(swift_compat, "MIXED_BASE_BROKEN", frozenset({"0" * 40}))
    code, out = run(deps, OPSD, dry_run=True)
    assert code == 0 and out["opsd_base"] == "on"


@pytest.mark.parametrize("swift", [SFT, SFT_G, OPSD_G])
def test_no_base_refused_outside_plain_opsd(deps: RunDeps, swift: Path, tracker: Tracker) -> None:
    before = n_runs(tracker)
    code, out = run(deps, swift, no_base=True)
    assert code == 3 and out["status"] == "refused" and "--no-base" in out["error"]
    assert n_runs(tracker) == before
    assert not deps.settings.cxv_runs_dir.exists()  # refused before any run dir


def test_non_opsd_runs_have_no_opsd_base_tag(deps: RunDeps, tracker: Tracker) -> None:
    _, out = run(deps, SFT)
    assert "cxv.opsd_base" not in tags_of(tracker, out["parent_run_id"])
    _, g = run(deps, OPSD_G)
    assert "cxv.opsd_base" not in tags_of(tracker, g["parent_run_id"])


# --- --max-seconds: hard stop enforced by the queue worker ------------------------------------


def test_max_seconds_goes_to_the_queue_job_and_the_parent(deps: RunDeps, tracker: Tracker) -> None:
    code, out = run(deps, max_seconds=9000)
    assert code == 0
    assert deps.queue.status(out["job_id"]).max_seconds == 9000
    assert tags_of(tracker, out["parent_run_id"])["cxv.max_seconds"] == "9000"
    assert state_of(deps, out["run_id"])["max_seconds"] == 9000


def test_no_max_seconds_means_no_limit(deps: RunDeps, tracker: Tracker) -> None:
    _, out = run(deps)
    assert deps.queue.status(out["job_id"]).max_seconds is None
    assert "cxv.max_seconds" not in tags_of(tracker, out["parent_run_id"])


def test_non_positive_max_seconds_is_refused(deps: RunDeps) -> None:
    assert run(deps, max_seconds=0)[0] == 3


def test_finish_of_a_timed_out_job_tags_the_cause(
    deps: RunDeps, tracker: Tracker, hub: FakeHub
) -> None:
    _, sub = run(deps, max_seconds=9000)
    complete_job(deps, deps.settings.cxv_runs_dir / sub["run_id"], sub["job_id"], FAILED)
    job = deps.queue.status(sub["job_id"])
    job.timed_out = True
    deps.queue._save(job)
    code, _ = finish(deps, sub["run_id"])
    assert code == 1 and run_status(tracker, sub["parent_run_id"]) == "FAILED"
    assert tags_of(tracker, sub["parent_run_id"])["cxv.stop_reason"] == "time_limit"
    assert hub.uploads == []


def test_failed_job_without_time_out_has_no_stop_reason(deps: RunDeps, tracker: Tracker) -> None:
    _, sub = run(deps)
    complete_job(deps, deps.settings.cxv_runs_dir / sub["run_id"], sub["job_id"], FAILED)
    finish(deps, sub["run_id"])
    assert "cxv.stop_reason" not in tags_of(tracker, sub["parent_run_id"])


# --- --set overrides, sweep tags (Round 1) ----------------------------------------------------


def test_set_overrides_reach_resolved_lineage_state_and_tags(
    deps: RunDeps, tracker: Tracker
) -> None:
    base = load_yaml(SFT)
    sets = ("learning_rate=5e-5", "lora_rank=16", "lora_alpha=32")
    code, out = run(deps, overrides=sets, sweep="r1", sweep_arm="r1x")
    assert code == 0
    want = {"learning_rate": 5e-5, "lora_rank": 16, "lora_alpha": 32}
    assert out["overrides"] == want
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    resolved = yaml.safe_load((run_dir / "resolved.yaml").read_text())
    assert {k: resolved[k] for k in want} == want
    assert {k: base[k] for k in want} != want  # really changed
    assert json.loads((run_dir / "lineage.json").read_text())["overrides"] == want
    assert state_of(deps, out["run_id"])["overrides"] == want
    for rid in (out["parent_run_id"], out["child_run_id"]):
        tags = tags_of(tracker, rid)
        assert tags["cxv.sweep"] == "r1" and tags["cxv.sweep_arm"] == "r1x"
        assert tags["cxv.hp.learning_rate"] == "5e-05" and tags["cxv.hp.lora_rank"] == "16"


def test_no_overrides_records_nothing(deps: RunDeps, tracker: Tracker) -> None:
    _, out = run(deps)
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    assert "overrides" not in out
    assert "overrides" not in json.loads((run_dir / "lineage.json").read_text())
    tags = tags_of(tracker, out["parent_run_id"])
    assert not any(k.startswith(("cxv.hp.", "cxv.sweep")) for k in tags)


def test_int_stands_for_a_float(deps: RunDeps) -> None:
    _, out = run(deps, dry_run=True, overrides=("learning_rate=1",))
    assert out["overrides"] == {"learning_rate": 1.0}


@pytest.mark.parametrize(
    ("item", "why"),
    [
        ("learning_rate", "expected key=value"),
        ("=3", "expected key=value"),
        ("no_such_key=1", "not a key of the swift YAML"),
        ("max_steps=5", "not overridable"),
        ("use_hf=false", "not overridable"),
        ("enable_thinking=true", "not overridable"),
        ("model=Qwen/Other", "not overridable"),
        ("dataset=x.jsonl", "not overridable"),
        ("lora_rank=16.5", "expected int"),
        ("lora_rank=sixteen", "expected int"),
        ("learning_rate=fast", "expected float"),
        ("learning_rate=.nan", "expected float"),
        ("loss_scale=default", "not overridable"),
        ("tuner_type=full", "not overridable"),
        ("learning_rate=0", "must be above 0"),
        ("learning_rate=-1e-4", "must be above 0"),
        ("lora_rank=0", "must be above 0"),
    ],
)
def test_bad_overrides_are_refused_before_anything_runs(deps: RunDeps, item: str, why: str) -> None:
    code, out = run(deps, dry_run=True, overrides=(item,))
    assert code == 3 and why in out["error"]
    assert not any(deps.settings.cxv_runs_dir.glob("sft-*"))


def test_same_key_twice_is_refused(deps: RunDeps) -> None:
    code, out = run(deps, dry_run=True, overrides=("lora_rank=8", "lora_rank=16"))
    assert code == 3 and "given twice" in out["error"]


@pytest.mark.parametrize(
    ("item", "why"),
    [
        ("rlhf_type=dpo", "not overridable"),
        ("remove_unused_columns=true", "not overridable"),
        ("vllm_gpu_memory_utilization=0.9", "may only be lowered"),
    ],
)
def test_opsd_overrides_that_break_the_pipeline_are_refused(
    deps: RunDeps, item: str, why: str
) -> None:
    code, out = run(deps, OPSD, dry_run=True, adapter="runs/sft-prev", overrides=(item,))
    assert code == 3 and why in out["error"]


def test_opsd_may_lower_vllm_memory(deps: RunDeps) -> None:
    code, out = run(
        deps,
        OPSD,
        dry_run=True,
        adapter="runs/sft-prev",
        overrides=("vllm_gpu_memory_utilization=0.2",),
    )
    assert code == 0 and out["overrides"] == {"vllm_gpu_memory_utilization": 0.2}


def test_lora_shape_with_a_start_adapter_is_refused(deps: RunDeps) -> None:
    code, out = run(deps, OPSD, dry_run=True, adapter="runs/sft-prev", overrides=("lora_rank=16",))
    assert code == 3 and "keeps its own LoRA shape" in out["error"]


def test_seed_replicate_keeps_the_val_subset_rows(
    deps: RunDeps, hub: FakeHub, tracker: Tracker
) -> None:
    hub.dataset_files["sft/test.jsonl"] = val_rows(200)  # a real subset, not the whole file
    _, base = run(deps, val_subset=8)
    code, rep = run(deps, val_subset=8, overrides=("seed=7", "data_seed=7"))
    assert code == 0 and rep["overrides"] == {"seed": 7, "data_seed": 7}
    runs = deps.settings.cxv_runs_dir
    resolved = yaml.safe_load((runs / rep["run_id"] / "resolved.yaml").read_text())
    assert resolved["seed"] == 7 and resolved["data_seed"] == 7  # init and data order resampled
    lin = json.loads((runs / rep["run_id"] / "lineage.json").read_text())
    assert lin["seed"] == 7 and lin["data_seed"] == 7
    for rid in (rep["parent_run_id"], rep["child_run_id"]):
        tags = tags_of(tracker, rid)
        assert tags["cxv.hp.seed"] == "7" and tags["cxv.hp.data_seed"] == "7"
    # ... but the val-subset rows are picked with the checked-in seed, as in the base run
    assert rep["val_subset"]["seed"] == base["val_subset"]["seed"] == load_yaml(SFT)["seed"]
    assert rep["val_subset"]["sha256"] == base["val_subset"]["sha256"]
    assert subset_ids(deps, rep) == subset_ids(deps, base)


def test_data_seed_is_in_every_swift_config_and_lineage(deps: RunDeps) -> None:
    for cfg in sorted((REPO / "configs" / "swift").glob("*.yaml")):
        y = load_yaml(cfg)
        if "seed" in y:
            assert y.get("data_seed") == 42, cfg.name  # stated, so --set data_seed works
    _, rep = run(deps, dry_run=True)
    lin = json.loads((deps.settings.cxv_runs_dir / rep["run_id"] / "lineage.json").read_text())
    assert lin["data_seed"] == 42


@pytest.mark.parametrize(("status", "mlflow"), [(FAILED, "FAILED"), (CANCELLED, "KILLED")])
def test_finish_after_the_queue_ended_the_parent_still_tags_and_stays_ended(
    deps: RunDeps, tracker: Tracker, hub: FakeHub, status: str, mlflow: str
) -> None:
    """R.7: the worker ends the parent when the job fails; `finish` then only adds tags."""
    _, sub = run(deps, max_seconds=9000)
    complete_job(deps, deps.settings.cxv_runs_dir / sub["run_id"], sub["job_id"], status)
    job = deps.queue.status(sub["job_id"])
    job.timed_out = True
    deps.queue._save(job)
    end = tracker.fail_run_if_running if status == FAILED else tracker.kill_run_if_running
    end(sub["parent_run_id"])  # what the queue worker does
    code, _ = finish(deps, sub["run_id"])
    assert code == 1 and run_status(tracker, sub["parent_run_id"]) == mlflow
    assert tags_of(tracker, sub["parent_run_id"])["cxv.stop_reason"] == "time_limit"
    assert hub.uploads == []


# --- fixed, frozen teacher (task 3.1, FR-T1) --------------------------------------------------


def test_fixed_teacher_injects_the_start_adapter_dir(deps: RunDeps) -> None:
    code, out = run(deps, OPSD_FT, dry_run=True, adapter="runs/sft-prev", no_base=True)
    assert code == 0
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    adir = deps.settings.cxv_runs_dir / out["run_id"] / "inputs" / "adapter" / "runs/sft-prev"
    assert resolved["adapters"] == [str(adir)]
    assert resolved["teacher_adapters"] == resolved["adapters"]
    assert resolved["teacher_model"] == resolved["model"]
    assert resolved["teacher_model_revision"] == resolved["model_revision"]
    assert "teacher_adapters" in out["injected"]
    assert out["variant"] == "plain" and out["teacher_adapter"]["path"] == "runs/sft-prev"


def test_dynamic_opsd_injects_no_teacher_adapters(deps: RunDeps) -> None:
    _, out = run(deps, OPSD, dry_run=True, adapter="runs/sft-prev")
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    assert "teacher_adapters" not in resolved and out["teacher_adapter"] is None


def test_fixed_teacher_without_adapter_is_refused_before_anything(
    deps: RunDeps, tracker: Tracker
) -> None:
    before = n_runs(tracker)
    code, out = run(deps, OPSD_FT)
    assert code == 3 and "--adapter" in out["error"] and "base Qwen" in out["error"]
    assert n_runs(tracker) == before and deps.queue.list() == []
    assert not deps.settings.cxv_runs_dir.exists()  # no run dir, so no download either


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("teacher_model", "Qwen/Qwen3.5-0.8B"),
        ("teacher_model_revision", "0" * 40),
        ("teacher_model_type", "qwen3_5_moe"),
    ],
)
def test_fixed_teacher_must_match_the_student_base(
    deps: RunDeps, tmp_path: Path, key: str, value: str
) -> None:
    cfg = yaml.safe_load(OPSD_FT.read_text())
    cfg[key] = value
    bad = tmp_path / "opsd-bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    code, out = run(deps, bad, adapter="runs/sft-prev", dry_run=True)
    assert code == 3 and key in out["error"] and "must equal" in out["error"]
    assert not deps.settings.cxv_runs_dir.exists()


@pytest.mark.parametrize("key", ["teacher_model_revision", "teacher_model_type"])
def test_fixed_teacher_key_missing_is_refused(deps: RunDeps, tmp_path: Path, key: str) -> None:
    cfg = yaml.safe_load(OPSD_FT.read_text())
    del cfg[key]
    bad = tmp_path / "opsd-bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    code, out = run(deps, bad, adapter="runs/sft-prev", dry_run=True)
    assert code == 3 and key in out["error"]


def test_fixed_teacher_is_plain_only(deps: RunDeps, tmp_path: Path) -> None:
    cfg = yaml.safe_load(OPSD_G.read_text())
    cfg["teacher_model"], cfg["teacher_model_revision"] = cfg["model"], cfg["model_revision"]
    cfg["model_type"] = cfg["teacher_model_type"] = "qwen3_5"
    grounded = tmp_path / "opsd-qwen35-4b-grounded.yaml"
    grounded.write_text(yaml.safe_dump(cfg))
    code, out = run(deps, grounded, adapter="runs/sft-prev", dry_run=True)
    assert code == 3 and "plain OPSD" in out["error"]
    assert not deps.settings.cxv_runs_dir.exists()


@pytest.mark.parametrize(
    "key",
    [
        "teacher_model",
        "teacher_model_revision",
        "teacher_model_type",
        "teacher_adapters",
        "model_type",
    ],
)
def test_teacher_keys_are_not_overridable(deps: RunDeps, key: str) -> None:
    assert key in tr.NO_OVERRIDE
    code, out = run(deps, OPSD_FT, dry_run=True, adapter="runs/sft-prev", overrides=(f"{key}=x",))
    assert code == 3 and "not overridable" in out["error"]


def test_teacher_adapters_in_a_checked_in_config_is_still_refused(
    deps: RunDeps, tmp_path: Path
) -> None:
    cfg = yaml.safe_load(OPSD_FT.read_text())
    cfg["teacher_adapters"] = ["/x"]
    bad = tmp_path / "opsd-bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    code, out = run(deps, bad, adapter="runs/sft-prev", dry_run=True)
    assert code == 3 and any("teacher_adapters" in e for e in out["errors"])


def test_fixed_teacher_lineage_is_recorded_everywhere(
    deps: RunDeps, tracker: Tracker, hub: FakeHub
) -> None:
    code, out = run(deps, OPSD_FT, adapter="runs/sft-prev", no_base=True)
    assert code == 0
    sha = hub.branches["main"]
    t = tags_of(tracker, out["parent_run_id"])
    assert t["cxv.teacher_adapter_ref"] == f"runs/sft-prev@{sha}"
    assert t["cxv.teacher_adapter_repo"] == "acme/cx-voice-qwen35-4b"
    assert t["cxv.start_adapter_ref"] == t["cxv.teacher_adapter_ref"]
    want = {
        "repo": "acme/cx-voice-qwen35-4b",
        "path": "runs/sft-prev",
        "revision": "main",
        "sha": sha,
    }
    assert state_of(deps, out["run_id"])["teacher_adapter"] == want
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    assert json.loads((run_dir / "lineage.json").read_text())["teacher_adapter"] == want


def test_dynamic_opsd_has_no_teacher_lineage(deps: RunDeps, tracker: Tracker) -> None:
    _, out = run(deps, OPSD, adapter="runs/sft-prev")
    assert "cxv.teacher_adapter_ref" not in tags_of(tracker, out["parent_run_id"])
    run_dir = deps.settings.cxv_runs_dir / out["run_id"]
    assert "teacher_adapter" not in json.loads((run_dir / "lineage.json").read_text())


def test_fixed_teacher_with_base_is_refused_at_the_broken_pin(
    deps: RunDeps, tracker: Tracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fixed teacher is plain OPSD, so #147's mixed-batch refusal applies to it too."""
    break_mixed_base(monkeypatch)
    before = n_runs(tracker)
    for kw in ({}, {"dry_run": True}):
        code, out = run(deps, OPSD_FT, adapter="runs/sft-prev", **kw)
        assert code == 3 and "--no-base" in out["error"] and "MSWIFT_PIN" in out["error"]
    assert n_runs(tracker) == before
    assert not deps.settings.cxv_runs_dir.exists()
    code, out = run(deps, OPSD_FT, adapter="runs/sft-prev", dry_run=True, no_base=True)
    assert code == 0 and out["train_files"] == ["opsd/voice.jsonl"]
    resolved = yaml.safe_load(Path(out["resolved"]).read_text())
    assert resolved["teacher_adapters"] == resolved["adapters"]


def test_fixed_teacher_with_base_passes_once_the_pin_is_not_broken(
    deps: RunDeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(swift_compat, "MIXED_BASE_BROKEN", frozenset({"0" * 40}))
    code, out = run(deps, OPSD_FT, adapter="runs/sft-prev", dry_run=True)
    assert code == 0 and out["opsd_base"] == "on" and out["teacher_adapter"]


def test_fixed_teacher_requires_a_gkd_config(deps: RunDeps, tmp_path: Path) -> None:
    cfg = yaml.safe_load(OPSD_FT.read_text())
    cfg["rlhf_type"] = "dpo"
    bad = tmp_path / "opsd-bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    code, out = run(deps, bad, adapter="runs/sft-prev", dry_run=True)
    assert code == 3 and "only for OPSD (rlhf_type gkd)" in out["error"]
    assert not deps.settings.cxv_runs_dir.exists()


def test_opsd_teacher_tag_on_both_runs_and_in_state(deps: RunDeps, tracker: Tracker) -> None:
    _, fixed = run(deps, OPSD_FT, adapter="runs/sft-prev", no_base=True)
    _, dyn = run(deps, OPSD, adapter="runs/sft-prev", no_base=True)
    for out, want in ((fixed, "fixed"), (dyn, "dynamic")):
        for rid in (out["parent_run_id"], out["child_run_id"]):
            assert tags_of(tracker, rid)["cxv.opsd_teacher"] == want
        assert state_of(deps, out["run_id"])["opsd_teacher"] == want


def test_sft_runs_have_no_opsd_teacher_tag(deps: RunDeps, tracker: Tracker) -> None:
    _, out = run(deps, SFT)
    assert "cxv.opsd_teacher" not in tags_of(tracker, out["parent_run_id"])
